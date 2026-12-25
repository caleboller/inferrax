//! Native `.rax` pre-packed, zero-copy mmap-ready checkpoint format for `inferrax`.
//!
//! # Binary Layout (v1)
//! Each `.rax` file consists of:
//! 1. **Fixed 128-byte little-endian header**:
//!    - `[0..8]`    Magic bytes: `b"RAX\0INFR"`
//!    - `[8..12]`   Format version (`u32`, currently `1`)
//!    - `[12..16]`  Flags (`u32`: bit 0 = SHA-256 digests, bit 1 = sharded, bit 2 = embedded assets)
//!    - `[16..24]`  `header_offset` (`u64`, always `128`)
//!    - `[24..32]`  `header_len` (`u64`, UTF-8 JSON [`RaxHeader`] byte length)
//!    - `[32..40]`  `data_offset` (`u64`, 256-byte aligned start of payload section)
//!    - `[40..48]`  `data_len` (`u64`, byte length of payload section)
//!    - `[48..56]`  `file_size` (`u64`, exact expected byte length `data_offset + data_len`)
//!    - `[56..60]`  `shard_index` (`u32`, 0-based shard index)
//!    - `[60..64]`  `shard_count` (`u32`, total shards; `1` for standalone files)
//!    - `[64..96]`  `header_sha256` (`[u8; 32]`, SHA-256 of JSON header bytes)
//!    - `[96..128]` `payload_sha256` (`[u8; 32]`, SHA-256 of `[data_offset..data_offset + data_len]`)
//! 2. **UTF-8 JSON header (`[128 .. 128 + header_len]`)** + zero padding to `data_offset`.
//! 3. **256-byte aligned payload section (`[data_offset .. file_size]`)**:
//!    - Every tensor and embedded asset starts at a 256-byte-aligned file offset.
//!    - Pre-packed [`QuantMatrix`] tensors store their exact Metal-ready single-buffer layout
//!      (`[weights | pad256 | scales | pad256 | biases | pad256]`) so Metal buffers can upload
//!      or map planes directly with zero on-load requantization.
//!
//! Sharded checkpoints place `manifest.rax.json` alongside `model-00001-of-0000N.rax` shards
//! (plus companion JSON/tokenizer metadata files). Single-file `.rax` checkpoints embed
//! `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, and
//! `chat_template` directly inside the file for completely self-contained distribution.

use crate::Checkpoint;
use crate::quant::{QuantFormat, QuantMatrix};
use memmap2::{Mmap, MmapOptions};
use safetensors::Dtype;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 8-byte file magic identifying an `inferrax` `.rax` binary checkpoint shard.
pub const RAX_MAGIC: [u8; 8] = *b"RAX\0INFR";
/// Current `.rax` binary format version.
pub const RAX_VERSION: u32 = 1;
/// Required byte alignment for payload section and every tensor/plane inside `.rax`.
pub const RAX_ALIGNMENT: usize = 256;
/// Fixed header size in bytes.
pub const RAX_FIXED_HEADER_LEN: usize = 128;

pub const RAX_FLAG_SHA256: u32 = 1 << 0;
pub const RAX_FLAG_SHARDED: u32 = 1 << 1;
pub const RAX_FLAG_HAS_ASSETS: u32 = 1 << 2;

const MAX_HEADER_JSON_BYTES: u64 = 128 << 20;
const MANIFEST_FILENAME: &str = "manifest.rax.json";

#[inline]
const fn align256_u64(n: u64) -> u64 {
    (n + 255) & !255
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

pub(crate) fn dtype_to_str(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::BOOL => "BOOL",
        Dtype::U8 => "U8",
        Dtype::I8 => "I8",
        Dtype::F8_E5M2 => "F8_E5M2",
        Dtype::F8_E4M3 => "F8_E4M3",
        Dtype::I16 => "I16",
        Dtype::U16 => "U16",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::I32 => "I32",
        Dtype::U32 => "U32",
        Dtype::F32 => "F32",
        Dtype::F64 => "F64",
        Dtype::I64 => "I64",
        Dtype::U64 => "U64",
        _ => "U8",
    }
}

pub(crate) fn str_to_dtype(s: &str) -> Result<Dtype, String> {
    match s {
        "BOOL" => Ok(Dtype::BOOL),
        "U8" => Ok(Dtype::U8),
        "I8" => Ok(Dtype::I8),
        "F8_E5M2" => Ok(Dtype::F8_E5M2),
        "F8_E4M3" => Ok(Dtype::F8_E4M3),
        "I16" => Ok(Dtype::I16),
        "U16" => Ok(Dtype::U16),
        "F16" => Ok(Dtype::F16),
        "BF16" => Ok(Dtype::BF16),
        "I32" => Ok(Dtype::I32),
        "U32" => Ok(Dtype::U32),
        "F32" => Ok(Dtype::F32),
        "F64" => Ok(Dtype::F64),
        "I64" => Ok(Dtype::I64),
        "U64" => Ok(Dtype::U64),
        other => Err(format!("unsupported .rax tensor dtype '{other}'")),
    }
}

/// Fixed 128-byte binary header at the start of every `.rax` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaxFixedHeader {
    pub version: u32,
    pub flags: u32,
    pub header_offset: u64,
    pub header_len: u64,
    pub data_offset: u64,
    pub data_len: u64,
    pub file_size: u64,
    pub shard_index: u32,
    pub shard_count: u32,
    pub header_sha256: [u8; 32],
    pub payload_sha256: [u8; 32],
}

impl RaxFixedHeader {
    pub fn to_bytes(&self) -> [u8; RAX_FIXED_HEADER_LEN] {
        let mut buf = [0u8; RAX_FIXED_HEADER_LEN];
        buf[0..8].copy_from_slice(&RAX_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.header_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.header_len.to_le_bytes());
        buf[32..40].copy_from_slice(&self.data_offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.data_len.to_le_bytes());
        buf[48..56].copy_from_slice(&self.file_size.to_le_bytes());
        buf[56..60].copy_from_slice(&self.shard_index.to_le_bytes());
        buf[60..64].copy_from_slice(&self.shard_count.to_le_bytes());
        buf[64..96].copy_from_slice(&self.header_sha256);
        buf[96..128].copy_from_slice(&self.payload_sha256);
        buf
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < RAX_FIXED_HEADER_LEN {
            return Err(format!(
                "truncated .rax file: expected at least {RAX_FIXED_HEADER_LEN} bytes, got {}",
                buf.len()
            ));
        }
        if &buf[0..8] != RAX_MAGIC.as_slice() {
            return Err("invalid .rax magic bytes".into());
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != RAX_VERSION {
            return Err(format!(
                "unsupported .rax version {version} (this build supports v{RAX_VERSION})"
            ));
        }
        let flags = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        let header_offset = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let header_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let data_offset = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let data_len = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        let file_size = u64::from_le_bytes(buf[48..56].try_into().unwrap());
        let shard_index = u32::from_le_bytes(buf[56..60].try_into().unwrap());
        let shard_count = u32::from_le_bytes(buf[60..64].try_into().unwrap());
        let mut header_sha256 = [0u8; 32];
        let mut payload_sha256 = [0u8; 32];
        header_sha256.copy_from_slice(&buf[64..96]);
        payload_sha256.copy_from_slice(&buf[96..128]);

        if header_offset != RAX_FIXED_HEADER_LEN as u64 {
            return Err(format!(
                "invalid .rax header_offset {header_offset} (expected {RAX_FIXED_HEADER_LEN})"
            ));
        }
        if header_len == 0 || header_len > MAX_HEADER_JSON_BYTES {
            return Err(format!("invalid .rax header_len {header_len}"));
        }
        let min_data_off = align256_u64(
            header_offset
                .checked_add(header_len)
                .ok_or("overflow computing .rax header end")?,
        );
        if data_offset < min_data_off || !data_offset.is_multiple_of(RAX_ALIGNMENT as u64) {
            return Err(format!(
                "misaligned .rax data_offset {data_offset} (must be >= {min_data_off} and 256-byte aligned)"
            ));
        }
        if data_offset.checked_add(data_len) != Some(file_size) {
            return Err(format!(
                "inconsistent .rax sizes: data_offset({data_offset}) + data_len({data_len}) != file_size({file_size})"
            ));
        }
        if shard_count == 0 || shard_index >= shard_count {
            return Err(format!(
                "invalid .rax shard metadata: index={shard_index}, count={shard_count}"
            ));
        }
        Ok(Self {
            version,
            flags,
            header_offset,
            header_len,
            data_offset,
            data_len,
            file_size,
            shard_index,
            shard_count,
            header_sha256,
            payload_sha256,
        })
    }
}

/// High-level architecture summary preserved inside `.rax` headers and manifests.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct RaxArchMeta {
    pub model_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_model_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_hidden_layers: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_quant: Option<String>,
}

impl RaxArchMeta {
    pub fn from_config(config: &Value, default_quant: Option<QuantFormat>) -> Self {
        let text = config
            .get("text_config")
            .filter(|v| v.is_object())
            .unwrap_or(config);
        let model_type = config
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let text_model_type = text
            .get("model_type")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        Self {
            model_type,
            text_model_type,
            num_hidden_layers: text
                .get("num_hidden_layers")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            hidden_size: text
                .get("hidden_size")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            vocab_size: text
                .get("vocab_size")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            max_position_embeddings: text
                .get("max_position_embeddings")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            default_quant: default_quant.map(|q| q.name().to_owned()),
        }
    }
}

/// Optional draft / MTP metadata preserved in `.rax` checkpoints.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RaxDraftMeta {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub companion_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lookahead: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<Value>,
}

/// Embedded asset (such as `tokenizer.json` or `chat_template.jinja`) stored inside the payload section.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RaxAssetDesc {
    /// Byte offset relative to `data_offset` (256-byte aligned).
    pub offset: u64,
    pub byte_len: u64,
    pub sha256: String,
}

/// Storage layout of a single tensor inside a `.rax` shard.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RaxTensorStorage {
    /// Raw tensor payload in standard SafeTensors dtype representation.
    Raw { dtype: String },
    /// Pre-packed 256-byte-aligned single-buffer `QuantMatrix` payload ready for Metal upload.
    PrepackedQuant {
        format: String,
        rows: usize,
        cols: usize,
        group_size: usize,
        scales_offset: u64,
        scales_bytes: u64,
        biases_offset: u64,
        biases_bytes: u64,
        tensor_scale: f32,
    },
}

/// Structured entry in the `.rax` tensor table.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RaxTensorDesc {
    pub name: String,
    pub shape: Vec<usize>,
    pub storage: RaxTensorStorage,
    /// Byte offset relative to `data_offset` (always 256-byte aligned).
    pub offset: u64,
    pub byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Complete JSON metadata header embedded in every `.rax` shard.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RaxHeader {
    pub format_version: u32,
    pub producer: String,
    pub architecture: RaxArchMeta,
    #[serde(default)]
    pub quant_summary: BTreeMap<String, usize>,
    pub config: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_config: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_meta: Option<RaxDraftMeta>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub assets: BTreeMap<String, RaxAssetDesc>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_metadata: BTreeMap<String, Value>,
    pub tensors: Vec<RaxTensorDesc>,
}

/// Shard descriptor inside `manifest.rax.json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RaxShardEntry {
    pub filename: String,
    pub shard_index: u32,
    pub file_size: u64,
    pub payload_sha256: String,
    pub tensor_count: usize,
}

/// Top-level manifest (`manifest.rax.json`) for multi-shard `.rax` checkpoints.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RaxManifest {
    pub format_version: u32,
    pub producer: String,
    pub architecture: RaxArchMeta,
    #[serde(default)]
    pub quant_summary: BTreeMap<String, usize>,
    pub total_tensors: usize,
    pub total_bytes: u64,
    pub shards: Vec<RaxShardEntry>,
    pub tensor_map: BTreeMap<String, usize>,
    pub config: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_config: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_meta: Option<RaxDraftMeta>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub companion_files: BTreeMap<String, String>,
}

/// Zero-copy plane slices for a `PrepackedQuant` tensor inside an mmap'd `.rax` shard.
#[derive(Clone, Copy, Debug)]
pub struct RaxQuantPlanes<'a> {
    pub format: QuantFormat,
    pub rows: usize,
    pub cols: usize,
    pub tensor_scale: f32,
    pub packed: &'a [u8],
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub biases: &'a [u8],
}

/// Result of verifying a `.rax` checkpoint's SHA-256 integrity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaxVerifyReport {
    pub shards_verified: usize,
    pub tensors_verified: usize,
    pub assets_verified: usize,
    pub total_bytes_verified: u64,
}

/// Summary information used by `inferrax inspect`.
#[derive(Clone, Debug)]
pub struct RaxInspectSummary {
    pub version: u32,
    pub producer: String,
    pub is_sharded: bool,
    pub shard_count: usize,
    pub total_file_bytes: u64,
    pub tensor_count: usize,
    pub asset_names: Vec<String>,
    pub architecture: RaxArchMeta,
    pub quant_bytes: BTreeMap<String, (usize, u64)>,
    pub draft_meta: Option<RaxDraftMeta>,
    pub has_chat_template: bool,
}

/// Pre-packed quantization metadata carried by a `Checkpoint` entry loaded from `.rax`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RaxQuantMeta {
    pub format: QuantFormat,
    pub rows: usize,
    pub cols: usize,
    pub tensor_scale: f32,
}

/// Internal entry handoff from `RaxReader` to `Checkpoint::open_rax`.
pub(crate) struct RaxCheckpointEntry {
    pub name: String,
    pub shard: usize,
    pub range: Range<usize>,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub rax_quant: Option<RaxQuantMeta>,
}

/// Internal handoff bundle from `RaxReader` to `Checkpoint::open_rax`.
pub(crate) struct RaxCheckpointParts {
    pub dir: PathBuf,
    pub is_standalone_file: bool,
    pub config: Value,
    pub generation_config: Value,
    pub shards: Vec<Mmap>,
    pub sources: Vec<File>,
    pub entries: Vec<RaxCheckpointEntry>,
    pub default_quant: Option<String>,
    pub assets: HashMap<String, Vec<u8>>,
}

/// Returns `true` if `path` points to a `.rax` file or a directory containing a `.rax` checkpoint.
pub fn is_rax_path(path: &Path) -> bool {
    if path.is_file() {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("rax"))
        {
            return true;
        }
        if let Ok(mut f) = File::open(path) {
            let mut magic = [0u8; 8];
            if f.read_exact(&mut magic).is_ok() && magic == RAX_MAGIC {
                return true;
            }
        }
        return false;
    }
    if path.is_dir() {
        if path.join(MANIFEST_FILENAME).is_file() {
            return true;
        }
        // Single .rax file inside a directory without safetensors.
        if !path.join("model.safetensors").is_file()
            && !path.join("model.safetensors.index.json").is_file()
            && find_single_rax_in_dir(path).is_some()
        {
            return true;
        }
    }
    false
}

fn find_single_rax_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut found = Vec::new();
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("rax"))
        {
            found.push(p);
        }
    }
    found.sort();
    if found.len() == 1 {
        found.into_iter().next()
    } else {
        None
    }
}

/// Load raw `tokenizer.json` bytes from either a standard checkpoint directory
/// (`tokenizer.json` / `tokenizer-compat/tokenizer.json`) or an embedded `.rax` asset.
pub fn load_tokenizer_bytes(path: &Path) -> Result<Vec<u8>, String> {
    if path.is_dir() {
        let primary = path.join("tokenizer.json");
        if primary.is_file() {
            return fs::read(&primary).map_err(|e| format!("{}: {e}", primary.display()));
        }
        let compat = path.join("tokenizer-compat").join("tokenizer.json");
        if compat.is_file() {
            return fs::read(&compat).map_err(|e| format!("{}: {e}", compat.display()));
        }
    }
    if is_rax_path(path) {
        // SAFETY: reading immutable checkpoint metadata.
        let reader = unsafe { RaxReader::open(path) }?;
        if let Some(bytes) = reader.asset_bytes("tokenizer.json")? {
            return Ok(bytes.into_owned());
        }
        // Multi-variant HF `.rax` repos may store `tokenizer.json` alongside `.rax` shards
        // inside the snapshot directory (`.../snapshots/<sha>/model-mxfp4.rax`).
        if path.is_file() {
            if let Some(parent) = path.parent() {
                let in_hf_snap = parent
                    .parent()
                    .and_then(|p| p.file_name())
                    .is_some_and(|n| n == "snapshots");
                if in_hf_snap {
                    let sib = parent.join("tokenizer.json");
                    if sib.is_file() {
                        return fs::read(&sib).map_err(|e| format!("{}: {e}", sib.display()));
                    }
                }
            }
        }
    }
    Err(format!(
        "tokenizer.json: not found in {} (also checked tokenizer-compat/tokenizer.json and embedded .rax assets)",
        path.display()
    ))
}

struct OpenedShard {
    path: PathBuf,
    fixed: RaxFixedHeader,
    header: RaxHeader,
    mmap: Mmap,
    file: File,
}

/// Zero-copy mmap reader for single-file and sharded `.rax` checkpoints.
pub struct RaxReader {
    root: PathBuf,
    manifest: Option<RaxManifest>,
    shards: Vec<OpenedShard>,
    tensor_index: HashMap<String, (usize, usize)>,
    tensor_order: Vec<(String, usize, usize)>,
}

impl RaxReader {
    /// Open a `.rax` file or sharded `.rax` directory via read-only private memory mapping.
    ///
    /// # Safety
    /// Underlying `.rax` files must remain unmodified and untruncated for the lifetime of this reader.
    pub unsafe fn open(path: &Path) -> Result<Self, String> {
        if path.is_file() {
            let shard = unsafe { open_single_shard(path) }?;
            let mut tensor_index = HashMap::with_capacity(shard.header.tensors.len());
            let mut tensor_order = Vec::with_capacity(shard.header.tensors.len());
            for (ti, desc) in shard.header.tensors.iter().enumerate() {
                if tensor_index.insert(desc.name.clone(), (0, ti)).is_some() {
                    return Err(format!("duplicate tensor '{}' in {}", desc.name, path.display()));
                }
                tensor_order.push((desc.name.clone(), 0, ti));
            }
            return Ok(Self {
                root: path.to_path_buf(),
                manifest: None,
                shards: vec![shard],
                tensor_index,
                tensor_order,
            });
        }

        if !path.is_dir() {
            return Err(format!("not a .rax file or directory: {}", path.display()));
        }

        let manifest_path = path.join(MANIFEST_FILENAME);
        if !manifest_path.is_file() {
            if let Some(single) = find_single_rax_in_dir(path) {
                let mut reader = unsafe { Self::open(&single) }?;
                reader.root = path.to_path_buf();
                return Ok(reader);
            }
            return Err(format!(
                "missing {MANIFEST_FILENAME} or standalone .rax file in {}",
                path.display()
            ));
        }

        let manifest_bytes =
            fs::read(&manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        let manifest: RaxManifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        if manifest.format_version != RAX_VERSION {
            return Err(format!(
                "unsupported .rax manifest version {}",
                manifest.format_version
            ));
        }
        if manifest.shards.is_empty() {
            return Err("empty shard list in manifest.rax.json".into());
        }

        let mut shards = Vec::with_capacity(manifest.shards.len());
        let mut tensor_index = HashMap::new();
        let mut tensor_order = Vec::new();
        let expected_shard_count = manifest.shards.len();
        for (expected_idx, se) in manifest.shards.iter().enumerate() {
            validate_safe_filename(&se.filename)?;
            if se.shard_index as usize != expected_idx {
                return Err(format!(
                    "manifest shard {} index mismatch: expected {}, got {}",
                    se.filename, expected_idx, se.shard_index
                ));
            }
            let shard_path = path.join(&se.filename);
            let shard = unsafe { open_single_shard(&shard_path) }?;
            if shard.fixed.shard_count as usize != expected_shard_count {
                return Err(format!(
                    "shard {} shard_count mismatch: manifest={}, file={}",
                    se.filename, expected_shard_count, shard.fixed.shard_count
                ));
            }
            if shard.fixed.file_size != se.file_size {
                return Err(format!(
                    "shard {} size mismatch: manifest={}, file={}",
                    se.filename, se.file_size, shard.fixed.file_size
                ));
            }
            if shard.fixed.shard_index as usize != expected_idx {
                return Err(format!(
                    "shard {} index mismatch: expected {}, got {}",
                    se.filename, expected_idx, shard.fixed.shard_index
                ));
            }
            if shard.header.tensors.len() != se.tensor_count {
                return Err(format!(
                    "shard {} tensor_count mismatch: manifest={}, file={}",
                    se.filename, se.tensor_count, shard.header.tensors.len()
                ));
            }
            for (ti, desc) in shard.header.tensors.iter().enumerate() {
                if tensor_index
                    .insert(desc.name.clone(), (expected_idx, ti))
                    .is_some()
                {
                    return Err(format!("duplicate tensor '{}' across .rax shards", desc.name));
                }
                tensor_order.push((desc.name.clone(), expected_idx, ti));
            }
            shards.push(shard);
        }

        Ok(Self {
            root: path.to_path_buf(),
            manifest: Some(manifest),
            shards,
            tensor_index,
            tensor_order,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn is_sharded(&self) -> bool {
        self.manifest.is_some()
    }

    pub fn primary_header(&self) -> &RaxHeader {
        &self.shards[0].header
    }

    pub fn manifest(&self) -> Option<&RaxManifest> {
        self.manifest.as_ref()
    }

    pub fn config(&self) -> &Value {
        self.manifest
            .as_ref()
            .map(|m| &m.config)
            .unwrap_or(&self.shards[0].header.config)
    }

    pub fn generation_config(&self) -> Option<&Value> {
        self.manifest
            .as_ref()
            .and_then(|m| m.generation_config.as_ref())
            .or_else(|| self.shards[0].header.generation_config.as_ref())
    }

    pub fn tokenizer_config(&self) -> Option<&Value> {
        self.manifest
            .as_ref()
            .and_then(|m| m.tokenizer_config.as_ref())
            .or_else(|| self.shards[0].header.tokenizer_config.as_ref())
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.manifest
            .as_ref()
            .and_then(|m| m.chat_template.as_deref())
            .or_else(|| self.shards[0].header.chat_template.as_deref())
    }

    pub fn draft_meta(&self) -> Option<&RaxDraftMeta> {
        self.manifest
            .as_ref()
            .and_then(|m| m.draft_meta.as_ref())
            .or_else(|| self.shards[0].header.draft_meta.as_ref())
    }

    /// Read an embedded asset (zero-copy borrow from shard 0) or companion file in a sharded directory.
    pub fn asset_bytes(&self, name: &str) -> Result<Option<Cow<'_, [u8]>>, String> {
        let mut comps = Path::new(name).components();
        if !matches!(comps.next(), Some(Component::Normal(_))) || comps.next().is_some() {
            return Err(format!("invalid .rax asset name '{name}'"));
        }
        if let Some(desc) = self.shards[0].header.assets.get(name) {
            let start = (self.shards[0].fixed.data_offset + desc.offset) as usize;
            let end = start + desc.byte_len as usize;
            return Ok(Some(Cow::Borrowed(&self.shards[0].mmap[start..end])));
        }
        if self.root.is_dir() {
            let candidate = self.root.join(name);
            if candidate.is_file() {
                let bytes =
                    fs::read(&candidate).map_err(|e| format!("{}: {e}", candidate.display()))?;
                return Ok(Some(Cow::Owned(bytes)));
            }
        }
        Ok(None)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensor_order.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_order.iter().map(|(n, _, _)| n.as_str())
    }

    pub fn tensors(&self) -> impl Iterator<Item = &RaxTensorDesc> {
        self.tensor_order
            .iter()
            .map(|(_, si, ti)| &self.shards[*si].header.tensors[*ti])
    }

    pub fn tensor_desc(&self, name: &str) -> Option<&RaxTensorDesc> {
        let &(si, ti) = self.tensor_index.get(name)?;
        Some(&self.shards[si].header.tensors[ti])
    }

    /// Zero-copy mmap slice for tensor `name`. Guaranteed 256-byte aligned relative to shard file start.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let &(si, ti) = self
            .tensor_index
            .get(name)
            .ok_or_else(|| format!("missing .rax tensor '{name}'"))?;
        let shard = &self.shards[si];
        let desc = &shard.header.tensors[ti];
        let start = (shard.fixed.data_offset + desc.offset) as usize;
        let end = start + desc.byte_len as usize;
        Ok(&shard.mmap[start..end])
    }

    /// Zero-copy 256-byte-aligned weight/scale/bias plane views for a `PrepackedQuant` tensor.
    pub fn quant_planes(&self, name: &str) -> Result<RaxQuantPlanes<'_>, String> {
        let desc = self
            .tensor_desc(name)
            .ok_or_else(|| format!("missing .rax tensor '{name}'"))?;
        let RaxTensorStorage::PrepackedQuant {
            format,
            rows,
            cols,
            scales_offset,
            scales_bytes,
            biases_offset,
            biases_bytes,
            tensor_scale,
            ..
        } = &desc.storage
        else {
            return Err(format!("tensor '{name}' is raw, not PrepackedQuant"));
        };
        let fmt = QuantFormat::parse(format)?;
        let layout = fmt.layout(*rows, *cols)?;
        let packed = self.tensor_bytes(name)?;
        let data = &packed[..layout.data_bytes];
        let scales = if *scales_bytes > 0 {
            let so = *scales_offset as usize;
            &packed[so..so + *scales_bytes as usize]
        } else {
            &[]
        };
        let biases = if *biases_bytes > 0 {
            let bo = *biases_offset as usize;
            &packed[bo..bo + *biases_bytes as usize]
        } else {
            &[]
        };
        Ok(RaxQuantPlanes {
            format: fmt,
            rows: *rows,
            cols: *cols,
            tensor_scale: *tensor_scale,
            packed,
            data,
            scales,
            biases,
        })
    }

    /// Reconstruct a [`QuantMatrix`] directly from a `PrepackedQuant` tensor with zero re-quantization.
    pub fn to_quant_matrix(&self, name: &str) -> Result<QuantMatrix, String> {
        let p = self.quant_planes(name)?;
        QuantMatrix::from_packed_bytes(p.format, p.rows, p.cols, p.packed, p.tensor_scale)
    }

    /// Verify SHA-256 integrity of every shard's header, entire payload section, all tensors,
    /// and all embedded assets.
    pub fn verify(&self) -> Result<RaxVerifyReport, String> {
        let mut tensors_verified = 0usize;
        let mut assets_verified = 0usize;
        let mut total_bytes_verified = 0u64;

        for (si, shard) in self.shards.iter().enumerate() {
            let h_start = shard.fixed.header_offset as usize;
            let h_end = h_start + shard.fixed.header_len as usize;
            let actual_hdr_sha = sha256_bytes(&shard.mmap[h_start..h_end]);
            if actual_hdr_sha != shard.fixed.header_sha256 {
                return Err(format!(
                    "shard {} header SHA-256 mismatch",
                    shard.path.display()
                ));
            }
            let d_start = shard.fixed.data_offset as usize;
            let d_end = d_start + shard.fixed.data_len as usize;
            let actual_payload_sha = sha256_bytes(&shard.mmap[d_start..d_end]);
            if actual_payload_sha != shard.fixed.payload_sha256 {
                return Err(format!(
                    "shard {} payload SHA-256 mismatch (corrupted or modified file)",
                    shard.path.display()
                ));
            }
            if let Some(m) = &self.manifest {
                let expected = &m.shards[si].payload_sha256;
                if hex_encode(&actual_payload_sha) != *expected {
                    return Err(format!(
                        "shard {} payload SHA-256 does not match manifest.rax.json",
                        shard.path.display()
                    ));
                }
            }
            for (aname, adesc) in &shard.header.assets {
                let start = d_start + adesc.offset as usize;
                let end = start + adesc.byte_len as usize;
                let got = hex_encode(&sha256_bytes(&shard.mmap[start..end]));
                if got != adesc.sha256 {
                    return Err(format!(
                        "embedded asset '{aname}' SHA-256 mismatch in {}",
                        shard.path.display()
                    ));
                }
                assets_verified += 1;
            }
            for t in &shard.header.tensors {
                if let Some(expected_sha) = &t.sha256 {
                    let start = d_start + t.offset as usize;
                    let end = start + t.byte_len as usize;
                    let got = hex_encode(&sha256_bytes(&shard.mmap[start..end]));
                    if got != *expected_sha {
                        return Err(format!(
                            "tensor '{}' SHA-256 mismatch in {}",
                            t.name,
                            shard.path.display()
                        ));
                    }
                }
                tensors_verified += 1;
            }
            total_bytes_verified = total_bytes_verified.saturating_add(shard.fixed.file_size);
        }

        Ok(RaxVerifyReport {
            shards_verified: self.shards.len(),
            tensors_verified,
            assets_verified,
            total_bytes_verified,
        })
    }

    /// Build a structured inspection summary for `inferrax inspect`.
    pub fn inspect_summary(&self) -> RaxInspectSummary {
        let mut quant_bytes: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        for t in self.tensors() {
            let label = match &t.storage {
                RaxTensorStorage::Raw { dtype } => format!("raw:{dtype}"),
                RaxTensorStorage::PrepackedQuant { format, .. } => format!("rax:{format}"),
            };
            let entry = quant_bytes.entry(label).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(t.byte_len);
        }
        let total_file_bytes: u64 = self.shards.iter().map(|s| s.fixed.file_size).sum();
        let asset_names: Vec<String> = self.shards[0].header.assets.keys().cloned().collect();
        let arch = self
            .manifest
            .as_ref()
            .map(|m| m.architecture.clone())
            .unwrap_or_else(|| self.shards[0].header.architecture.clone());
        RaxInspectSummary {
            version: self.shards[0].fixed.version,
            producer: self.shards[0].header.producer.clone(),
            is_sharded: self.manifest.is_some(),
            shard_count: self.shards.len(),
            total_file_bytes,
            tensor_count: self.tensor_count(),
            asset_names,
            architecture: arch,
            quant_bytes,
            draft_meta: self.draft_meta().cloned(),
            has_chat_template: self.chat_template().is_some(),
        }
    }

    pub(crate) fn into_checkpoint_parts(self) -> Result<RaxCheckpointParts, String> {
        let config = self.config().clone();
        let generation_config = self.generation_config().cloned().unwrap_or(Value::Null);
        let default_quant = self
            .manifest
            .as_ref()
            .and_then(|m| m.architecture.default_quant.clone())
            .or_else(|| self.shards[0].header.architecture.default_quant.clone());
        let is_standalone_file = self.root.is_file();
        let dir = if is_standalone_file {
            self.root.parent().unwrap_or(&self.root).to_path_buf()
        } else {
            self.root.clone()
        };
        let mut assets = HashMap::new();
        for name in ["preprocessor_config.json", "hadamard.json"] {
            if let Ok(Some(bytes)) = self.asset_bytes(name) {
                if bytes.len() <= (64 << 20) {
                    assets.insert(name.to_owned(), bytes.into_owned());
                }
            }
        }

        let mut shards = Vec::with_capacity(self.shards.len());
        let mut sources = Vec::with_capacity(self.shards.len());
        let mut entries = Vec::with_capacity(self.tensor_order.len());

        for (si, shard) in self.shards.into_iter().enumerate() {
            let data_off = shard.fixed.data_offset as usize;
            for desc in shard.header.tensors {
                let start = data_off + desc.offset as usize;
                let end = start + desc.byte_len as usize;
                let (dtype, rax_quant) = match desc.storage {
                    RaxTensorStorage::Raw { ref dtype } => (str_to_dtype(dtype)?, None),
                    RaxTensorStorage::PrepackedQuant {
                        ref format,
                        rows,
                        cols,
                        tensor_scale,
                        ..
                    } => {
                        let fmt = QuantFormat::parse(format)?;
                        (
                            Dtype::U8,
                            Some(RaxQuantMeta {
                                format: fmt,
                                rows,
                                cols,
                                tensor_scale,
                            }),
                        )
                    }
                };
                entries.push(RaxCheckpointEntry {
                    name: desc.name,
                    shard: si,
                    range: start..end,
                    dtype,
                    shape: desc.shape,
                    rax_quant,
                });
            }
            shards.push(shard.mmap);
            sources.push(shard.file);
        }

        Ok(RaxCheckpointParts {
            dir,
            is_standalone_file,
            config,
            generation_config,
            shards,
            sources,
            entries,
            default_quant,
            assets,
        })
    }
}

fn validate_safe_filename(name: &str) -> Result<(), String> {
    let mut comps = Path::new(name).components();
    if !matches!(comps.next(), Some(Component::Normal(_)))
        || comps.next().is_some()
        || !name.ends_with(".rax")
    {
        return Err(format!("invalid .rax shard filename '{name}'"));
    }
    Ok(())
}

unsafe fn open_single_shard(path: &Path) -> Result<OpenedShard, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.len() < RAX_FIXED_HEADER_LEN as u64 {
        return Err(format!("not a valid .rax file: {}", path.display()));
    }
    // SAFETY: caller upholds immutability contract on mapped checkpoint files.
    let mmap = unsafe { MmapOptions::new().map_copy_read_only(&file) }
        .map_err(|e| format!("mapping {}: {e}", path.display()))?;
    let fixed = RaxFixedHeader::from_bytes(&mmap)?;
    if fixed.file_size != mmap.len() as u64 {
        return Err(format!(
            "{}: file size mismatch (header={}, mapped={})",
            path.display(),
            fixed.file_size,
            mmap.len()
        ));
    }

    let h_start = fixed.header_offset as usize;
    let h_end = h_start + fixed.header_len as usize;
    let hdr_bytes = &mmap[h_start..h_end];
    if (fixed.flags & RAX_FLAG_SHA256) != 0 && sha256_bytes(hdr_bytes) != fixed.header_sha256 {
        return Err(format!(
            "{}: header SHA-256 checksum mismatch",
            path.display()
        ));
    }
    let header: RaxHeader =
        serde_json::from_slice(hdr_bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if header.format_version != fixed.version {
        return Err(format!(
            "{}: JSON format_version {} != binary version {}",
            path.display(),
            header.format_version,
            fixed.version
        ));
    }

    // Validate all tensor and asset bounds and 256-byte alignments up front.
    for (aname, asset) in &header.assets {
        if !asset.offset.is_multiple_of(RAX_ALIGNMENT as u64) {
            return Err(format!("asset '{aname}' offset {} is not 256-byte aligned", asset.offset));
        }
        let end = asset
            .offset
            .checked_add(asset.byte_len)
            .ok_or("asset range overflow")?;
        if end > fixed.data_len {
            return Err(format!("asset '{aname}' exceeds .rax payload bounds"));
        }
    }
    for t in &header.tensors {
        if !t.offset.is_multiple_of(RAX_ALIGNMENT as u64) {
            return Err(format!(
                "tensor '{}' offset {} is not 256-byte aligned",
                t.name, t.offset
            ));
        }
        let end = t
            .offset
            .checked_add(t.byte_len)
            .ok_or("tensor range overflow")?;
        if end > fixed.data_len {
            return Err(format!("tensor '{}' exceeds .rax payload bounds", t.name));
        }
        match &t.storage {
            RaxTensorStorage::Raw { dtype } => {
                let dt = str_to_dtype(dtype)?;
                let elems: usize = t
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| format!("shape overflow for tensor '{}'", t.name))?;
                let expected_bits = elems
                    .checked_mul(dt.bitsize())
                    .ok_or_else(|| format!("byte size overflow for tensor '{}'", t.name))?;
                let expected_bytes = expected_bits / 8;
                if t.byte_len as usize != expected_bytes {
                    return Err(format!(
                        "raw tensor '{}' byte_len {} != expected {} for {:?} {:?}",
                        t.name, t.byte_len, expected_bytes, dt, t.shape
                    ));
                }
            }
            RaxTensorStorage::PrepackedQuant {
                format,
                rows,
                cols,
                group_size,
                scales_offset,
                scales_bytes,
                biases_offset,
                biases_bytes,
                tensor_scale,
            } => {
                let fmt = QuantFormat::parse(format)?;
                if t.shape != [*rows, *cols] {
                    return Err(format!(
                        "pre-packed tensor '{}' shape {:?} != [{rows}, {cols}]",
                        t.name, t.shape
                    ));
                }
                if *group_size != fmt.group_size() {
                    return Err(format!(
                        "pre-packed tensor '{}' group_size {} != expected {}",
                        t.name,
                        group_size,
                        fmt.group_size()
                    ));
                }
                let layout = fmt.layout(*rows, *cols)?;
                if t.byte_len as usize != layout.total_bytes
                    || *scales_offset as usize != layout.scales_offset
                    || *scales_bytes as usize != layout.scales_bytes
                    || *biases_offset as usize != layout.biases_offset
                    || *biases_bytes as usize != layout.biases_bytes
                {
                    return Err(format!(
                        "pre-packed tensor '{}' layout mismatch for {} [{rows}, {cols}]",
                        t.name, format
                    ));
                }
                if !tensor_scale.is_finite() || *tensor_scale <= 0.0 {
                    return Err(format!(
                        "pre-packed tensor '{}' has invalid tensor_scale {tensor_scale}",
                        t.name
                    ));
                }
            }
        }
    }

    Ok(OpenedShard {
        path: path.to_path_buf(),
        fixed,
        header,
        mmap,
        file,
    })
}

// ============================================================================
// Streaming `.rax` Writer (Low-RAM Single-File & Sharded)
// ============================================================================

/// Summary returned after finishing a `.rax` shard write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaxWriteStats {
    pub path: PathBuf,
    pub file_size: u64,
    pub tensor_count: usize,
    pub asset_count: usize,
    pub payload_sha256: String,
}

/// Streaming builder for a single `.rax` file.
///
/// Tensor and asset payloads are streamed to a sibling temporary payload file so peak host RAM
/// stays O(single tensor) even when packing multi-gigabyte models.
pub struct RaxWriter {
    out_path: PathBuf,
    payload_tmp_path: PathBuf,
    payload_writer: BufWriter<File>,
    payload_hasher: Sha256,
    payload_len: u64,
    shard_index: u32,
    shard_count: u32,
    sharded: bool,
    config: Value,
    generation_config: Option<Value>,
    tokenizer_config: Option<Value>,
    chat_template: Option<String>,
    draft_meta: Option<RaxDraftMeta>,
    default_quant: Option<QuantFormat>,
    extra_metadata: BTreeMap<String, Value>,
    assets: BTreeMap<String, RaxAssetDesc>,
    tensors: Vec<RaxTensorDesc>,
    seen_tensors: HashSet<String>,
    quant_summary: BTreeMap<String, usize>,
}

impl RaxWriter {
    pub fn create(out_path: &Path) -> Result<Self, String> {
        Self::create_shard(out_path, 0, 1, false)
    }

    pub fn create_shard(
        out_path: &Path,
        shard_index: u32,
        shard_count: u32,
        sharded: bool,
    ) -> Result<Self, String> {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("creating {}: {e}", parent.display()))?;
            }
        }
        let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{}.{}.{seq}.payload.tmp",
            out_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("shard"),
            std::process::id()
        );
        let payload_tmp_path = out_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(tmp_name);
        let tmp_file = File::create(&payload_tmp_path)
            .map_err(|e| format!("creating {}: {e}", payload_tmp_path.display()))?;
        Ok(Self {
            out_path: out_path.to_path_buf(),
            payload_tmp_path,
            payload_writer: BufWriter::with_capacity(1 << 20, tmp_file),
            payload_hasher: Sha256::new(),
            payload_len: 0,
            shard_index,
            shard_count,
            sharded,
            config: json!({}),
            generation_config: None,
            tokenizer_config: None,
            chat_template: None,
            draft_meta: None,
            default_quant: None,
            extra_metadata: BTreeMap::new(),
            assets: BTreeMap::new(),
            tensors: Vec::new(),
            seen_tensors: HashSet::new(),
            quant_summary: BTreeMap::new(),
        })
    }

    pub fn set_config(&mut self, config: Value) {
        self.config = config;
    }

    pub fn set_generation_config(&mut self, cfg: Value) {
        self.generation_config = Some(cfg);
    }

    pub fn set_tokenizer_config(&mut self, cfg: Value) {
        self.tokenizer_config = Some(cfg);
    }

    pub fn set_chat_template(&mut self, tpl: String) {
        self.chat_template = Some(tpl);
    }

    pub fn set_draft_meta(&mut self, meta: RaxDraftMeta) {
        self.draft_meta = Some(meta);
    }

    pub fn set_default_quant(&mut self, fmt: Option<QuantFormat>) {
        self.default_quant = fmt;
    }

    pub fn insert_metadata(&mut self, key: impl Into<String>, value: Value) {
        self.extra_metadata.insert(key.into(), value);
    }

    pub fn payload_bytes(&self) -> u64 {
        self.payload_len
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    fn write_aligned_payload(&mut self, bytes: &[u8]) -> Result<(u64, String), String> {
        let pad = (align256_u64(self.payload_len) - self.payload_len) as usize;
        if pad > 0 {
            let zeros = [0u8; RAX_ALIGNMENT];
            self.payload_writer
                .write_all(&zeros[..pad])
                .map_err(|e| format!("writing .rax padding: {e}"))?;
            self.payload_hasher.update(&zeros[..pad]);
            self.payload_len += pad as u64;
        }
        let offset = self.payload_len;
        self.payload_writer
            .write_all(bytes)
            .map_err(|e| format!("writing .rax payload: {e}"))?;
        self.payload_hasher.update(bytes);
        self.payload_len += bytes.len() as u64;
        let digest = hex_encode(&sha256_bytes(bytes));
        Ok((offset, digest))
    }

    /// Embed a companion file (e.g. `tokenizer.json`, `chat_template.jinja`) inside the `.rax` file.
    pub fn add_asset(&mut self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let (offset, sha256) = self.write_aligned_payload(bytes)?;
        self.assets.insert(
            name.to_owned(),
            RaxAssetDesc {
                offset,
                byte_len: bytes.len() as u64,
                sha256,
            },
        );
        Ok(())
    }

    /// Append a raw tensor (dense norms, embeddings, 3D MoE weights, integer tables, etc.).
    pub fn add_raw_tensor(
        &mut self,
        name: &str,
        dtype: Dtype,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<(), String> {
        if !self.seen_tensors.insert(name.to_owned()) {
            return Err(format!("duplicate tensor '{name}' in RaxWriter"));
        }
        let elems: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("shape overflow for '{name}'"))?;
        let expected = elems
            .checked_mul(dtype.bitsize())
            .ok_or_else(|| format!("byte size overflow for '{name}'"))?
            / 8;
        if bytes.len() != expected {
            return Err(format!(
                "raw tensor '{name}' byte length {} != expected {} for {:?} {:?}",
                bytes.len(),
                expected,
                dtype,
                shape
            ));
        }
        let (offset, sha256) = self.write_aligned_payload(bytes)?;
        let dt_str = dtype_to_str(dtype).to_owned();
        *self
            .quant_summary
            .entry(format!("raw:{dt_str}"))
            .or_insert(0) += 1;
        self.tensors.push(RaxTensorDesc {
            name: name.to_owned(),
            shape: shape.to_vec(),
            storage: RaxTensorStorage::Raw { dtype: dt_str },
            offset,
            byte_len: bytes.len() as u64,
            sha256: Some(sha256),
        });
        Ok(())
    }

    /// Append a pre-packed 256-byte-aligned [`QuantMatrix`] ready for zero-requant Metal upload.
    pub fn add_quant_matrix(&mut self, name: &str, qm: &QuantMatrix) -> Result<(), String> {
        if !self.seen_tensors.insert(name.to_owned()) {
            return Err(format!("duplicate tensor '{name}' in RaxWriter"));
        }
        let layout = qm.layout();
        let bytes = qm.as_bytes();
        let (offset, sha256) = self.write_aligned_payload(bytes)?;
        let fmt_name = qm.format().name().to_owned();
        *self
            .quant_summary
            .entry(format!("rax:{fmt_name}"))
            .or_insert(0) += 1;
        self.tensors.push(RaxTensorDesc {
            name: name.to_owned(),
            shape: vec![qm.rows(), qm.cols()],
            storage: RaxTensorStorage::PrepackedQuant {
                format: fmt_name,
                rows: qm.rows(),
                cols: qm.cols(),
                group_size: qm.format().group_size(),
                scales_offset: layout.scales_offset as u64,
                scales_bytes: layout.scales_bytes as u64,
                biases_offset: layout.biases_offset as u64,
                biases_bytes: layout.biases_bytes as u64,
                tensor_scale: qm.tensor_scale(),
            },
            offset,
            byte_len: bytes.len() as u64,
            sha256: Some(sha256),
        });
        Ok(())
    }

    /// Finalize header + payload SHA-256 digests and assemble the complete `.rax` file atomically.
    pub fn finish(mut self) -> Result<RaxWriteStats, String> {
        self.payload_writer
            .flush()
            .map_err(|e| format!("flushing .rax payload: {e}"))?;
        // Pad final payload to 256-byte boundary for clean mmap tail alignment.
        let tail_pad = (align256_u64(self.payload_len) - self.payload_len) as usize;
        if tail_pad > 0 {
            let zeros = [0u8; RAX_ALIGNMENT];
            self.payload_writer
                .write_all(&zeros[..tail_pad])
                .map_err(|e| format!("writing .rax tail padding: {e}"))?;
            self.payload_hasher.update(&zeros[..tail_pad]);
            self.payload_len += tail_pad as u64;
            self.payload_writer
                .flush()
                .map_err(|e| format!("flushing .rax tail: {e}"))?;
        }
        let payload_sha256: [u8; 32] = self.payload_hasher.clone().finalize().into();

        let header = RaxHeader {
            format_version: RAX_VERSION,
            producer: format!("inferrax/{}", env!("CARGO_PKG_VERSION")),
            architecture: RaxArchMeta::from_config(&self.config, self.default_quant),
            quant_summary: self.quant_summary.clone(),
            config: self.config.clone(),
            generation_config: self.generation_config.clone(),
            tokenizer_config: self.tokenizer_config.clone(),
            chat_template: self.chat_template.clone(),
            draft_meta: self.draft_meta.clone(),
            assets: self.assets.clone(),
            extra_metadata: self.extra_metadata.clone(),
            tensors: self.tensors.clone(),
        };
        let header_json =
            serde_json::to_vec(&header).map_err(|e| format!("serializing .rax header: {e}"))?;
        let header_sha256 = sha256_bytes(&header_json);
        let header_offset = RAX_FIXED_HEADER_LEN as u64;
        let header_len = header_json.len() as u64;
        let data_offset = align256_u64(header_offset + header_len);
        let data_len = self.payload_len;
        let file_size = data_offset + data_len;

        let mut flags = RAX_FLAG_SHA256;
        if self.sharded {
            flags |= RAX_FLAG_SHARDED;
        }
        if !self.assets.is_empty() {
            flags |= RAX_FLAG_HAS_ASSETS;
        }
        let fixed = RaxFixedHeader {
            version: RAX_VERSION,
            flags,
            header_offset,
            header_len,
            data_offset,
            data_len,
            file_size,
            shard_index: self.shard_index,
            shard_count: self.shard_count,
            header_sha256,
            payload_sha256,
        };

        let out_tmp_name = format!(
            ".{}.{}.final.tmp",
            self.out_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("shard"),
            std::process::id()
        );
        let final_tmp_path = self
            .out_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(out_tmp_name);

        let write_result = (|| -> Result<(), String> {
            let out_file = File::create(&final_tmp_path)
                .map_err(|e| format!("creating {}: {e}", final_tmp_path.display()))?;
            let mut out = BufWriter::with_capacity(1 << 20, out_file);
            out.write_all(&fixed.to_bytes())
                .map_err(|e| format!("writing fixed header: {e}"))?;
            out.write_all(&header_json)
                .map_err(|e| format!("writing JSON header: {e}"))?;
            let header_pad = (data_offset - (header_offset + header_len)) as usize;
            if header_pad > 0 {
                let zeros = [0u8; RAX_ALIGNMENT];
                out.write_all(&zeros[..header_pad])
                    .map_err(|e| format!("writing header padding: {e}"))?;
            }
            let payload_in = File::open(&self.payload_tmp_path)
                .map_err(|e| format!("reopening payload temp file: {e}"))?;
            let mut reader = BufReader::with_capacity(1 << 20, payload_in);
            let copied = io::copy(&mut reader, &mut out)
                .map_err(|e| format!("copying payload into .rax file: {e}"))?;
            if copied != data_len {
                return Err(format!(
                    "payload copy length mismatch: copied {copied}, expected {data_len}"
                ));
            }
            out.flush()
                .map_err(|e| format!("flushing {}: {e}", final_tmp_path.display()))?;
            drop(out);
            fs::rename(&final_tmp_path, &self.out_path)
                .map_err(|e| format!("renaming {}: {e}", self.out_path.display()))?;
            Ok(())
        })();

        let _ = fs::remove_file(&self.payload_tmp_path);
        if write_result.is_err() {
            let _ = fs::remove_file(&final_tmp_path);
        }
        write_result?;

        Ok(RaxWriteStats {
            path: self.out_path.clone(),
            file_size,
            tensor_count: self.tensors.len(),
            asset_count: self.assets.len(),
            payload_sha256: hex_encode(&payload_sha256),
        })
    }
}

impl Drop for RaxWriter {
    fn drop(&mut self) {
        if self.payload_tmp_path.exists() {
            let _ = fs::remove_file(&self.payload_tmp_path);
        }
    }
}

// ============================================================================
// High-Level Checkpoint Packer (`inferrax pack` / `inferrax convert`)
// ============================================================================

/// Options controlling checkpoint packing into `.rax`.
#[derive(Clone, Debug)]
pub struct PackOptions {
    /// Target quantization format for eligible 2D projection matrices (`None` keeps native format).
    pub quant: Option<QuantFormat>,
    /// Also quantize `lm_head` under 4-bit formats (default `false`, matching runtime behavior).
    pub quant_lm_head: bool,
    /// Minimum matrix rows to pre-pack into `PrepackedQuant` (default `64` for LLMs; set lower for tiny fixtures).
    pub min_rows: usize,
    /// Minimum matrix cols to pre-pack (default `256` for LLMs; always rounded up to format alignment).
    pub min_cols: usize,
    /// Maximum shard payload size in bytes when outputting a sharded directory (`None` = single file if `.rax`, or 4 GiB for dir).
    pub shard_size_bytes: Option<u64>,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            quant: None,
            quant_lm_head: false,
            min_rows: 64,
            min_cols: 256,
            shard_size_bytes: None,
        }
    }
}

/// Summary report returned by [`pack_checkpoint`].
#[derive(Clone, Debug)]
pub struct PackReport {
    pub output_path: PathBuf,
    pub is_sharded: bool,
    pub shard_count: usize,
    pub total_tensors: usize,
    pub prepacked_tensors: usize,
    pub raw_tensors: usize,
    pub total_bytes: u64,
    pub quant_summary: BTreeMap<String, usize>,
}

/// Pack any local SafeTensors, MLX, or `.rax` checkpoint into a single `.rax` file or sharded `.rax` directory.
///
/// If `dst` ends with `.rax` (and `opts.shard_size_bytes` is `None`), a single self-contained
/// `.rax` file is produced with `config.json`, `tokenizer.json`, `tokenizer_config.json`,
/// `generation_config.json`, and `chat_template` embedded. Otherwise, a sharded `.rax` directory
/// containing `manifest.rax.json`, `model-00001-of-0000N.rax` shards, and companion metadata files
/// is written.
pub fn pack_checkpoint(
    src: &Path,
    dst: &Path,
    opts: &PackOptions,
    mut on_progress: Option<&mut dyn FnMut(usize, usize, &str)>,
) -> Result<PackReport, String> {
    // SAFETY: caller provides a completed, immutable source checkpoint.
    let ckpt = unsafe { Checkpoint::open(src) }?;

    // Collect companion JSON/tokenizer metadata from either the source directory or source .rax.
    let config = ckpt.config.clone();
    let src_is_standalone_rax = src.is_file() && is_rax_path(src);
    let src_rax_reader = if is_rax_path(src) {
        unsafe { RaxReader::open(src) }.ok()
    } else {
        None
    };
    let src_dir = if src.is_file() {
        src.parent().unwrap_or(src)
    } else {
        src
    };
    let read_optional_bytes = |name: &str| -> Option<Vec<u8>> {
        if let Some(r) = &src_rax_reader {
            if let Ok(Some(b)) = r.asset_bytes(name) {
                return Some(b.into_owned());
            }
        }
        if !src_is_standalone_rax {
            let p = src_dir.join(name);
            if p.is_file() {
                return fs::read(&p).ok();
            }
        }
        None
    };

    let gen_cfg_bytes = read_optional_bytes("generation_config.json");
    let tok_cfg_bytes = read_optional_bytes("tokenizer_config.json");
    let pre_cfg_bytes = read_optional_bytes("preprocessor_config.json");
    let hadamard_bytes = read_optional_bytes("hadamard.json");
    let tok_bytes = load_tokenizer_bytes(src).ok();
    let chat_tpl_bytes = read_optional_bytes("chat_template.jinja");

    let generation_config: Option<Value> = gen_cfg_bytes
        .as_deref()
        .and_then(|b| serde_json::from_slice(b).ok())
        .or_else(|| src_rax_reader.as_ref().and_then(|r| r.generation_config().cloned()));
    let tokenizer_config: Option<Value> = tok_cfg_bytes
        .as_deref()
        .and_then(|b| serde_json::from_slice(b).ok())
        .or_else(|| src_rax_reader.as_ref().and_then(|r| r.tokenizer_config().cloned()));
    let chat_template: Option<String> = chat_tpl_bytes
        .as_deref()
        .and_then(|b| String::from_utf8(b.to_vec()).ok())
        .or_else(|| {
            src_rax_reader
                .as_ref()
                .and_then(|r| r.chat_template().map(ToOwned::to_owned))
        })
        .or_else(|| {
            tokenizer_config
                .as_ref()
                .and_then(|v| v.get("chat_template"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        });
    let effective_default_quant = opts.quant.or_else(|| {
        src_rax_reader
            .as_ref()
            .and_then(|r| r.primary_header().architecture.default_quant.as_deref())
            .and_then(|s| QuantFormat::parse(s).ok())
    });

    let draft_meta = if src_is_standalone_rax {
        src_rax_reader
            .as_ref()
            .and_then(|r| r.draft_meta().cloned())
            .or_else(|| detect_draft_meta(&ckpt, src_dir, false))
    } else {
        detect_draft_meta(&ckpt, src_dir, true)
    };

    // Collect all tensor names in deterministic sorted order.
    let all_names: Vec<String> = {
        let mut v: Vec<String> = ckpt.tensors().map(|(n, _, _)| n.to_owned()).collect();
        v.sort();
        v
    };

    // Determine which 2D weight tensors will be pre-packed and which companion tensors are superseded.
    let mut prepack_targets: BTreeMap<String, QuantFormat> = BTreeMap::new();
    let mut skip_companions: HashSet<String> = HashSet::new();

    if let Some(fmt) = opts.quant {
        for name in &all_names {
            let Some(base) = name.strip_suffix(".weight") else {
                continue;
            };
            if !is_prepack_eligible(&ckpt, base, fmt, opts) {
                continue;
            }
            prepack_targets.insert(name.clone(), fmt);
            for suffix in [
                "scales",
                "biases",
                "weight_scale_2",
                "tensor_scale",
                "weight_global_scale",
                "global_scale",
            ] {
                let comp = format!("{base}.{suffix}");
                if ckpt.has(&comp) {
                    skip_companions.insert(comp);
                }
            }
        }
    }

    let emit_names: Vec<String> = all_names
        .into_iter()
        .filter(|n| !skip_companions.contains(n))
        .collect();
    let total_tensors = emit_names.len();

    let single_file = dst
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("rax"))
        && opts.shard_size_bytes.is_none();

    let assets_to_embed: Vec<(&str, Vec<u8>)> = {
        let mut v = Vec::new();
        if let Ok(b) = serde_json::to_vec_pretty(&config) {
            v.push(("config.json", b));
        }
        if let Some(b) = &tok_bytes {
            v.push(("tokenizer.json", b.clone()));
        }
        if let Some(b) = &tok_cfg_bytes {
            v.push(("tokenizer_config.json", b.clone()));
        }
        if let Some(b) = &gen_cfg_bytes {
            v.push(("generation_config.json", b.clone()));
        }
        if let Some(b) = &pre_cfg_bytes {
            v.push(("preprocessor_config.json", b.clone()));
        }
        if let Some(b) = &hadamard_bytes {
            v.push(("hadamard.json", b.clone()));
        }
        if let Some(b) = &chat_tpl_bytes {
            v.push(("chat_template.jinja", b.clone()));
        }
        v
    };

    if single_file {
        let mut writer = RaxWriter::create(dst)?;
        writer.set_config(config);
        writer.set_default_quant(effective_default_quant);
        if let Some(gc) = generation_config {
            writer.set_generation_config(gc);
        }
        if let Some(tc) = tokenizer_config {
            writer.set_tokenizer_config(tc);
        }
        if let Some(ct) = chat_template {
            writer.set_chat_template(ct);
        }
        if let Some(dm) = draft_meta {
            writer.set_draft_meta(dm);
        }
        for (aname, bytes) in &assets_to_embed {
            writer.add_asset(aname, bytes)?;
        }

        let mut prepacked_tensors = 0usize;
        let mut raw_tensors = 0usize;
        for (idx, name) in emit_names.iter().enumerate() {
            if let Some(cb) = on_progress.as_deref_mut() {
                cb(idx + 1, total_tensors, name);
            }
            if let Some(&fmt) = prepack_targets.get(name) {
                let qm = pack_tensor_to_quant(&ckpt, name, fmt)?;
                writer.add_quant_matrix(name, &qm)?;
                prepacked_tensors += 1;
            } else if let Some(qm) = ckpt.existing_rax_quant_matrix(name)? {
                writer.add_quant_matrix(name, &qm)?;
                prepacked_tensors += 1;
            } else {
                let (dtype, shape, bytes) = ckpt.raw_tensor(name)?;
                writer.add_raw_tensor(name, dtype, shape, bytes)?;
                raw_tensors += 1;
            }
        }
        let quant_summary = writer.quant_summary.clone();
        let stats = writer.finish()?;
        return Ok(PackReport {
            output_path: stats.path,
            is_sharded: false,
            shard_count: 1,
            total_tensors,
            prepacked_tensors,
            raw_tensors,
            total_bytes: stats.file_size,
            quant_summary,
        });
    }

    // Sharded `.rax` directory output.
    fs::create_dir_all(dst).map_err(|e| format!("creating {}: {e}", dst.display()))?;
    let max_shard_bytes = opts.shard_size_bytes.unwrap_or(4u64 << 30).max(4096);

    // Pre-plan shard assignment so `shard_count` in every shard header is exact on the first pass!
    let mut shard_plan: Vec<Vec<String>> = Vec::new();
    let mut cur_shard: Vec<String> = Vec::new();
    let mut cur_bytes: u64 = assets_to_embed
        .iter()
        .map(|(_, b)| align256_u64(b.len() as u64))
        .sum();
    for name in &emit_names {
        let est = estimate_tensor_bytes(&ckpt, name, prepack_targets.get(name).copied())?;
        if !cur_shard.is_empty() && cur_bytes.saturating_add(est) > max_shard_bytes {
            shard_plan.push(std::mem::take(&mut cur_shard));
            cur_bytes = 0;
        }
        cur_shard.push(name.clone());
        cur_bytes = cur_bytes.saturating_add(align256_u64(est));
    }
    if !cur_shard.is_empty() || shard_plan.is_empty() {
        shard_plan.push(cur_shard);
    }
    let shard_count = shard_plan.len() as u32;

    let mut shard_entries = Vec::with_capacity(shard_plan.len());
    let mut tensor_map = BTreeMap::new();
    let mut quant_summary: BTreeMap<String, usize> = BTreeMap::new();
    let mut prepacked_tensors = 0usize;
    let mut raw_tensors = 0usize;
    let mut total_bytes = 0u64;
    let mut done = 0usize;

    for (si, names) in shard_plan.into_iter().enumerate() {
        let filename = format!("model-{:05}-of-{:05}.rax", si + 1, shard_count);
        let shard_path = dst.join(&filename);
        let mut writer = RaxWriter::create_shard(&shard_path, si as u32, shard_count, true)?;
        writer.set_config(config.clone());
        writer.set_default_quant(effective_default_quant);
        if let Some(gc) = &generation_config {
            writer.set_generation_config(gc.clone());
        }
        if let Some(tc) = &tokenizer_config {
            writer.set_tokenizer_config(tc.clone());
        }
        if let Some(ct) = &chat_template {
            writer.set_chat_template(ct.clone());
        }
        if let Some(dm) = &draft_meta {
            writer.set_draft_meta(dm.clone());
        }
        if si == 0 {
            for (aname, bytes) in &assets_to_embed {
                writer.add_asset(aname, bytes)?;
            }
        }
        for name in names {
            done += 1;
            if let Some(cb) = on_progress.as_deref_mut() {
                cb(done, total_tensors, &name);
            }
            if let Some(&fmt) = prepack_targets.get(&name) {
                let qm = pack_tensor_to_quant(&ckpt, &name, fmt)?;
                writer.add_quant_matrix(&name, &qm)?;
                prepacked_tensors += 1;
            } else if let Some(qm) = ckpt.existing_rax_quant_matrix(&name)? {
                writer.add_quant_matrix(&name, &qm)?;
                prepacked_tensors += 1;
            } else {
                let (dtype, shape, bytes) = ckpt.raw_tensor(&name)?;
                writer.add_raw_tensor(&name, dtype, shape, bytes)?;
                raw_tensors += 1;
            }
            tensor_map.insert(name, si);
        }
        for (k, v) in &writer.quant_summary {
            *quant_summary.entry(k.clone()).or_insert(0) += v;
        }
        let stats = writer.finish()?;
        total_bytes = total_bytes.saturating_add(stats.file_size);
        shard_entries.push(RaxShardEntry {
            filename,
            shard_index: si as u32,
            file_size: stats.file_size,
            payload_sha256: stats.payload_sha256,
            tensor_count: stats.tensor_count,
        });
    }

    // Write companion JSON/tokenizer files into the sharded directory for HF Hub browsing & tooling.
    let mut companion_files = BTreeMap::new();
    for (aname, bytes) in &assets_to_embed {
        let out_p = dst.join(aname);
        fs::write(&out_p, bytes).map_err(|e| format!("writing {}: {e}", out_p.display()))?;
        companion_files.insert((*aname).to_owned(), (*aname).to_owned());
    }
    if !src_is_standalone_rax {
        let mtp_src = src_dir.join("mtp.safetensors");
        if mtp_src.is_file() {
            let mtp_dst = dst.join("mtp.safetensors");
            if mtp_src != mtp_dst {
                fs::copy(&mtp_src, &mtp_dst)
                    .map_err(|e| format!("copying {}: {e}", mtp_dst.display()))?;
            }
            companion_files.insert("mtp.safetensors".to_owned(), "mtp.safetensors".to_owned());
        }
    }

    let manifest = RaxManifest {
        format_version: RAX_VERSION,
        producer: format!("inferrax/{}", env!("CARGO_PKG_VERSION")),
        architecture: RaxArchMeta::from_config(&config, effective_default_quant),
        quant_summary: quant_summary.clone(),
        total_tensors,
        total_bytes,
        shards: shard_entries,
        tensor_map,
        config,
        generation_config,
        tokenizer_config,
        chat_template,
        draft_meta,
        companion_files,
    };
    let manifest_json = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| format!("serializing {MANIFEST_FILENAME}: {e}"))?;
    let manifest_path = dst.join(MANIFEST_FILENAME);
    fs::write(&manifest_path, &manifest_json)
        .map_err(|e| format!("writing {}: {e}", manifest_path.display()))?;

    Ok(PackReport {
        output_path: dst.to_path_buf(),
        is_sharded: true,
        shard_count: shard_count as usize,
        total_tensors,
        prepacked_tensors,
        raw_tensors,
        total_bytes,
        quant_summary,
    })
}

fn detect_draft_meta(ckpt: &Checkpoint, src_dir: &Path, check_dir: bool) -> Option<RaxDraftMeta> {
    if ckpt.is_inkling2_mtp_target() {
        let companion = (check_dir && src_dir.join("mtp.safetensors").is_file())
            .then(|| "mtp.safetensors".to_owned());
        return Some(RaxDraftMeta {
            kind: "inkling2_mtp".to_owned(),
            companion_file: companion,
            recommended_quant: Some("mxfp8".to_owned()),
            lookahead: Some(ckpt.default_mtp_lookahead().max(4)),
            config: ckpt.config.get("mtp_config").cloned(),
        });
    }
    if ckpt.has_qwen4_mtp() {
        return Some(RaxDraftMeta {
            kind: "qwen4_mtp".to_owned(),
            companion_file: None,
            recommended_quant: None,
            lookahead: Some(3),
            config: None,
        });
    }
    if ckpt.has_mistral5_mtp() {
        return Some(RaxDraftMeta {
            kind: "mistral5_mtp".to_owned(),
            companion_file: None,
            recommended_quant: None,
            lookahead: Some(3),
            config: None,
        });
    }
    None
}

fn is_prepack_eligible(ckpt: &Checkpoint, base: &str, fmt: QuantFormat, opts: &PackOptions) -> bool {
    let Ok(m) = ckpt.inspect_matrix(base) else {
        return false;
    };
    let is_tiny_or_special = base.starts_with("mtp.")
        || base.contains(".mtp.")
        || base.ends_with(".eagle_linear")
        || base.ends_with(".gate")
        || base.ends_with(".shared_expert_gate")
        || base.contains(".w_decay_beta")
        || base.ends_with(".in_proj_a")
        || base.ends_with(".in_proj_b")
        || base.contains(".indexer.")
        || base.ends_with(".wk")
        || base.ends_with(".weights_proj")
        || base.contains(".ple.")
        || base.contains("hyper_connection")
        || base.contains("mix_weight")
        || base.contains(".block_inject_weight")
        || base.contains(".shared_expert.")
        || base.contains(".switch_mlp.")
        || base.contains(".experts.")
        || base.ends_with("embed_tokens")
        || base.contains("vision")
        || base.starts_with("visual.")
        || base.contains(".visual.");
    let is_lm_head = base.ends_with(".lm_head") || base == "lm_head";
    let is_4bit = matches!(
        fmt,
        QuantFormat::Int4Affine
            | QuantFormat::MxInt4
            | QuantFormat::MxFp4
            | QuantFormat::NvFp4
            | QuantFormat::Int4Row
    );
    let min_cols = opts.min_cols.max(fmt.cols_alignment());
    !is_tiny_or_special
        && !(is_lm_head && is_4bit && !opts.quant_lm_head)
        && m.rows >= opts.min_rows
        && m.width >= min_cols
        && m.width.is_multiple_of(fmt.cols_alignment())
}

fn pack_tensor_to_quant(
    ckpt: &Checkpoint,
    name: &str,
    fmt: QuantFormat,
) -> Result<QuantMatrix, String> {
    let base = name
        .strip_suffix(".weight")
        .ok_or_else(|| format!("expected '.weight' suffix on '{name}'"))?;
    // Reuse pre-packed bytes directly when repacking without format change!
    if let Some(existing) = ckpt.existing_rax_quant_matrix(name)? {
        if existing.format() == fmt {
            return Ok(existing);
        }
        let deq = existing.dequantize_f32();
        return QuantMatrix::from_f32(fmt, existing.rows(), existing.cols(), &deq);
    }
    let m = ckpt.inspect_matrix(base)?;
    if let Some(nq) = m.native_quant {
        let qm = QuantMatrix::from_raw_planes(
            nq.format,
            m.rows,
            m.width,
            m.data,
            nq.scales,
            nq.tensor_scale,
        )?;
        if nq.format == fmt {
            return Ok(qm);
        }
        let deq = qm.dequantize_f32();
        return QuantMatrix::from_f32(fmt, m.rows, m.width, &deq);
    }
    QuantMatrix::from_checkpoint_matrix(fmt, m.rows, m.width, m.dtype, m.data, m.affine)
}

fn estimate_tensor_bytes(
    ckpt: &Checkpoint,
    name: &str,
    target_fmt: Option<QuantFormat>,
) -> Result<u64, String> {
    if let Some(fmt) = target_fmt {
        if let Some(base) = name.strip_suffix(".weight") {
            let m = ckpt.inspect_matrix(base)?;
            return Ok(fmt.layout(m.rows, m.width)?.total_bytes as u64);
        }
    }
    let (_, _, bytes) = ckpt.raw_tensor(name)?;
    Ok(bytes.len() as u64)
}

/// Collect the list of all shard filenames referenced by a `.rax` path (for HF push / inspection).
pub fn collect_rax_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(format!("path does not exist: {}", path.display()));
    }
    let mut files = BTreeSet::new();
    for entry in fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.starts_with('.') {
            continue;
        }
        files.insert(p);
    }
    Ok(files.into_iter().collect())
}
