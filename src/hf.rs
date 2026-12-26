//! Direct Hugging Face Hub read, cache resolution, and publish/LFS upload client for `inferrax`.
//!
//! Pure synchronous Rust networking built on `std::net::TcpStream` + `rustls` + `webpki-roots`
//! (zero async runtime dependencies). Supports:
//! - Unified `--model <spec>` resolution across local directories, local `.rax` files, and
//!   Hugging Face Hub repositories (`org/repo`, `org/repo@revision`, `org/repo:subpath`,
//!   `org/repo@revision:subpath`, or `hf://...`).
//! - Standard Hugging Face cache lookup (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `~/.cache/huggingface/hub`)
//!   before issuing any network call.
//! - Resumable HTTP `Range` downloads with live Cyberpunk HUD progress bars, cross-origin
//!   redirect `Authorization` stripping, and companion draft/MTP auto-detection.
//! - Direct Hugging Face Hub publishing (`inferrax push` / `inferrax pack --push`) via the
//!   Hub Repo Create, Preupload, Git LFS Batch (basic + multipart), and NDJSON Commit APIs.

use crate::quant::QuantFormat;
use crate::rax::{self, PackOptions, RaxManifest};
use crate::ui;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static NEXT_STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const USER_AGENT: &str = concat!("inferrax/", env!("CARGO_PKG_VERSION"));
const IO_CHUNK_BYTES: usize = 128 * 1024;
const MAX_REDIRECTS: usize = 10;
const LFS_FALLBACK_THRESHOLD: u64 = 10 * 1024 * 1024;

// ============================================================================
// Model Specification Parser (`local path` vs `org/repo[@rev][:subpath]`)
// ============================================================================

/// Parsed Hugging Face repository reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfRepoSpec {
    pub repo_id: String,
    pub revision: Option<String>,
    pub subpath: Option<String>,
}

impl HfRepoSpec {
    pub fn effective_revision(&self) -> &str {
        self.revision.as_deref().unwrap_or("main")
    }

    pub fn display_name(&self) -> String {
        let mut s = self.repo_id.clone();
        if let Some(rev) = &self.revision {
            if rev != "main" {
                s.push('@');
                s.push_str(rev);
            }
        }
        if let Some(sub) = &self.subpath {
            s.push(':');
            s.push_str(sub);
        }
        s
    }
}

/// Resolved kind of a `--model` specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelSpec {
    Local(PathBuf),
    HuggingFace(HfRepoSpec),
}

/// Parse a user-supplied `--model` string into either a local path or a Hugging Face Hub spec.
pub fn parse_model_spec(raw: &str) -> Result<ModelSpec, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty --model specification".into());
    }

    // Explicit `hf://` scheme always resolves as Hugging Face Hub.
    if let Some(rest) = trimmed.strip_prefix("hf://") {
        return parse_hf_repo_spec(rest).map(ModelSpec::HuggingFace);
    }

    let expanded = expand_tilde(trimmed);
    let path = PathBuf::from(&expanded);

    // Existing filesystem paths or unambiguous local path prefixes stay local.
    if path.exists()
        || trimmed.starts_with('/')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with("~/")
        || trimmed == "."
        || trimmed == ".."
    {
        return Ok(ModelSpec::Local(path));
    }

    // Bare `.rax` filename (no slash) is a local file reference.
    if !trimmed.contains('/') && trimmed.ends_with(".rax") {
        return Ok(ModelSpec::Local(path));
    }

    // Otherwise check if it matches `<org>/<repo>[@<rev>][:<subpath>]`.
    if looks_like_hf_repo(trimmed) {
        return parse_hf_repo_spec(trimmed).map(ModelSpec::HuggingFace);
    }

    // Fall back to local path so callers report a clear missing-path error.
    Ok(ModelSpec::Local(path))
}

/// Parse an explicit Hugging Face repository spec (`org/repo[@rev][:subpath]`).
pub fn parse_hf_repo_spec(raw: &str) -> Result<HfRepoSpec, String> {
    let trimmed = raw.trim().strip_prefix("hf://").unwrap_or(raw.trim());
    let (repo_and_rev, subpath) = match trimmed.split_once(':') {
        Some((left, right)) => {
            let sub = right.trim().trim_start_matches('/');
            if sub.is_empty() {
                return Err(format!("empty subpath after ':' in HF spec '{raw}'"));
            }
            validate_rel_subpath(sub)?;
            (left, Some(sub.to_owned()))
        }
        None => (trimmed, None),
    };

    let (repo_id, revision) = match repo_and_rev.split_once('@') {
        Some((left, right)) => {
            let rev = right.trim();
            validate_revision(rev)?;
            (left.trim(), Some(rev.to_owned()))
        }
        None => (repo_and_rev.trim(), None),
    };

    validate_repo_id(repo_id)?;
    Ok(HfRepoSpec {
        repo_id: repo_id.to_owned(),
        revision,
        subpath,
    })
}

fn looks_like_hf_repo(s: &str) -> bool {
    let before_colon = s.split(':').next().unwrap_or(s);
    let before_at = before_colon.split('@').next().unwrap_or(before_colon);
    validate_repo_id(before_at).is_ok()
}

pub fn validate_repo_id(repo_id: &str) -> Result<(), String> {
    let parts: Vec<&str> = repo_id.split('/').collect();
    if parts.len() != 2 {
        return Err(format!(
            "invalid Hugging Face repo ID '{repo_id}' (expected 'org/repo')"
        ));
    }
    for part in parts {
        if part.is_empty()
            || part == "."
            || part == ".."
            || part.contains("..")
            || !part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(format!(
                "invalid Hugging Face repo ID '{repo_id}' (expected 'org/repo')"
            ));
        }
    }
    Ok(())
}

pub fn validate_revision(rev: &str) -> Result<(), String> {
    let trimmed = rev.trim();
    if trimmed.is_empty()
        || trimmed != rev
        || trimmed.starts_with('/')
        || trimmed.ends_with('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.contains('\r')
        || trimmed.contains('\n')
    {
        return Err(format!("invalid Hugging Face revision '{rev}'"));
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(format!("invalid Hugging Face revision '{rev}'"));
    }
    let mut has_any = false;
    for c in p.components() {
        match c {
            Component::Normal(_) => has_any = true,
            _ => return Err(format!("invalid Hugging Face revision '{rev}'")),
        }
    }
    if !has_any {
        return Err(format!("invalid Hugging Face revision '{rev}'"));
    }
    Ok(())
}

fn validate_commit_sha(sha: &str) -> Result<(), String> {
    if sha.is_empty()
        || sha.contains('/')
        || sha.contains('\\')
        || sha.contains('\0')
        || sha.contains('\r')
        || sha.contains('\n')
        || sha == "."
        || sha == ".."
    {
        return Err(format!("invalid Hugging Face commit sha '{sha}'"));
    }
    let mut comps = Path::new(sha).components();
    if !matches!(comps.next(), Some(Component::Normal(_))) || comps.next().is_some() {
        return Err(format!("invalid Hugging Face commit sha '{sha}'"));
    }
    Ok(())
}

fn validate_rel_subpath(sub: &str) -> Result<(), String> {
    let p = Path::new(sub);
    if p.is_absolute() {
        return Err(format!("HF subpath must be relative: '{sub}'"));
    }
    for c in p.components() {
        if !matches!(c, Component::Normal(_)) {
            return Err(format!("invalid HF subpath '{sub}'"));
        }
    }
    Ok(())
}

fn expand_tilde(s: &str) -> String {
    if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return format!("{home}/{rest}");
        }
    }
    s.to_owned()
}

// ============================================================================
// Cache & Authentication Discovery
// ============================================================================

/// Locate the Hugging Face Hub cache directory (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`).
pub fn hf_hub_cache_dir() -> PathBuf {
    if let Ok(v) = env::var("HF_HUB_CACHE") {
        if !v.trim().is_empty() {
            return PathBuf::from(expand_tilde(v.trim()));
        }
    }
    if let Ok(v) = env::var("HF_HOME") {
        if !v.trim().is_empty() {
            return PathBuf::from(expand_tilde(v.trim())).join("hub");
        }
    }
    if let Ok(v) = env::var("XDG_CACHE_HOME") {
        if !v.trim().is_empty() {
            return PathBuf::from(expand_tilde(v.trim()))
                .join("huggingface")
                .join("hub");
        }
    }
    let home = env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home)
        .join(".cache")
        .join("huggingface")
        .join("hub")
}

fn sanitize_token(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains(['\r', '\n', '\0']) {
        return None;
    }
    Some(trimmed.to_owned())
}

/// Resolve a Hugging Face Hub authentication token from explicit override, env vars, or token file.
pub fn resolve_hf_token(explicit: Option<&str>) -> Option<String> {
    if let Some(t) = explicit.and_then(sanitize_token) {
        return Some(t);
    }
    for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(v) = env::var(key) {
            if let Some(t) = sanitize_token(&v) {
                return Some(t);
            }
        }
    }
    let mut token_paths = Vec::new();
    if let Ok(tp) = env::var("HF_TOKEN_PATH") {
        if !tp.trim().is_empty() {
            token_paths.push(PathBuf::from(expand_tilde(tp.trim())));
        }
    }
    if let Ok(hf_home) = env::var("HF_HOME") {
        if !hf_home.trim().is_empty() {
            token_paths.push(PathBuf::from(expand_tilde(hf_home.trim())).join("token"));
        }
    }
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            token_paths.push(
                PathBuf::from(expand_tilde(xdg.trim()))
                    .join("huggingface")
                    .join("token"),
            );
        }
    }
    if let Ok(home) = env::var("HOME") {
        token_paths.push(
            PathBuf::from(home)
                .join(".cache")
                .join("huggingface")
                .join("token"),
        );
    }
    for p in token_paths {
        if let Ok(content) = fs::read_to_string(&p) {
            if let Some(t) = sanitize_token(&content) {
                return Some(t);
            }
        }
    }
    None
}

/// Resolve the Hugging Face Hub endpoint URL (`HF_ENDPOINT` env var or `https://huggingface.co`).
pub fn hf_endpoint(explicit: Option<&str>) -> String {
    if let Some(ep) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return ep.trim_end_matches('/').to_owned();
    }
    if let Ok(ep) = env::var("HF_ENDPOINT") {
        let trimmed = ep.trim();
        if !trimmed.is_empty() {
            return trimmed.trim_end_matches('/').to_owned();
        }
    }
    DEFAULT_HF_ENDPOINT.to_owned()
}

/// Compute the Hugging Face Hub cache directory for `org/repo` (`models--org--repo`).
pub fn repo_cache_dir(cache_root: &Path, repo_id: &str) -> PathBuf {
    cache_root.join(format!("models--{}", repo_id.replace('/', "--")))
}

// ============================================================================
// High-Level Resolution & Download API
// ============================================================================

/// Options controlling Hugging Face Hub resolution and downloads.
#[derive(Clone, Debug)]
pub struct HfOptions {
    pub endpoint: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub token: Option<String>,
    pub offline: bool,
    pub preferred_quant: Option<QuantFormat>,
    pub show_progress: bool,
}

impl Default for HfOptions {
    fn default() -> Self {
        let offline = env::var("HF_HUB_OFFLINE")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        Self {
            endpoint: None,
            cache_dir: None,
            token: None,
            offline,
            preferred_quant: None,
            show_progress: true,
        }
    }
}

/// Provenance of a resolved model checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedSource {
    Local,
    HuggingFace {
        repo_id: String,
        revision: String,
        commit_sha: String,
        from_cache: bool,
    },
}

/// Result of resolving `--model <spec>` into a local loadable checkpoint path.
#[derive(Clone, Debug)]
pub struct ResolvedModel {
    pub model_path: PathBuf,
    pub display_name: String,
    pub source: ResolvedSource,
    pub companion_draft: Option<PathBuf>,
}

/// Resolve a `--model` specification (local directory, local `.rax` file, or HF repo ID)
/// into a ready-to-load local path, checking the local HF cache first before downloading.
pub fn resolve_model_spec(spec_str: &str, opts: &HfOptions) -> Result<ResolvedModel, String> {
    match parse_model_spec(spec_str)? {
        ModelSpec::Local(path) => {
            if !path.exists() {
                return Err(format!("model path does not exist: {}", path.display()));
            }
            let display_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("inferrax-model")
                .to_owned();
            let companion_draft = if path.is_dir() {
                detect_companion_draft(&path)
            } else {
                None
            };
            Ok(ResolvedModel {
                model_path: path,
                display_name,
                source: ResolvedSource::Local,
                companion_draft,
            })
        }
        ModelSpec::HuggingFace(repo) => resolve_hf_repo(&repo, opts),
    }
}

/// Resolve a parsed Hugging Face repository spec from cache or by downloading missing files.
pub fn resolve_hf_repo(repo: &HfRepoSpec, opts: &HfOptions) -> Result<ResolvedModel, String> {
    validate_repo_id(&repo.repo_id)?;
    let cache_root = opts.cache_dir.clone().unwrap_or_else(hf_hub_cache_dir);
    let revision = repo.effective_revision().to_owned();
    validate_revision(&revision)?;
    if let Some(sub) = &repo.subpath {
        validate_rel_subpath(sub)?;
    }

    // 1. Fast local cache check (zero network calls if complete snapshot is already cached).
    if let Some((commit_sha, model_path, companion_draft)) = try_resolve_cached_inner(
        &cache_root,
        &repo.repo_id,
        &revision,
        repo.subpath.as_deref(),
        opts.preferred_quant,
        opts.offline,
    ) {
        return Ok(ResolvedModel {
            model_path,
            display_name: repo.display_name(),
            source: ResolvedSource::HuggingFace {
                repo_id: repo.repo_id.clone(),
                revision,
                commit_sha,
                from_cache: true,
            },
            companion_draft,
        });
    }

    if opts.offline {
        return Err(format!(
            "model '{}' (revision '{}') not found in local Hugging Face cache ({}) and offline mode is enabled",
            repo.repo_id,
            revision,
            cache_root.display()
        ));
    }

    // 2. Remote Hugging Face Hub lookup & resumable download into standard HF cache layout.
    let endpoint = hf_endpoint(opts.endpoint.as_deref());
    let token = resolve_hf_token(opts.token.as_deref());
    let client = HttpClient::new()?;

    let info_url = format!(
        "{endpoint}/api/models/{}/revision/{}",
        repo.repo_id,
        percent_encode_path_segment(&revision)
    );
    let info_resp = client.get_json(&info_url, token.as_deref())?;
    let commit_sha = info_resp
        .get("sha")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&revision)
        .to_owned();
    validate_commit_sha(&commit_sha)?;

    let siblings: Vec<String> = info_resp
        .get("siblings")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.get("rfilename").and_then(Value::as_str).map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default();
    if siblings.is_empty() {
        return Err(format!(
            "Hugging Face repository '{}' returned no files for revision '{}'",
            repo.repo_id, revision
        ));
    }

    let plan = select_repo_files(&siblings, repo.subpath.as_deref(), opts.preferred_quant)?;
    let repo_dir = repo_cache_dir(&cache_root, &repo.repo_id);
    let blobs_dir = repo_dir.join("blobs");
    let snap_dir = repo_dir.join("snapshots").join(&commit_sha);
    let refs_dir = repo_dir.join("refs");
    fs::create_dir_all(&blobs_dir).map_err(|e| format!("creating {}: {e}", blobs_dir.display()))?;
    fs::create_dir_all(&snap_dir).map_err(|e| format!("creating {}: {e}", snap_dir.display()))?;
    fs::create_dir_all(&refs_dir).map_err(|e| format!("creating {}: {e}", refs_dir.display()))?;

    let st = ui::Style::stderr();
    let total_files = plan.files.len();
    for (idx, rfilename) in plan.files.iter().enumerate() {
        validate_rel_subpath(rfilename)?;
        download_repo_file(
            &client,
            &endpoint,
            &repo.repo_id,
            &commit_sha,
            rfilename,
            &blobs_dir,
            &snap_dir,
            token.as_deref(),
            opts.show_progress,
            st,
            idx + 1,
            total_files,
        )?;
    }

    // Write refs/<revision> pointing to commit_sha (skip if revision itself looks like a commit hash).
    if !is_hex_sha(&revision) {
        let ref_path = refs_dir.join(&revision);
        if let Some(parent) = ref_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&ref_path, &commit_sha);
    }

    let model_path = match &plan.entry_subpath {
        Some(sub) => snap_dir.join(sub),
        None => snap_dir.clone(),
    };
    let companion_draft = detect_companion_draft(&snap_dir);

    Ok(ResolvedModel {
        model_path,
        display_name: repo.display_name(),
        source: ResolvedSource::HuggingFace {
            repo_id: repo.repo_id.clone(),
            revision,
            commit_sha,
            from_cache: false,
        },
        companion_draft,
    })
}

struct DownloadPlan {
    files: Vec<String>,
    entry_subpath: Option<String>,
}

fn select_repo_files(
    siblings: &[String],
    subpath: Option<&str>,
    preferred_quant: Option<QuantFormat>,
) -> Result<DownloadPlan, String> {
    let mut selected = BTreeSet::new();
    let mut entry_subpath = None;

    if let Some(sub) = subpath {
        let prefix = format!("{}/", sub.trim_end_matches('/'));
        if siblings.iter().any(|f| f == sub) {
            selected.insert(sub.to_owned());
            entry_subpath = Some(sub.to_owned());
            // Include companion config/tokenizer if present alongside a standalone file.
            for meta in [
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "generation_config.json",
                "chat_template.jinja",
            ] {
                if siblings.iter().any(|f| f == meta) {
                    selected.insert(meta.to_owned());
                }
            }
        } else {
            let matches: Vec<&String> = siblings
                .iter()
                .filter(|f| f.starts_with(&prefix))
                .collect();
            if matches.is_empty() {
                return Err(format!("subpath '{sub}' not found in repository"));
            }
            for f in matches {
                selected.insert(f.clone());
            }
            entry_subpath = Some(sub.trim_end_matches('/').to_owned());
        }
        return Ok(DownloadPlan {
            files: selected.into_iter().collect(),
            entry_subpath,
        });
    }

    // Auto-detect `.rax` repository (sharded manifest or standalone `.rax` files).
    let has_rax_manifest = siblings.iter().any(|f| f == "manifest.rax.json");
    let top_rax_files: Vec<&String> = siblings
        .iter()
        .filter(|f| !f.contains('/') && f.ends_with(".rax"))
        .collect();

    if has_rax_manifest {
        selected.insert("manifest.rax.json".to_owned());
        for f in &top_rax_files {
            selected.insert((*f).clone());
        }
    } else if !top_rax_files.is_empty() {
        let chosen = pick_rax_variant(&top_rax_files, preferred_quant);
        selected.insert(chosen.clone());
        if top_rax_files.len() > 1 {
            entry_subpath = Some(chosen);
        }
    } else {
        // Standard SafeTensors / MLX repository.
        let has_index = siblings.iter().any(|f| f == "model.safetensors.index.json");
        for f in siblings {
            if !f.contains('/') && (f.ends_with(".safetensors") || f == "model.safetensors.index.json") {
                // Skip redundant consolidated weight file when sharded index is present.
                if has_index && f == "consolidated.safetensors" {
                    continue;
                }
                selected.insert(f.clone());
            }
        }
    }

    // Common metadata, tokenizer, vision preprocessor, Prism Hadamard, and companion draft/MTP files.
    for f in siblings {
        let is_meta = matches!(
            f.as_str(),
            "config.json"
                | "generation_config.json"
                | "preprocessor_config.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "chat_template.jinja"
                | "tokenizer-compat/tokenizer.json"
                | "hadamard.json"
                | "mtp.safetensors"
        );
        let is_companion_draft = f.starts_with("draft/")
            && (f.ends_with(".json") || f.ends_with(".safetensors") || f.ends_with(".rax"));
        if is_meta || is_companion_draft {
            selected.insert(f.clone());
        }
    }

    if selected.is_empty() {
        return Err("repository contains no recognized .rax or SafeTensors checkpoint files".into());
    }

    Ok(DownloadPlan {
        files: selected.into_iter().collect(),
        entry_subpath,
    })
}

fn pick_rax_variant(candidates: &[&String], preferred: Option<QuantFormat>) -> String {
    if candidates.len() == 1 {
        return candidates[0].clone();
    }
    if let Some(fmt) = preferred {
        let needle = fmt.name().to_ascii_lowercase();
        let alt = needle.replace("-g64", "");
        if let Some(found) = candidates.iter().find(|f| {
            let low = f.to_ascii_lowercase();
            low.contains(&needle) || low.contains(&alt)
        }) {
            return (*found).clone();
        }
    }
    if let Some(found) = candidates.iter().find(|f| f.as_str() == "model.rax") {
        return (*found).clone();
    }
    candidates[0].clone()
}

/// Check the local Hugging Face cache for a complete snapshot before touching the network.
pub fn try_resolve_cached(
    cache_root: &Path,
    repo_id: &str,
    revision: &str,
    subpath: Option<&str>,
    preferred_quant: Option<QuantFormat>,
) -> Option<(String, PathBuf, Option<PathBuf>)> {
    try_resolve_cached_inner(cache_root, repo_id, revision, subpath, preferred_quant, false)
}

fn filename_implies_other_quant(filename: &str, preferred: QuantFormat) -> bool {
    let low = filename.to_ascii_lowercase();
    let needle = preferred.name().to_ascii_lowercase();
    let alt = needle.replace("-g64", "");
    if low.contains(&needle) || low.contains(&alt) {
        return false;
    }
    const KNOWN_TAGS: &[&str] = &[
        "mxfp4", "nvfp4", "mxfp8", "nvfp8", "int4-row", "int8-row", "int4-g64", "int8-g64",
        "mxint4", "mxint8", "bf16", "fp16",
    ];
    KNOWN_TAGS.iter().any(|tag| low.contains(tag))
}

fn try_resolve_cached_inner(
    cache_root: &Path,
    repo_id: &str,
    revision: &str,
    subpath: Option<&str>,
    preferred_quant: Option<QuantFormat>,
    offline: bool,
) -> Option<(String, PathBuf, Option<PathBuf>)> {
    validate_repo_id(repo_id).ok()?;
    validate_revision(revision).ok()?;
    if let Some(sub) = subpath {
        validate_rel_subpath(sub).ok()?;
    }
    let repo_dir = repo_cache_dir(cache_root, repo_id);
    if !repo_dir.is_dir() {
        return None;
    }

    let commit_sha = {
        let ref_file = repo_dir.join("refs").join(revision);
        if let Ok(s) = fs::read_to_string(&ref_file) {
            let t = s.trim().to_owned();
            if !t.is_empty() {
                t
            } else {
                revision.to_owned()
            }
        } else if repo_dir.join("snapshots").join(revision).is_dir() {
            revision.to_owned()
        } else {
            return None;
        }
    };
    validate_commit_sha(&commit_sha).ok()?;

    let snap_dir = repo_dir.join("snapshots").join(&commit_sha);
    if !snap_dir.is_dir() {
        return None;
    }

    let companion = detect_companion_draft(&snap_dir);

    if let Some(sub) = subpath {
        let target = snap_dir.join(sub);
        if target.exists() && is_complete_cached_checkpoint(&target) {
            return Some((commit_sha, target, companion));
        }
        return None;
    }

    // Check for standalone/multi-variant `.rax` files in snapshot dir.
    if !snap_dir.join("manifest.rax.json").is_file() {
        let mut rax_files = Vec::new();
        if let Ok(rd) = fs::read_dir(&snap_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("rax"))
                {
                    if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                        rax_files.push(name.to_owned());
                    }
                }
            }
        }
        rax_files.sort();
        if rax_files.len() == 1 && !offline {
            if let Some(pref) = preferred_quant {
                if filename_implies_other_quant(&rax_files[0], pref) {
                    return None;
                }
            }
        }
        if rax_files.len() > 1 {
            let refs: Vec<&String> = rax_files.iter().collect();
            let chosen = pick_rax_variant(&refs, preferred_quant);
            if !offline {
                if let Some(pref) = preferred_quant {
                    if filename_implies_other_quant(&chosen, pref) {
                        return None;
                    }
                }
            }
            let target = snap_dir.join(chosen);
            if target.is_file() {
                return Some((commit_sha, target, companion));
            }
        }
    }

    if is_complete_cached_checkpoint(&snap_dir) {
        Some((commit_sha, snap_dir, companion))
    } else {
        None
    }
}

fn is_complete_cached_checkpoint(path: &Path) -> bool {
    if path.is_file() {
        let is_mtp = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("mtp.safetensors"));
        return rax::is_rax_path(path) || is_mtp;
    }
    if !path.is_dir() {
        return false;
    }
    // Complete sharded `.rax` checkpoint?
    let manifest_p = path.join("manifest.rax.json");
    if manifest_p.is_file() {
        if let Ok(bytes) = fs::read(&manifest_p) {
            if let Ok(m) = serde_json::from_slice::<RaxManifest>(&bytes) {
                return !m.shards.is_empty()
                    && m.shards.iter().all(|s| path.join(&s.filename).is_file());
            }
        }
        return false;
    }
    // Single `.rax` file inside directory?
    if rax::is_rax_path(path) {
        return true;
    }
    // Standalone MTP drafter repo (e.g. `mtp.safetensors` without full target model)?
    if path.join("mtp.safetensors").is_file() && !path.join("config.json").is_file() {
        return true;
    }
    // Complete SafeTensors checkpoint?
    let cfg_p = path.join("config.json");
    if !cfg_p.is_file() {
        return false;
    }
    let cfg_val = fs::read(&cfg_p)
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    let is_dflash_draft = cfg_val
        .as_ref()
        .is_some_and(|v| v.get("dflash_config").is_some_and(Value::is_object));
    let is_prism = cfg_val
        .as_ref()
        .and_then(|v| v.get("model_type"))
        .and_then(Value::as_str)
        == Some("prism_hadamard_qwen35");
    if is_prism && !path.join("hadamard.json").is_file() {
        return false;
    }
    if !is_dflash_draft
        && !path.join("tokenizer.json").is_file()
        && !path.join("tokenizer-compat").join("tokenizer.json").is_file()
    {
        return false;
    }
    let idx_p = path.join("model.safetensors.index.json");
    if idx_p.is_file() {
        if let Ok(bytes) = fs::read(&idx_p) {
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(map) = v.get("weight_map").and_then(Value::as_object) {
                    let shards: BTreeSet<&str> =
                        map.values().filter_map(Value::as_str).collect();
                    return !shards.is_empty()
                        && shards.iter().all(|f| path.join(f).is_file());
                }
            }
        }
        return false;
    }
    path.join("model.safetensors").is_file()
}

fn detect_companion_draft(path: &Path) -> Option<PathBuf> {
    if !path.is_dir() {
        return None;
    }
    // Prefer bundled DFlash2 `draft/` (highest decode throughput, e.g. 207 tok/s on Inkling-2-Mini
    // and 321 tok/s on Qwen4) when both `draft/` and `mtp.safetensors` are present; users can still
    // select DSpark explicitly via `--draft <repo>:mtp.safetensors`.
    let draft_dir = path.join("draft");
    if draft_dir.is_dir() && draft_dir.join("config.json").is_file() {
        return Some(draft_dir);
    }
    let mtp = path.join("mtp.safetensors");
    if mtp.is_file() {
        // Only auto-attach `mtp.safetensors` when config declares an Inkling-2 MTP target.
        let cfg_p = path.join("config.json");
        let is_ink_mtp = fs::read(&cfg_p)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .is_some_and(|v| {
                let mt = v.get("model_type").and_then(Value::as_str).unwrap_or("");
                let tmt = v
                    .get("text_config")
                    .and_then(|t| t.get("model_type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                (mt.starts_with("inkling2") || tmt.starts_with("inkling2"))
                    && v.get("mtp_config").is_some_and(Value::is_object)
            });
        if is_ink_mtp {
            return Some(mtp);
        }
    }
    None
}

fn is_hex_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[allow(clippy::too_many_arguments)]
fn download_repo_file(
    client: &HttpClient,
    endpoint: &str,
    repo_id: &str,
    commit_sha: &str,
    rfilename: &str,
    blobs_dir: &Path,
    snap_dir: &Path,
    token: Option<&str>,
    show_progress: bool,
    st: ui::Style,
    file_idx: usize,
    file_total: usize,
) -> Result<PathBuf, String> {
    let encoded_path: String = rfilename
        .split('/')
        .map(percent_encode_path_segment)
        .collect::<Vec<_>>()
        .join("/");
    let url = format!("{endpoint}/{repo_id}/resolve/{commit_sha}/{encoded_path}");

    // Probe metadata (ETag & total size) via HEAD (stopping before redirect or following safely).
    let head = client.head_probe(&url, token)?;
    if head.status >= 400 {
        return Err(format_hf_http_error(head.status, &url, &head.body_string()));
    }
    let etag_raw = head
        .header("x-linked-etag")
        .or_else(|| head.header("etag"))
        .unwrap_or("");
    let blob_id = sanitize_etag(etag_raw, rfilename, commit_sha);
    let is_redirect = (300..400).contains(&head.status);
    let expected_size = head
        .header("x-linked-size")
        .or_else(|| (!is_redirect).then(|| head.header("content-length")).flatten())
        .and_then(|v| v.parse::<u64>().ok());

    let blob_path = blobs_dir.join(&blob_id);
    let snap_path = snap_dir.join(rfilename);
    if let Some(parent) = snap_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }

    // Already cached in blobs/?
    if blob_path.is_file() {
        let actual_len = fs::metadata(&blob_path).map(|m| m.len()).unwrap_or(0);
        if expected_size.is_none_or(|sz| sz == actual_len) {
            link_snapshot_blob(&snap_path, &blob_path, rfilename)?;
            return Ok(snap_path);
        }
    }

    let incomplete_path = blobs_dir.join(format!("{blob_id}.incomplete"));
    let mut existing = fs::metadata(&incomplete_path).map(|m| m.len()).unwrap_or(0);
    if let Some(total) = expected_size {
        if existing > total {
            existing = 0;
            let _ = fs::remove_file(&incomplete_path);
        }
    }

    let mut extra_headers: Vec<(String, String)> = Vec::new();
    if existing > 0 {
        extra_headers.push(("Range".into(), format!("bytes={existing}-")));
    }

    let mut resp = client.open_get_stream(&url, token, &extra_headers)?;
    let (mut file, mut downloaded, total_size) = match resp.status {
        206 => {
            let f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&incomplete_path)
                .map_err(|e| format!("opening {}: {e}", incomplete_path.display()))?;
            let total = parse_content_range_total(resp.header("content-range"))
                .or(expected_size)
                .or_else(|| resp.content_length.map(|cl| existing + cl));
            (f, existing, total)
        }
        200 => {
            let f = File::create(&incomplete_path)
                .map_err(|e| format!("creating {}: {e}", incomplete_path.display()))?;
            let total = resp.content_length.or(expected_size);
            (f, 0u64, total)
        }
        416 if existing > 0 && expected_size == Some(existing) => {
            // Already complete in `.incomplete`!
            fs::rename(&incomplete_path, &blob_path)
                .map_err(|e| format!("finalizing {}: {e}", blob_path.display()))?;
            link_snapshot_blob(&snap_path, &blob_path, rfilename)?;
            return Ok(snap_path);
        }
        code => {
            return Err(format_hf_http_error(code, &url, &resp.read_body_lossy()));
        }
    };

    let started = Instant::now();
    let mut last_draw = Instant::now() - Duration::from_secs(1);
    let mut buf = vec![0u8; IO_CHUNK_BYTES];
    let label = format!("[{file_idx}/{file_total}] {rfilename}");

    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("downloading {rfilename}: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("writing {}: {e}", incomplete_path.display()))?;
        downloaded += n as u64;
        if show_progress
            && st.tty
            && !ui::is_dumb_term()
            && last_draw.elapsed() >= Duration::from_millis(80)
        {
            draw_transfer_progress(st, "PULL", &label, downloaded, total_size, started);
            last_draw = Instant::now();
        }
    }
    file.flush()
        .map_err(|e| format!("flushing {}: {e}", incomplete_path.display()))?;
    drop(file);

    if let Some(exp) = total_size {
        if downloaded != exp {
            return Err(format!(
                "incomplete download for {rfilename}: received {downloaded} of {exp} bytes (re-run to resume)"
            ));
        }
    }

    if show_progress {
        finish_transfer_progress(st, "PULL", &label, downloaded, started);
    }

    fs::rename(&incomplete_path, &blob_path)
        .map_err(|e| format!("finalizing {}: {e}", blob_path.display()))?;
    link_snapshot_blob(&snap_path, &blob_path, rfilename)?;
    Ok(snap_path)
}

fn link_snapshot_blob(snap_path: &Path, blob_path: &Path, rfilename: &str) -> Result<(), String> {
    if snap_path.exists() || snap_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(snap_path);
    }
    let depth = rfilename.matches('/').count();
    let mut rel = PathBuf::new();
    for _ in 0..(depth + 2) {
        rel.push("..");
    }
    rel.push("blobs");
    if let Some(blob_name) = blob_path.file_name() {
        rel.push(blob_name);
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&rel, snap_path)
            .map_err(|e| format!("linking {}: {e}", snap_path.display()))?;
    }
    #[cfg(not(unix))]
    {
        fs::copy(blob_path, snap_path)
            .map_err(|e| format!("copying {}: {e}", snap_path.display()))?;
    }
    Ok(())
}

fn sanitize_etag(raw: &str, rfilename: &str, commit_sha: &str) -> String {
    let clean = raw
        .trim()
        .trim_start_matches("W/")
        .trim_matches('"')
        .trim();
    if !clean.is_empty()
        && clean
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return clean.to_owned();
    }
    let mut h = Sha256::new();
    h.update(commit_sha.as_bytes());
    h.update(b":");
    h.update(rfilename.as_bytes());
    hex_encode(&h.finalize())
}

fn parse_content_range_total(header: Option<&str>) -> Option<u64> {
    let h = header?;
    let (_, total) = h.rsplit_once('/')?;
    if total.trim() == "*" {
        return None;
    }
    total.trim().parse().ok()
}

// ============================================================================
// Hugging Face Hub Publish / Upload (`inferrax push`)
// ============================================================================

/// Options for publishing a local checkpoint or `.rax` file to Hugging Face Hub.
#[derive(Clone, Debug)]
pub struct PushOptions {
    pub repo_id: String,
    pub revision: String,
    pub private: bool,
    pub commit_message: String,
    pub quant: Option<QuantFormat>,
    pub shard_size_bytes: Option<u64>,
    pub quant_lm_head: bool,
    pub endpoint: Option<String>,
    pub token: Option<String>,
    pub show_progress: bool,
}

impl PushOptions {
    pub fn new(repo_id: impl Into<String>) -> Self {
        Self {
            repo_id: repo_id.into(),
            revision: "main".into(),
            private: false,
            commit_message: "Upload inferrax checkpoint".into(),
            quant: None,
            shard_size_bytes: None,
            quant_lm_head: false,
            endpoint: None,
            token: None,
            show_progress: true,
        }
    }
}

/// Summary returned after publishing a checkpoint to Hugging Face Hub.
#[derive(Clone, Debug)]
pub struct PushReport {
    pub repo_id: String,
    pub revision: String,
    pub commit_oid: Option<String>,
    pub commit_url: Option<String>,
    pub files_uploaded: usize,
    pub lfs_files: usize,
    pub regular_files: usize,
    pub total_bytes: u64,
}

struct LocalUploadFile {
    rel_path: String,
    disk_path: PathBuf,
    size: u64,
}

/// Create/update a Hugging Face Hub model repository and upload `.rax` (or SafeTensors) artifacts
/// via the Hub Repo Create, Preupload, Git LFS Batch, and NDJSON Commit APIs.
pub fn push_to_hub(source: &Path, opts: &PushOptions) -> Result<PushReport, String> {
    validate_repo_id(&opts.repo_id)?;
    if !source.exists() {
        return Err(format!("push source does not exist: {}", source.display()));
    }
    let token = resolve_hf_token(opts.token.as_deref()).ok_or_else(|| {
        "Hugging Face authentication required to push. Set HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) \
         or write your token to ~/.cache/huggingface/token."
            .to_owned()
    })?;

    // If `--quant` was requested and source isn't already a `.rax` file/dir, pack into a staging dir first.
    let mut temp_staging: Option<PathBuf> = None;
    let upload_root: PathBuf = if let Some(fmt) = opts.quant {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = NEXT_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let staging = env::temp_dir().join(format!(
            "inferrax-push-{}-{ts}-{seq}",
            std::process::id(),
        ));
        let pack_opts = PackOptions {
            quant: Some(fmt),
            quant_lm_head: opts.quant_lm_head,
            shard_size_bytes: opts.shard_size_bytes,
            ..PackOptions::default()
        };
        rax::pack_checkpoint(source, &staging, &pack_opts, None)?;
        temp_staging = Some(staging.clone());
        staging
    } else {
        source.to_path_buf()
    };

    let result = push_prepared_root(&upload_root, opts, &token);
    if let Some(dir) = temp_staging {
        let _ = fs::remove_dir_all(dir);
    }
    result
}

fn push_prepared_root(root: &Path, opts: &PushOptions, token: &str) -> Result<PushReport, String> {
    validate_repo_id(&opts.repo_id)?;
    validate_revision(&opts.revision)?;
    let files = collect_upload_files(root)?;
    if files.is_empty() {
        return Err(format!("no uploadable files found at {}", root.display()));
    }

    let endpoint = hf_endpoint(opts.endpoint.as_deref());
    let client = HttpClient::new()?;
    let st = ui::Style::stderr();

    // 1. Create repository (idempotent: 409 Conflict means it already exists).
    let (org, name) = opts
        .repo_id
        .split_once('/')
        .ok_or("invalid repo_id (expected org/repo)")?;
    let create_url = format!("{endpoint}/api/repos/create");
    let create_body = json!({
        "type": "model",
        "name": name,
        "organization": org,
        "private": opts.private,
    });
    let create_resp = client.post_json(&create_url, Some(token), &create_body)?;
    if !matches!(create_resp.status, 200 | 201 | 409) {
        return Err(format_hf_http_error(
            create_resp.status,
            &create_url,
            &create_resp.body_string(),
        ));
    }

    // 2. Preupload check: ask HF Hub which files use LFS/Xet vs inline regular commit.
    let mut preupload_entries = Vec::with_capacity(files.len());
    for f in &files {
        let sample = read_head_sample(&f.disk_path, 512)?;
        preupload_entries.push(json!({
            "path": f.rel_path,
            "size": f.size,
            "sample": base64_encode(&sample),
        }));
    }
    let preupload_url = format!(
        "{endpoint}/api/models/{}/preupload/{}",
        opts.repo_id,
        percent_encode_path_segment(&opts.revision)
    );
    let preupload_resp = client.post_json(
        &preupload_url,
        Some(token),
        &json!({ "files": preupload_entries }),
    )?;
    if preupload_resp.status != 200 {
        return Err(format_hf_http_error(
            preupload_resp.status,
            &preupload_url,
            &preupload_resp.body_string(),
        ));
    }
    let preupload_val: Value = serde_json::from_slice(&preupload_resp.body)
        .map_err(|e| format!("parsing preupload response: {e}"))?;
    let mut upload_modes: BTreeMap<String, (String, bool)> = BTreeMap::new();
    if let Some(arr) = preupload_val.get("files").and_then(Value::as_array) {
        for item in arr {
            if let Some(path) = item.get("path").and_then(Value::as_str) {
                let mode = item
                    .get("uploadMode")
                    .and_then(Value::as_str)
                    .unwrap_or("regular")
                    .to_owned();
                let ignore = item
                    .get("shouldIgnore")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                upload_modes.insert(path.to_owned(), (mode, ignore));
            }
        }
    }

    let mut lfs_queue: Vec<(&LocalUploadFile, String)> = Vec::new();
    let mut regular_queue: Vec<&LocalUploadFile> = Vec::new();
    for f in &files {
        let (mode, ignore) = upload_modes.get(&f.rel_path).cloned().unwrap_or_else(|| {
            let default_mode = if f.rel_path.ends_with(".rax")
                || f.rel_path.ends_with(".safetensors")
                || f.size >= LFS_FALLBACK_THRESHOLD
            {
                "lfs"
            } else {
                "regular"
            };
            (default_mode.to_owned(), false)
        });
        if ignore {
            continue;
        }
        if mode != "regular" || f.size >= LFS_FALLBACK_THRESHOLD {
            let oid = sha256_file(&f.disk_path)?;
            lfs_queue.push((f, oid));
        } else {
            regular_queue.push(f);
        }
    }

    // 3. Upload LFS objects via Git LFS Batch API (supporting both basic & multipart transfers).
    if !lfs_queue.is_empty() {
        let mut unique_lfs: Vec<(&LocalUploadFile, &str)> = Vec::new();
        let mut seen_oids: HashSet<&str> = HashSet::new();
        for (f, oid) in &lfs_queue {
            if seen_oids.insert(oid.as_str()) {
                unique_lfs.push((*f, oid.as_str()));
            }
        }
        let lfs_url = format!("{endpoint}/{}.git/info/lfs/objects/batch", opts.repo_id);
        let batch_req = json!({
            "operation": "upload",
            "transfers": ["basic", "multipart"],
            "hash_algo": "sha256",
            "objects": unique_lfs.iter().map(|(f, oid)| json!({
                "oid": oid,
                "size": f.size,
            })).collect::<Vec<_>>(),
        });
        let batch_headers = [
            ("Accept", "application/vnd.git-lfs+json"),
            ("Content-Type", "application/vnd.git-lfs+json"),
        ];
        let batch_resp = client.post_bytes(
            &lfs_url,
            Some(token),
            &batch_headers,
            batch_req.to_string().as_bytes(),
        )?;
        if batch_resp.status != 200 {
            return Err(format_hf_http_error(
                batch_resp.status,
                &lfs_url,
                &batch_resp.body_string(),
            ));
        }
        let batch_val: Value = serde_json::from_slice(&batch_resp.body)
            .map_err(|e| format!("parsing LFS batch response: {e}"))?;
        let transfer = batch_val
            .get("transfer")
            .and_then(Value::as_str)
            .unwrap_or("basic");
        let objects = batch_val
            .get("objects")
            .and_then(Value::as_array)
            .ok_or("LFS batch response missing 'objects' array")?;

        let total_lfs = unique_lfs.len();
        for (idx, (f, oid)) in unique_lfs.iter().enumerate() {
            let Some(obj) = objects
                .iter()
                .find(|o| o.get("oid").and_then(Value::as_str) == Some(*oid))
            else {
                return Err(format!("LFS batch response missing object for {}", f.rel_path));
            };
            if let Some(err) = obj.get("error") {
                return Err(format!("LFS error for {}: {err}", f.rel_path));
            }
            let Some(actions) = obj.get("actions").and_then(Value::as_object) else {
                // Already exists on HF Hub (deduplicated!).
                continue;
            };
            let label = format!("[{}/{total_lfs}] {}", idx + 1, f.rel_path);
            let started = Instant::now();
            let mut multipart_etags: Vec<Value> = Vec::new();

            if let Some(upload) = actions.get("upload").and_then(Value::as_object) {
                let header_map = upload.get("header").and_then(Value::as_object);
                if transfer == "multipart"
                    && header_map.is_some_and(|h| h.contains_key("chunk_size"))
                {
                    let hm = header_map.unwrap();
                    let chunk_size: u64 = hm
                        .get("chunk_size")
                        .and_then(Value::as_str)
                        .and_then(|s| s.parse().ok())
                        .or_else(|| hm.get("chunk_size").and_then(Value::as_u64))
                        .filter(|&n| n > 0)
                        .ok_or("invalid multipart chunk_size in LFS response")?;
                    let mut parts: Vec<(usize, String)> = hm
                        .iter()
                        .filter_map(|(k, v)| {
                            let idx_num = k.parse::<usize>().ok()?;
                            let url_s = v.as_str()?.to_owned();
                            Some((idx_num, url_s))
                        })
                        .collect();
                    parts.sort_by_key(|(i, _)| *i);
                    if parts.is_empty() {
                        return Err(format!(
                            "LFS multipart response returned no upload part URLs for {}",
                            f.rel_path
                        ));
                    }
                    let mut uploaded_so_far = 0u64;
                    for (part_idx, (_, part_url)) in parts.into_iter().enumerate() {
                        let offset = (part_idx as u64)
                            .checked_mul(chunk_size)
                            .ok_or("LFS multipart byte offset overflow")?;
                        if offset >= f.size {
                            return Err(format!(
                                "LFS multipart part {} offset {offset} exceeds file size {} for {}",
                                part_idx + 1,
                                f.size,
                                f.rel_path
                            ));
                        }
                        let len = chunk_size.min(f.size.saturating_sub(offset));
                        let mut progress_cb = |delta: u64| {
                            draw_transfer_progress(
                                st,
                                "PUSH",
                                &label,
                                uploaded_so_far + delta,
                                Some(f.size),
                                started,
                            );
                        };
                        let put_resp = client.put_file_slice(
                            &part_url,
                            &[],
                            &f.disk_path,
                            offset,
                            len,
                            if opts.show_progress && st.tty {
                                Some(&mut progress_cb)
                            } else {
                                None
                            },
                        )?;
                        if !(200..300).contains(&put_resp.status) {
                            return Err(format!(
                                "LFS multipart part {} failed ({}) for {}",
                                part_idx + 1,
                                put_resp.status,
                                f.rel_path
                            ));
                        }
                        uploaded_so_far += len;
                        let etag = put_resp
                            .header("etag")
                            .map(|e| e.trim().trim_matches('"').to_owned())
                            .filter(|e| !e.is_empty())
                            .ok_or_else(|| {
                                format!(
                                    "LFS multipart part {} missing ETag header for {}",
                                    part_idx + 1,
                                    f.rel_path
                                )
                            })?;
                        multipart_etags.push(json!({
                            "partNumber": part_idx + 1,
                            "etag": etag,
                        }));
                    }
                    if let Some(complete_href) = upload.get("href").and_then(Value::as_str) {
                        let complete_body = json!({
                            "oid": oid,
                            "parts": multipart_etags,
                        });
                        let comp_resp = client.post_bytes(
                            complete_href,
                            None,
                            &[("Content-Type", "application/json")],
                            complete_body.to_string().as_bytes(),
                        )?;
                        if !(200..300).contains(&comp_resp.status) {
                            return Err(format!(
                                "LFS multipart completion failed ({}) for {}",
                                comp_resp.status, f.rel_path
                            ));
                        }
                    }
                } else {
                    let upload_href = upload
                        .get("href")
                        .and_then(Value::as_str)
                        .ok_or("LFS upload action missing 'href'")?;
                    let mut put_headers: Vec<(String, String)> = Vec::new();
                    if let Some(hm) = header_map {
                        for (k, v) in hm {
                            if let Some(vs) = v.as_str() {
                                put_headers.push((k.clone(), vs.to_owned()));
                            }
                        }
                    }
                    let mut progress_cb = |sent: u64| {
                        draw_transfer_progress(
                            st,
                            "PUSH",
                            &label,
                            sent,
                            Some(f.size),
                            started,
                        );
                    };
                    let put_resp = client.put_file_slice(
                        upload_href,
                        &put_headers,
                        &f.disk_path,
                        0,
                        f.size,
                        if opts.show_progress && st.tty {
                            Some(&mut progress_cb)
                        } else {
                            None
                        },
                    )?;
                    if !(200..300).contains(&put_resp.status) {
                        return Err(format!(
                            "LFS upload failed ({}) for {}: {}",
                            put_resp.status,
                            f.rel_path,
                            put_resp.body_string()
                        ));
                    }
                }
                if opts.show_progress {
                    finish_transfer_progress(st, "PUSH", &label, f.size, started);
                }
            }

            if let Some(verify) = actions.get("verify").and_then(Value::as_object) {
                if let Some(verify_href) = verify.get("href").and_then(Value::as_str) {
                    let mut vheaders: Vec<(String, String)> = vec![
                        ("Content-Type".into(), "application/vnd.git-lfs+json".into()),
                    ];
                    if let Some(hm) = verify.get("header").and_then(Value::as_object) {
                        for (k, v) in hm {
                            if let Some(vs) = v.as_str() {
                                vheaders.push((k.clone(), vs.to_owned()));
                            }
                        }
                    }
                    let vheaders_ref: Vec<(&str, &str)> = vheaders
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.as_str()))
                        .collect();
                    let verify_body = json!({ "oid": oid, "size": f.size }).to_string();
                    let vresp = client.post_bytes(
                        verify_href,
                        None,
                        &vheaders_ref,
                        verify_body.as_bytes(),
                    )?;
                    if !(200..300).contains(&vresp.status) {
                        return Err(format!(
                            "LFS verify failed ({}) for {}: {}",
                            vresp.status,
                            f.rel_path,
                            vresp.body_string()
                        ));
                    }
                }
            }
        }
    }

    // 4. Atomic NDJSON commit referencing all inline regular files and uploaded LFS pointers.
    let mut ndjson = String::new();
    ndjson.push_str(
        &json!({
            "key": "header",
            "value": {
                "summary": opts.commit_message,
                "description": format!("Published by inferrax {}", env!("CARGO_PKG_VERSION")),
            }
        })
        .to_string(),
    );
    ndjson.push('\n');

    for f in &regular_queue {
        let bytes =
            fs::read(&f.disk_path).map_err(|e| format!("reading {}: {e}", f.disk_path.display()))?;
        ndjson.push_str(
            &json!({
                "key": "file",
                "value": {
                    "content": base64_encode(&bytes),
                    "path": f.rel_path,
                    "encoding": "base64",
                }
            })
            .to_string(),
        );
        ndjson.push('\n');
    }
    for (f, oid) in &lfs_queue {
        ndjson.push_str(
            &json!({
                "key": "lfsFile",
                "value": {
                    "path": f.rel_path,
                    "algo": "sha256",
                    "oid": oid,
                    "size": f.size,
                }
            })
            .to_string(),
        );
        ndjson.push('\n');
    }

    let commit_url = format!(
        "{endpoint}/api/models/{}/commit/{}",
        opts.repo_id,
        percent_encode_path_segment(&opts.revision)
    );
    let commit_resp = client.post_bytes(
        &commit_url,
        Some(token),
        &[("Content-Type", "application/x-ndjson")],
        ndjson.as_bytes(),
    )?;
    if !(200..300).contains(&commit_resp.status) {
        return Err(format_hf_http_error(
            commit_resp.status,
            &commit_url,
            &commit_resp.body_string(),
        ));
    }
    let commit_val: Value = serde_json::from_slice(&commit_resp.body).unwrap_or(Value::Null);
    let commit_oid = commit_val
        .get("commitOid")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let commit_url_out = commit_val
        .get("commitUrl")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let total_bytes: u64 = regular_queue
        .iter()
        .map(|f| f.size)
        .chain(lfs_queue.iter().map(|(f, _)| f.size))
        .sum();

    Ok(PushReport {
        repo_id: opts.repo_id.clone(),
        revision: opts.revision.clone(),
        commit_oid,
        commit_url: commit_url_out,
        files_uploaded: regular_queue.len() + lfs_queue.len(),
        lfs_files: lfs_queue.len(),
        regular_files: regular_queue.len(),
        total_bytes,
    })
}

fn collect_upload_files(root: &Path) -> Result<Vec<LocalUploadFile>, String> {
    if root.is_file() {
        let name = root
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid upload filename")?
            .to_owned();
        let size = fs::metadata(root)
            .map_err(|e| format!("{}: {e}", root.display()))?
            .len();
        return Ok(vec![LocalUploadFile {
            rel_path: name,
            disk_path: root.to_path_buf(),
            size,
        }]);
    }
    let mut out = Vec::new();
    collect_dir_recursive(root, root, &mut out)?;
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

fn collect_dir_recursive(
    base: &Path,
    cur: &Path,
    out: &mut Vec<LocalUploadFile>,
) -> Result<(), String> {
    let mut visited = HashSet::new();
    if let Ok(canon) = fs::canonicalize(cur) {
        visited.insert(canon);
    }
    collect_dir_recursive_inner(base, cur, &mut visited, out)
}

fn collect_dir_recursive_inner(
    base: &Path,
    cur: &Path,
    visited: &mut HashSet<PathBuf>,
    out: &mut Vec<LocalUploadFile>,
) -> Result<(), String> {
    for ent in fs::read_dir(cur).map_err(|e| format!("{}: {e}", cur.display()))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let name = ent.file_name();
        let Some(name_s) = name.to_str() else {
            continue;
        };
        if name_s.starts_with('.') || name_s.ends_with(".tmp") || name_s.ends_with(".incomplete") {
            continue;
        }
        let p = ent.path();
        let meta = fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        if meta.is_dir() {
            if let Ok(canon) = fs::canonicalize(&p) {
                if !visited.insert(canon) {
                    continue;
                }
            }
            collect_dir_recursive_inner(base, &p, visited, out)?;
        } else if meta.is_file() {
            let rel = p
                .strip_prefix(base)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            out.push(LocalUploadFile {
                rel_path: rel,
                disk_path: p,
                size: meta.len(),
            });
        }
    }
    Ok(())
}

// ============================================================================
// Minimal Synchronous Rust-Native HTTP/1.1 + Rustls Client
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path_and_query: String,
}

impl ParsedUrl {
    fn parse(raw: &str) -> Result<Self, String> {
        if raw.contains(['\r', '\n', '\0']) {
            return Err(format!("invalid control character in URL: {raw}"));
        }
        let (https, rest) = if let Some(r) = raw.strip_prefix("https://") {
            (true, r)
        } else if let Some(r) = raw.strip_prefix("http://") {
            (false, r)
        } else {
            return Err(format!("unsupported URL scheme: {raw}"));
        };
        let (authority, path_and_query) = match rest.find('/') {
            Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
            None => (rest, "/".to_owned()),
        };
        let default_port = if https { 443 } else { 80 };
        let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            let (h, after) = bracketed
                .split_once(']')
                .ok_or_else(|| format!("malformed IPv6 URL host: {raw}"))?;
            let port = if let Some(p) = after.strip_prefix(':') {
                p.parse::<u16>()
                    .map_err(|_| format!("invalid port in URL: {raw}"))?
            } else {
                default_port
            };
            (h.to_owned(), port)
        } else if let Some((h, p)) = authority.rsplit_once(':') {
            let port = p
                .parse::<u16>()
                .map_err(|_| format!("invalid port in URL: {raw}"))?;
            (h.to_owned(), port)
        } else {
            (authority.to_owned(), default_port)
        };
        if host.is_empty() {
            return Err(format!("missing host in URL: {raw}"));
        }
        Ok(Self {
            https,
            host,
            port,
            path_and_query,
        })
    }

    fn resolve_location(&self, location: &str) -> Result<Self, String> {
        let loc = location.trim();
        if loc.starts_with("http://") || loc.starts_with("https://") {
            return Self::parse(loc);
        }
        if loc.starts_with("//") {
            let scheme = if self.https { "https:" } else { "http:" };
            return Self::parse(&format!("{scheme}{loc}"));
        }
        let path_and_query = if loc.starts_with('/') {
            loc.to_owned()
        } else {
            format!("/{loc}")
        };
        Ok(Self {
            https: self.https,
            host: self.host.clone(),
            port: self.port,
            path_and_query,
        })
    }

    fn same_origin(&self, other: &Self) -> bool {
        self.https == other.https
            && self.host.eq_ignore_ascii_case(&other.host)
            && self.port == other.port
    }

    fn host_header(&self) -> String {
        let is_default = (self.https && self.port == 443) || (!self.https && self.port == 80);
        if is_default {
            self.host.clone()
        } else if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

enum HttpStream {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Read for HttpStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for HttpStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

enum BodyReader {
    Empty,
    Fixed {
        reader: BufReader<HttpStream>,
        remaining: u64,
    },
    Chunked {
        reader: BufReader<HttpStream>,
        chunk_remaining: usize,
        done: bool,
    },
    UntilEof {
        reader: BufReader<HttpStream>,
    },
}

impl Read for BodyReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Empty => Ok(0),
            Self::Fixed { reader, remaining } => {
                if *remaining == 0 {
                    return Ok(0);
                }
                let take = (buf.len() as u64).min(*remaining) as usize;
                let n = reader.read(&mut buf[..take])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("truncated HTTP response body ({remaining} bytes remaining)"),
                    ));
                }
                *remaining -= n as u64;
                Ok(n)
            }
            Self::UntilEof { reader } => reader.read(buf),
            Self::Chunked {
                reader,
                chunk_remaining,
                done,
            } => {
                if *done {
                    return Ok(0);
                }
                while *chunk_remaining == 0 {
                    let mut size_line = String::new();
                    let n = reader.read_line(&mut size_line)?;
                    if n == 0 {
                        *done = true;
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated HTTP chunked response (missing terminator)",
                        ));
                    }
                    let trimmed = size_line
                        .trim_end_matches(['\r', '\n'])
                        .split(';')
                        .next()
                        .unwrap_or("")
                        .trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let len = usize::from_str_radix(trimmed, 16).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid HTTP chunk size")
                    })?;
                    if len == 0 {
                        *done = true;
                        return Ok(0);
                    }
                    *chunk_remaining = len;
                }
                let take = buf.len().min(*chunk_remaining);
                let n = reader.read(&mut buf[..take])?;
                if n == 0 {
                    *done = true;
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated HTTP chunk payload",
                    ));
                }
                *chunk_remaining -= n;
                if *chunk_remaining == 0 {
                    let mut crlf = [0u8; 2];
                    reader.read_exact(&mut crlf)?;
                }
                Ok(n)
            }
        }
    }
}

struct StreamResponse {
    status: u16,
    headers: BTreeMap<String, String>,
    content_length: Option<u64>,
    body: BodyReader,
}

impl StreamResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(String::as_str)
    }

    fn read_body_lossy(&mut self) -> String {
        let mut buf = Vec::new();
        let _ = self.body.by_ref().take(64 * 1024).read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    }
}

impl Read for StreamResponse {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.body.read(buf)
    }
}

struct BufferedResponse {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

impl BufferedResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(String::as_str)
    }

    fn body_string(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

struct HttpClient {
    tls: Arc<ClientConfig>,
}

fn shared_tls_config() -> Result<Arc<ClientConfig>, String> {
    static TLS: OnceLock<Result<Arc<ClientConfig>, String>> = OnceLock::new();
    TLS.get_or_init(|| {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let cfg = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| format!("TLS protocol config error: {e}"))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(Arc::new(cfg))
    })
    .clone()
}

impl HttpClient {
    fn new() -> Result<Self, String> {
        Ok(Self {
            tls: shared_tls_config()?,
        })
    }

    fn connect(&self, url: &ParsedUrl) -> Result<HttpStream, String> {
        let display_addr = url.host_header();
        let addrs: Vec<_> = (url.host.as_str(), url.port)
            .to_socket_addrs()
            .map_err(|e| format!("resolving {display_addr}: {e}"))?
            .collect();
        if addrs.is_empty() {
            return Err(format!("could not resolve host '{display_addr}'"));
        }
        let mut last_err = None;
        let mut tcp = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, Duration::from_secs(30)) {
                Ok(s) => {
                    tcp = Some(s);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let tcp = tcp.ok_or_else(|| {
            format!(
                "connecting to {display_addr}: {}",
                last_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unknown error".into())
            )
        })?;
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(120)));
        if !url.https {
            return Ok(HttpStream::Plain(tcp));
        }
        let server_name = rustls::pki_types::ServerName::try_from(url.host.clone())
            .map_err(|_| format!("invalid TLS hostname '{}'", url.host))?;
        let conn = ClientConnection::new(Arc::clone(&self.tls), server_name)
            .map_err(|e| format!("TLS handshake init for {}: {e}", url.host))?;
        Ok(HttpStream::Tls(Box::new(StreamOwned::new(conn, tcp))))
    }

    fn send_once(
        &self,
        method: &str,
        url: &ParsedUrl,
        headers: &[(String, String)],
        body: Option<&[u8]>,
    ) -> Result<StreamResponse, String> {
        let mut stream = self.connect(url)?;
        let mut req = format!(
            "{method} {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {USER_AGENT}\r\nConnection: close\r\n",
            url.path_and_query,
            url.host_header()
        );
        for (k, v) in headers {
            req.push_str(k);
            req.push_str(": ");
            req.push_str(v);
            req.push_str("\r\n");
        }
        if let Some(b) = body {
            req.push_str(&format!("Content-Length: {}\r\n", b.len()));
        }
        req.push_str("\r\n");
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("sending HTTP request headers: {e}"))?;
        if let Some(b) = body {
            if !b.is_empty() {
                stream
                    .write_all(b)
                    .map_err(|e| format!("sending HTTP request body: {e}"))?;
            }
        }
        stream
            .flush()
            .map_err(|e| format!("flushing HTTP request: {e}"))?;
        read_response_head(stream, method == "HEAD")
    }

    fn head_probe(&self, raw_url: &str, token: Option<&str>) -> Result<BufferedResponse, String> {
        let mut cur = ParsedUrl::parse(raw_url)?;
        let mut send_auth = token.is_some();
        for _ in 0..=MAX_REDIRECTS {
            let mut headers = Vec::new();
            if send_auth {
                if let Some(t) = token {
                    headers.push(("Authorization".into(), format!("Bearer {t}")));
                }
            }
            let resp = self.send_once("HEAD", &cur, &headers, None)?;
            // If Hub returned X-Linked-Etag on redirect, capture it immediately!
            if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                if resp.header("x-linked-etag").is_some() {
                    return Ok(BufferedResponse {
                        status: resp.status,
                        headers: resp.headers,
                        body: Vec::new(),
                    });
                }
                if let Some(loc) = resp.header("location") {
                    let next = cur.resolve_location(loc)?;
                    if !cur.same_origin(&next) {
                        send_auth = false;
                    }
                    cur = next;
                    continue;
                }
            }
            return Ok(BufferedResponse {
                status: resp.status,
                headers: resp.headers,
                body: Vec::new(),
            });
        }
        Err(format!("too many redirects probing {raw_url}"))
    }

    fn open_get_stream(
        &self,
        raw_url: &str,
        token: Option<&str>,
        extra_headers: &[(String, String)],
    ) -> Result<StreamResponse, String> {
        let mut cur = ParsedUrl::parse(raw_url)?;
        let mut send_auth = token.is_some();
        for _ in 0..=MAX_REDIRECTS {
            let mut headers = extra_headers.to_vec();
            if send_auth {
                if let Some(t) = token {
                    headers.push(("Authorization".into(), format!("Bearer {t}")));
                }
            }
            let resp = self.send_once("GET", &cur, &headers, None)?;
            if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                if let Some(loc) = resp.header("location") {
                    let next = cur.resolve_location(loc)?;
                    if !cur.same_origin(&next) {
                        send_auth = false;
                    }
                    cur = next;
                    continue;
                }
            }
            return Ok(resp);
        }
        Err(format!("too many redirects fetching {raw_url}"))
    }

    fn get_json(&self, raw_url: &str, token: Option<&str>) -> Result<Value, String> {
        let mut resp = self.open_get_stream(
            raw_url,
            token,
            &[("Accept".into(), "application/json".into())],
        )?;
        let mut body = Vec::new();
        resp.read_to_end(&mut body)
            .map_err(|e| format!("reading response from {raw_url}: {e}"))?;
        if resp.status != 200 {
            return Err(format_hf_http_error(
                resp.status,
                raw_url,
                &String::from_utf8_lossy(&body),
            ));
        }
        serde_json::from_slice(&body)
            .map_err(|e| format!("invalid JSON from {raw_url}: {e}"))
    }

    fn post_json(
        &self,
        raw_url: &str,
        token: Option<&str>,
        payload: &Value,
    ) -> Result<BufferedResponse, String> {
        let bytes = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
        self.post_bytes(
            raw_url,
            token,
            &[
                ("Accept", "application/json"),
                ("Content-Type", "application/json"),
            ],
            &bytes,
        )
    }

    fn post_bytes(
        &self,
        raw_url: &str,
        token: Option<&str>,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<BufferedResponse, String> {
        let mut cur = ParsedUrl::parse(raw_url)?;
        let mut send_auth = token.is_some();
        for _ in 0..=MAX_REDIRECTS {
            let mut headers: Vec<(String, String)> = extra_headers
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            if send_auth {
                if let Some(t) = token {
                    headers.push(("Authorization".into(), format!("Bearer {t}")));
                }
            }
            let mut resp = self.send_once("POST", &cur, &headers, Some(body))?;
            if matches!(resp.status, 307 | 308) {
                if let Some(loc) = resp.header("location") {
                    let next = cur.resolve_location(loc)?;
                    if !cur.same_origin(&next) {
                        send_auth = false;
                    }
                    cur = next;
                    continue;
                }
            }
            let mut out = Vec::new();
            resp.read_to_end(&mut out)
                .map_err(|e| format!("reading POST response from {raw_url}: {e}"))?;
            return Ok(BufferedResponse {
                status: resp.status,
                headers: resp.headers,
                body: out,
            });
        }
        Err(format!("too many redirects posting to {raw_url}"))
    }

    fn put_file_slice(
        &self,
        raw_url: &str,
        extra_headers: &[(String, String)],
        file_path: &Path,
        offset: u64,
        len: u64,
        mut on_progress: Option<&mut dyn FnMut(u64)>,
    ) -> Result<BufferedResponse, String> {
        let mut cur = ParsedUrl::parse(raw_url)?;
        let mut send_auth = true;
        for _ in 0..=MAX_REDIRECTS {
            let mut stream = self.connect(&cur)?;
            let mut req = format!(
                "PUT {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {USER_AGENT}\r\nConnection: close\r\nContent-Length: {len}\r\n",
                cur.path_and_query,
                cur.host_header()
            );
            for (k, v) in extra_headers {
                if k.eq_ignore_ascii_case("content-length")
                    || k.eq_ignore_ascii_case("host")
                    || (!send_auth && k.eq_ignore_ascii_case("authorization"))
                {
                    continue;
                }
                req.push_str(k);
                req.push_str(": ");
                req.push_str(v);
                req.push_str("\r\n");
            }
            req.push_str("\r\n");
            stream
                .write_all(req.as_bytes())
                .map_err(|e| format!("sending PUT headers: {e}"))?;

            let mut file = File::open(file_path)
                .map_err(|e| format!("opening {}: {e}", file_path.display()))?;
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seeking {}: {e}", file_path.display()))?;
            let mut remaining = len;
            let mut sent = 0u64;
            let mut buf = vec![0u8; IO_CHUNK_BYTES];
            let mut last_cb = Instant::now() - Duration::from_secs(1);
            while remaining > 0 {
                let take = (buf.len() as u64).min(remaining) as usize;
                let n = file
                    .read(&mut buf[..take])
                    .map_err(|e| format!("reading {}: {e}", file_path.display()))?;
                if n == 0 {
                    return Err(format!("unexpected EOF reading {}", file_path.display()));
                }
                stream
                    .write_all(&buf[..n])
                    .map_err(|e| format!("uploading {}: {e}", file_path.display()))?;
                remaining -= n as u64;
                sent += n as u64;
                if let Some(cb) = on_progress.as_deref_mut() {
                    if last_cb.elapsed() >= Duration::from_millis(80) || remaining == 0 {
                        cb(sent);
                        last_cb = Instant::now();
                    }
                }
            }
            stream
                .flush()
                .map_err(|e| format!("flushing PUT upload: {e}"))?;

            let mut resp = read_response_head(stream, false)?;
            if matches!(resp.status, 307 | 308) {
                if let Some(loc) = resp.header("location") {
                    let next = cur.resolve_location(loc)?;
                    if !cur.same_origin(&next) {
                        send_auth = false;
                    }
                    cur = next;
                    continue;
                }
            }
            let mut out = Vec::new();
            resp.read_to_end(&mut out)
                .map_err(|e| format!("reading PUT response: {e}"))?;
            return Ok(BufferedResponse {
                status: resp.status,
                headers: resp.headers,
                body: out,
            });
        }
        Err(format!("too many redirects on PUT {raw_url}"))
    }
}

fn read_response_head(stream: HttpStream, no_body: bool) -> Result<StreamResponse, String> {
    let mut reader = BufReader::with_capacity(16 * 1024, stream);
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|e| format!("reading HTTP status line: {e}"))?;
    if n == 0 {
        return Err("connection closed before HTTP status line".into());
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("malformed HTTP status line: {}", status_line.trim()))?;

    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("reading HTTP headers: {e}"))?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    let content_length = headers
        .get("content-length")
        .and_then(|v| v.parse::<u64>().ok());
    let chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let body = if no_body || matches!(status, 204 | 304) || (100..200).contains(&status) {
        BodyReader::Empty
    } else if chunked {
        BodyReader::Chunked {
            reader,
            chunk_remaining: 0,
            done: false,
        }
    } else if let Some(len) = content_length {
        BodyReader::Fixed {
            reader,
            remaining: len,
        }
    } else {
        BodyReader::UntilEof { reader }
    };

    Ok(StreamResponse {
        status,
        headers,
        content_length,
        body,
    })
}

fn format_hf_http_error(status: u16, url: &str, body: &str) -> String {
    let excerpt = body.trim();
    let detail = if excerpt.len() > 240 {
        let cut = excerpt.floor_char_boundary(240);
        format!("{}...", &excerpt[..cut])
    } else {
        excerpt.to_owned()
    };
    match status {
        401 => format!(
            "Hugging Face Hub returned 401 Unauthorized for {url}. \
             Set HF_TOKEN (or write ~/.cache/huggingface/token). {detail}"
        ),
        403 => format!(
            "Hugging Face Hub returned 403 Forbidden for {url}. \
             Check repository permissions or gated-model access with HF_TOKEN. {detail}"
        ),
        404 => format!(
            "Hugging Face Hub returned 404 Not Found for {url}. \
             Verify the repository ID, revision, or subpath. {detail}"
        ),
        _ => format!("Hugging Face Hub HTTP {status} for {url}: {detail}"),
    }
}

// ============================================================================
// Progress Rendering & Small Utilities
// ============================================================================

fn draw_transfer_progress(
    st: ui::Style,
    verb: &str,
    label: &str,
    done: u64,
    total: Option<u64>,
    started: Instant,
) {
    if !st.tty || ui::is_dumb_term() {
        return;
    }
    let secs = started.elapsed().as_secs_f64().max(1e-3);
    let mb_s = (done as f64 / (1024.0 * 1024.0)) / secs;
    let mut err = io::stderr();
    if let Some(tot) = total.filter(|&t| t > 0) {
        let ratio = (done as f64 / tot as f64).clamp(0.0, 1.0);
        let bar = ui::render_hud_bar(st, ratio, 18, ui::BarTheme::Cyan);
        let pct = ratio * 100.0;
        let _ = write!(
            err,
            "\r\x1b[2K  {} {} {:5.1}%  {}/{}  {}  {}",
            st.cyan_bold(verb),
            bar,
            pct,
            ui::fmt_bytes(done as usize),
            ui::fmt_bytes(tot as usize),
            st.magenta(&format!("{mb_s:.1} MB/s")),
            st.muted(label),
        );
    } else {
        let _ = write!(
            err,
            "\r\x1b[2K  {} {}  {}  {}",
            st.cyan_bold(verb),
            ui::fmt_bytes(done as usize),
            st.magenta(&format!("{mb_s:.1} MB/s")),
            st.muted(label),
        );
    }
    let _ = err.flush();
}

fn finish_transfer_progress(
    st: ui::Style,
    verb: &str,
    label: &str,
    done: u64,
    started: Instant,
) {
    let secs = started.elapsed().as_secs_f64().max(1e-3);
    let mb_s = (done as f64 / (1024.0 * 1024.0)) / secs;
    let mut err = io::stderr();
    if st.tty && !ui::is_dumb_term() {
        let _ = writeln!(
            err,
            "\r\x1b[2K  {} {}  {}  {}  {}",
            st.green_bold("✓"),
            st.cyan_bold(verb),
            st.white_bold(&ui::fmt_bytes(done as usize)),
            st.muted(&format!("({mb_s:.1} MB/s)")),
            st.muted(label),
        );
    } else {
        let _ = writeln!(err, "hf {verb}: {label} ({} bytes)", done);
    }
}

fn percent_encode_path_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn read_head_sample(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = vec![0u8; max_bytes];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(buf)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_CHUNK_BYTES];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("hashing {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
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

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_local_and_hf_model_specs() {
        assert_eq!(
            parse_model_spec("erfanzar/Qwen4-rax").unwrap(),
            ModelSpec::HuggingFace(HfRepoSpec {
                repo_id: "erfanzar/Qwen4-rax".into(),
                revision: None,
                subpath: None,
            })
        );
        assert_eq!(
            parse_model_spec("erfanzar/Qwen4-rax@v2:mxfp4/model.rax").unwrap(),
            ModelSpec::HuggingFace(HfRepoSpec {
                repo_id: "erfanzar/Qwen4-rax".into(),
                revision: Some("v2".into()),
                subpath: Some("mxfp4/model.rax".into()),
            })
        );
        assert_eq!(
            parse_model_spec("hf://org/my-model@main").unwrap(),
            ModelSpec::HuggingFace(HfRepoSpec {
                repo_id: "org/my-model".into(),
                revision: Some("main".into()),
                subpath: None,
            })
        );
        assert!(matches!(
            parse_model_spec("./local-model").unwrap(),
            ModelSpec::Local(_)
        ));
        assert!(matches!(
            parse_model_spec("model.rax").unwrap(),
            ModelSpec::Local(_)
        ));
        assert!(parse_hf_repo_spec("org/repo:../escape").is_err());
        assert!(parse_hf_repo_spec("not-a-repo").is_err());
    }

    #[test]
    fn base64_encodes_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }
}
