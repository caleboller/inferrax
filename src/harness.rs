//! Pluggable agent harness launcher & protocol adapter layer for `inferrax`.
//!
//! Follows the `ollama launch` integration model: each harness encapsulates how to wire an
//! external agent CLI (such as `xerxes`, `hermes`, `claude`, `codex`, or `opencode`) to a live
//! local `inferrax` server — writing or merging its native provider config, injecting its
//! expected environment variables, checking installation with actionable install hints, and
//! spawning the harness attached to the user's terminal while `inferrax` serves in the background.
//!
//! Adding a new harness requires only implementing [`Harness`] in one struct and registering it
//! in [`HarnessRegistry`].

use serde_json::{Map, Value, json};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicI32, AtomicU64, Ordering},
};

static ACTIVE_CHILD_PID: AtomicI32 = AtomicI32::new(0);
static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Forward a POSIX signal (such as `SIGTERM`) to the currently running launcher child process.
/// Async-signal-safe (only performs an atomic load and `kill(2)`).
pub fn forward_signal_to_active_child(sig: i32) {
    #[cfg(unix)]
    {
        let pid = ACTIVE_CHILD_PID.load(Ordering::Relaxed);
        if pid > 0 {
            // SAFETY: `kill(2)` is async-signal-safe per POSIX.
            unsafe {
                let _ = kill(pid, sig);
            }
        }
    }
    #[cfg(not(unix))]
    let _ = sig;
}

/// Wire protocol family used by an agent harness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarnessApi {
    /// OpenAI-compatible (`/v1/chat/completions`, `/v1/models`).
    OpenAi,
    /// Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`).
    Anthropic,
}

impl HarnessApi {
    pub const fn name(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
        }
    }
}

/// Wire protocol of an incoming inference request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarnessProtocol {
    OpenAiChat,
    OpenAiCompletions,
    AnthropicMessages,
}

/// Normalized tool call passed between the core server and active [`Harness`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Normalized chat message passed to [`Harness::prepare_messages`] prior to prompt templating.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessMessage {
    pub role: String,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<HarnessToolCall>,
}

/// Collected assistant output passed to [`Harness::postprocess_output`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HarnessOutput {
    pub thinking: String,
    pub text: String,
    pub tool_calls: Vec<HarnessToolCall>,
}

/// Live server metadata exposed to harness HTTP introspection routes.
#[derive(Clone, Debug)]
pub struct HarnessServerMeta {
    pub model_name: String,
    pub template: String,
    pub default_thinking: String,
    pub max_model_len: usize,
    pub concurrency: usize,
    pub vision: bool,
    pub harness_name: String,
}

/// JSON HTTP response returned by a custom harness route.
#[derive(Clone, Debug)]
pub struct HarnessHttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub body: Value,
}

/// Runtime parameters passed to a launcher [`Harness`] once the local `inferrax` server is bound.
#[derive(Clone, Debug)]
pub struct HarnessLaunchContext {
    /// Bound `host:port` (e.g. `127.0.0.1:8080`).
    pub addr: String,
    /// Advertised model ID served by `inferrax`.
    pub model_name: String,
    /// Active context window length (`max_model_len`).
    pub max_model_len: usize,
    /// Default reasoning effort configured on the server (`off`, `low`, `medium`, `high`, `xhigh`).
    pub default_thinking: String,
    /// Whether the loaded model supports image inputs.
    pub supports_vision: bool,
    /// Whether the loaded model supports multi-level reasoning.
    pub supports_thinking: bool,
    /// Extra CLI arguments passed after `--` to forward verbatim to the harness binary.
    pub passthrough_args: Vec<String>,
    /// Optional home/config directory override (used in tests or sandboxed launches).
    pub config_home_override: Option<PathBuf>,
    /// Optional binary executable override (used in tests or custom installations).
    pub binary_override: Option<PathBuf>,
}

impl HarnessLaunchContext {
    /// Connectable client address (maps wildcard bind hosts like `0.0.0.0` / `[::]` to loopback).
    pub fn client_addr(&self) -> String {
        if let Some(port) = self.addr.strip_prefix("0.0.0.0:") {
            format!("127.0.0.1:{port}")
        } else if let Some(port) = self.addr.strip_prefix("[::]:") {
            format!("[::1]:{port}")
        } else {
            self.addr.clone()
        }
    }

    /// Base URL without `/v1` suffix (used by Anthropic clients such as Claude Code).
    pub fn base_url_root(&self) -> String {
        format!("http://{}", self.client_addr())
    }

    /// OpenAI-compatible base URL including `/v1`.
    pub fn base_url_v1(&self) -> String {
        format!("http://{}/v1", self.client_addr())
    }
}

/// Concrete configuration and process spawn specification produced by a launcher [`Harness`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessLaunchPlan {
    /// Executable name or resolved path (e.g. `xerxes`, `hermes`, `claude`, `codex`, `opencode`).
    pub program: String,
    /// Arguments passed to `program`.
    pub args: Vec<String>,
    /// Environment variables injected into the child process.
    pub env_set: Vec<(String, String)>,
    /// Environment variables explicitly removed from the child process (e.g. conflicting cloud keys).
    pub env_remove: Vec<String>,
    /// Path to any harness config file created or updated by [`Harness::configure`].
    pub config_path: Option<PathBuf>,
    /// Human-readable install command printed if `program` is not installed.
    pub install_hint: Option<String>,
}

/// Pluggable serving & agent-launcher harness trait.
///
/// Harnesses fall into two categories:
/// - **Server-only harnesses** (`is_launcher() == false`, e.g. `openai`, `chat`): keep the
///   `inferrax` HTTP server & live Cyberpunk HUD running in the foreground.
/// - **Agent CLI launcher harnesses** (`is_launcher() == true`, e.g. `xerxes`, `hermes`, `claude`,
///   `codex`, `opencode`): configure the external agent CLI to talk to the local `inferrax` server,
///   run `inferrax` in the background, spawn the agent CLI attached to the terminal, and tear down
///   `inferrax` cleanly when the agent exits (matching the `ollama launch` workflow).
pub trait Harness: Send + Sync {
    /// Canonical harness name (e.g. `"openai"`, `"xerxes"`, `"hermes"`, `"claude"`, `"codex"`, `"opencode"`).
    fn name(&self) -> &'static str;

    /// Accepted CLI aliases (matched case-insensitively).
    fn aliases(&self) -> &'static [&'static str] {
        &[]
    }

    /// Short description displayed in CLI help and `/v1/harness`.
    fn description(&self) -> &'static str;

    /// Primary wire API used by this harness (`OpenAi` or `Anthropic`).
    fn api(&self) -> HarnessApi {
        HarnessApi::OpenAi
    }

    /// Default reasoning effort when the user does not specify `--thinking` / `--effort`.
    fn default_thinking(&self) -> &'static str {
        "high"
    }

    /// Whether this harness configures and spawns an external agent CLI process.
    fn is_launcher(&self) -> bool {
        false
    }

    /// External executable name when `is_launcher()` is `true`.
    fn binary_name(&self) -> Option<&'static str> {
        None
    }

    /// Actionable install command displayed when `binary_name()` is not found on `$PATH`.
    fn install_hint(&self) -> Option<&'static str> {
        None
    }

    /// Recommended minimum context window for agentic tool-heavy workflows (advisory warning only).
    fn min_recommended_context(&self) -> usize {
        0
    }

    /// Whether OpenAI SSE streams should emit a final usage chunk even when the client omits
    /// `stream_options.include_usage`.
    fn always_include_stream_usage(&self) -> bool {
        self.is_launcher() && self.api() == HarnessApi::OpenAi
    }

    /// Persist or merge the harness's native configuration file to point at the running `inferrax`
    /// server. Returns the written config file path if one was modified.
    fn configure(&self, _ctx: &HarnessLaunchContext) -> Result<Option<PathBuf>, String> {
        Ok(None)
    }

    /// Build the exact command, arguments, and environment variables used to spawn this harness.
    fn build_launch_plan(&self, ctx: &HarnessLaunchContext) -> Result<HarnessLaunchPlan, String> {
        let program = self
            .binary_name()
            .ok_or_else(|| format!("harness '{}' is a server-only mode and cannot be launched", self.name()))?;
        Ok(HarnessLaunchPlan {
            program: program.to_owned(),
            args: ctx.passthrough_args.clone(),
            env_set: Vec::new(),
            env_remove: Vec::new(),
            config_path: None,
            install_hint: self.install_hint().map(ToOwned::to_owned),
        })
    }

    /// Structured capability descriptor exposed on `/v1/harness`, `/health`, and `/v1/models`.
    fn capabilities(&self) -> Value {
        json!({
            "api": self.api().name(),
            "launcher": self.is_launcher(),
            "binary": self.binary_name(),
            "openai_chat": true,
            "anthropic_messages": true,
            "tool_calling": true,
            "reasoning_effort": true,
            "stream_usage_default": self.always_include_stream_usage(),
            "min_recommended_context": self.min_recommended_context(),
        })
    }

    /// Optional hook to normalize incoming chat messages before prompt templating.
    fn prepare_messages(&self, _messages: &mut [HarnessMessage], _protocol: HarnessProtocol) {}

    /// Optional hook to normalize a parsed tool call before sending over JSON/SSE.
    fn normalize_tool_call(&self, call: &mut HarnessToolCall, call_seq: usize) {
        if self.is_launcher() {
            normalize_tool_call_basic(call, call_seq, self.name());
        }
    }

    /// Optional hook to post-process non-streaming assistant output.
    fn postprocess_output(&self, output: &mut HarnessOutput, next_call_seq: &mut usize) {
        for tc in &mut output.tool_calls {
            *next_call_seq += 1;
            self.normalize_tool_call(tc, *next_call_seq);
        }
    }

    /// Optional hook to adjust an outgoing OpenAI SSE JSON chunk.
    fn format_openai_sse_chunk(&self, _chunk: &mut Value) {}

    /// Decorate `/v1/models` model card entries with harness metadata.
    fn decorate_model_card(&self, card: &mut Value) {
        if let Some(obj) = card.as_object_mut() {
            obj.insert("harness".into(), json!(self.name()));
            obj.insert("harness_capabilities".into(), self.capabilities());
        }
    }

    /// Decorate `/health` response payload with active harness metadata.
    fn decorate_health(&self, health: &mut Value) {
        if let Some(obj) = health.as_object_mut() {
            obj.insert("harness".into(), json!(self.name()));
            obj.insert("harness_capabilities".into(), self.capabilities());
        }
    }

    /// Handle harness-owned HTTP routes. By default serves `GET /v1/harness`.
    fn handle_route(
        &self,
        method: &str,
        path: &str,
        _body: &[u8],
        meta: &HarnessServerMeta,
    ) -> Option<HarnessHttpResponse> {
        if method == "GET" && matches!(path, "/v1/harness" | "/harness") {
            return Some(HarnessHttpResponse {
                status: 200,
                reason: "OK",
                body: json!({
                    "harness": self.name(),
                    "description": self.description(),
                    "api": self.api().name(),
                    "launcher": self.is_launcher(),
                    "binary": self.binary_name(),
                    "model": meta.model_name,
                    "template": meta.template,
                    "default_thinking": meta.default_thinking,
                    "max_model_len": meta.max_model_len,
                    "concurrency": meta.concurrency,
                    "vision": meta.vision,
                    "capabilities": self.capabilities(),
                }),
            });
        }
        None
    }

    /// One-line client connection command displayed in `--config-only` / server cards.
    fn connection_hint(&self, _addr: &str, _model_name: &str) -> Option<String> {
        None
    }
}

// ============================================================================
// Server-Only Harnesses: OpenAiHarness, ChatHarness
// ============================================================================

/// Standard OpenAI + Anthropic compatible server mode (default; does not spawn a child CLI).
#[derive(Clone, Debug, Default)]
pub struct OpenAiHarness;

impl Harness for OpenAiHarness {
    fn name(&self) -> &'static str {
        "openai"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["default", "standard", "none"]
    }

    fn description(&self) -> &'static str {
        "Standard OpenAI + Anthropic HTTP/SSE server mode (no external launcher)"
    }
}

/// Conversational chat server mode with clean text output.
#[derive(Clone, Debug, Default)]
pub struct ChatHarness;

impl Harness for ChatHarness {
    fn name(&self) -> &'static str {
        "chat"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["interactive"]
    }

    fn description(&self) -> &'static str {
        "Conversational chat server mode"
    }

    fn postprocess_output(&self, output: &mut HarnessOutput, next_call_seq: &mut usize) {
        if !output.thinking.is_empty() && output.text.starts_with("\n\n") {
            output.text = output.text.trim_start_matches('\n').to_owned();
        }
        for tc in &mut output.tool_calls {
            *next_call_seq += 1;
            self.normalize_tool_call(tc, *next_call_seq);
        }
    }
}

// ============================================================================
// Agent CLI Launcher Harnesses (Ollama `launch` Pattern)
// ============================================================================

/// Launcher harness for **Xerxes** (`xerxes`).
///
/// Configures the native `$XERXES_HOME/profiles.json` store (default `~/.xerxes/profiles.json`)
/// by upserting an `"inferrax"` local custom OpenAI-compatible profile with exact `context_limit`,
/// reasoning efforts, and vision capability while preserving all existing user profiles, sets
/// `XERXES_MODEL` / `XERXES_BASE_URL` / `XERXES_API_KEY`, and spawns `xerxes`.
#[derive(Clone, Debug, Default)]
pub struct XerxesHarness;

impl XerxesHarness {
    pub fn profiles_path(ctx: &HarnessLaunchContext) -> PathBuf {
        if let Some(root) = &ctx.config_home_override {
            return root.join("profiles.json");
        }
        if let Ok(xh) = env::var("XERXES_HOME") {
            let t = xh.trim();
            if !t.is_empty() {
                return expand_tilde_path(t).join("profiles.json");
            }
        }
        user_home_dir().join(".xerxes").join("profiles.json")
    }
}

impl Harness for XerxesHarness {
    fn name(&self) -> &'static str {
        "xerxes"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["xerxes-agents"]
    }

    fn description(&self) -> &'static str {
        "Configure ~/.xerxes/profiles.json and launch Xerxes coding agent against inferrax"
    }

    fn is_launcher(&self) -> bool {
        true
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("xerxes")
    }

    fn install_hint(&self) -> Option<&'static str> {
        Some("bun add --global @xsimurgh/xerxes-agents  (or: curl -fsSL https://raw.githubusercontent.com/erfanzar/Xerxes-Agents/main/scripts/install.sh | sh)")
    }

    fn min_recommended_context(&self) -> usize {
        32_768
    }

    fn prepare_messages(&self, messages: &mut [HarnessMessage], _protocol: HarnessProtocol) {
        // Keep prefix cache hits clean when a client replays empty/whitespace reasoning fields.
        for msg in messages {
            if msg.role == "assistant" && msg.reasoning.trim().is_empty() {
                msg.reasoning.clear();
            }
        }
    }

    fn configure(&self, ctx: &HarnessLaunchContext) -> Result<Option<PathBuf>, String> {
        let path = Self::profiles_path(ctx);
        let mut doc: Value = if path.is_file() {
            let raw = fs::read_to_string(&path)
                .map_err(|e| format!("reading existing {}: {e}", path.display()))?;
            if raw.trim().is_empty() {
                json!({"active": null, "profiles": {}})
            } else {
                let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
                    format!(
                        "refusing to overwrite invalid JSON in {}: {e} (fix or back up the file first)",
                        path.display()
                    )
                })?;
                if !parsed.is_object() {
                    return Err(format!(
                        "refusing to overwrite {}: expected top-level JSON object",
                        path.display()
                    ));
                }
                parsed
            }
        } else {
            json!({"active": null, "profiles": {}})
        };

        let obj = doc.as_object_mut().ok_or("invalid Xerxes profiles.json")?;
        if !obj.get("profiles").is_some_and(Value::is_object) {
            obj.insert("profiles".into(), Value::Object(Map::new()));
        }

        let mut model_cap = Map::new();
        model_cap.insert("context_limit".into(), json!(ctx.max_model_len));
        model_cap.insert("image_input".into(), json!(ctx.supports_vision));
        if ctx.supports_thinking {
            model_cap.insert(
                "reasoning".into(),
                json!({
                    "supported": true,
                    "can_disable": true,
                    "efforts": ["off", "low", "medium", "high", "xhigh"],
                    "default_effort": ctx.default_thinking,
                }),
            );
        }

        let mut model_caps = Map::new();
        model_caps.insert(ctx.model_name.clone(), Value::Object(model_cap));

        let mut model_overrides = Map::new();
        model_overrides.insert(
            ctx.model_name.clone(),
            json!({ "context_limit": ctx.max_model_len }),
        );

        let mut sampling = Map::new();
        if ctx.supports_thinking && ctx.default_thinking != "off" {
            sampling.insert("reasoning_effort".into(), json!(ctx.default_thinking));
        }

        let profile = json!({
            "name": "inferrax",
            "provider": "custom",
            "base_url": ctx.base_url_v1(),
            "api_key": "inferrax",
            "model": ctx.model_name,
            "data_trust": "local",
            "model_capabilities": Value::Object(model_caps),
            "model_overrides": Value::Object(model_overrides),
            "sampling": Value::Object(sampling),
        });

        obj.get_mut("profiles")
            .and_then(Value::as_object_mut)
            .unwrap()
            .insert("inferrax".into(), profile);
        obj.insert("active".into(), json!("inferrax"));

        let serialized = format!(
            "{}\n",
            serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("serializing {}: {e}", path.display()))?
        );
        atomic_write_private(&path, serialized.as_bytes())?;
        Ok(Some(path))
    }

    fn build_launch_plan(&self, ctx: &HarnessLaunchContext) -> Result<HarnessLaunchPlan, String> {
        let base_v1 = ctx.base_url_v1();
        let mut env_set = vec![
            ("XERXES_MODEL".into(), ctx.model_name.clone()),
            ("XERXES_BASE_URL".into(), base_v1.clone()),
            ("XERXES_API_KEY".into(), "inferrax".into()),
            ("OPENAI_BASE_URL".into(), base_v1),
            ("OPENAI_API_KEY".into(), "inferrax".into()),
        ];
        if let Some(root) = &ctx.config_home_override {
            env_set.push(("XERXES_HOME".into(), root.display().to_string()));
        }
        Ok(HarnessLaunchPlan {
            program: "xerxes".into(),
            args: ctx.passthrough_args.clone(),
            env_set,
            env_remove: Vec::new(),
            config_path: Some(Self::profiles_path(ctx)),
            install_hint: self.install_hint().map(ToOwned::to_owned),
        })
    }

    fn connection_hint(&self, addr: &str, model_name: &str) -> Option<String> {
        Some(format!(
            "XERXES_BASE_URL=http://{addr}/v1 XERXES_MODEL={model_name} XERXES_API_KEY=inferrax xerxes"
        ))
    }
}

/// Launcher harness for **Hermes Agent** (`hermes`, matching `ollama launch hermes`).
///
/// Updates `$HERMES_HOME/config.yaml` (default `~/.hermes/config.yaml`) `model:` section to point
/// at `inferrax`'s OpenAI-compatible `/v1` endpoint with the exact loaded `context_length`, sets
/// `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `HERMES_API_TIMEOUT`, and spawns `hermes`.
#[derive(Clone, Debug, Default)]
pub struct HermesHarness;

impl HermesHarness {
    pub fn config_path(ctx: &HarnessLaunchContext) -> PathBuf {
        if let Some(root) = &ctx.config_home_override {
            return root.join("config.yaml");
        }
        if let Ok(hh) = env::var("HERMES_HOME") {
            let t = hh.trim();
            if !t.is_empty() {
                return expand_tilde_path(t).join("config.yaml");
            }
        }
        user_home_dir().join(".hermes").join("config.yaml")
    }
}

impl Harness for HermesHarness {
    fn name(&self) -> &'static str {
        "hermes"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["hermes-agent"]
    }

    fn description(&self) -> &'static str {
        "Configure ~/.hermes/config.yaml and launch Hermes Agent against inferrax"
    }

    fn is_launcher(&self) -> bool {
        true
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("hermes")
    }

    fn install_hint(&self) -> Option<&'static str> {
        Some("curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash")
    }

    fn min_recommended_context(&self) -> usize {
        32_768
    }

    fn configure(&self, ctx: &HarnessLaunchContext) -> Result<Option<PathBuf>, String> {
        let path = Self::config_path(ctx);
        let existing = if path.is_file() {
            fs::read_to_string(&path)
                .map_err(|e| format!("reading existing {}: {e}", path.display()))?
        } else {
            String::new()
        };
        let model_block = format!(
            "model:\n  default: {}\n  provider: \"custom\"\n  base_url: {}\n  context_length: {}\n",
            yaml_quote(&ctx.model_name),
            yaml_quote(&ctx.base_url_v1()),
            ctx.max_model_len
        );
        let merged = upsert_yaml_top_section(&existing, "model", &model_block);
        atomic_write_private(&path, merged.as_bytes())?;
        Ok(Some(path))
    }

    fn build_launch_plan(&self, ctx: &HarnessLaunchContext) -> Result<HarnessLaunchPlan, String> {
        let mut env_set = vec![
            ("OPENAI_BASE_URL".into(), ctx.base_url_v1()),
            ("OPENAI_API_KEY".into(), "inferrax".into()),
            ("HERMES_API_TIMEOUT".into(), "1800".into()),
        ];
        if let Some(root) = &ctx.config_home_override {
            env_set.push(("HERMES_HOME".into(), root.display().to_string()));
        }
        Ok(HarnessLaunchPlan {
            program: "hermes".into(),
            args: ctx.passthrough_args.clone(),
            env_set,
            env_remove: Vec::new(),
            config_path: Some(Self::config_path(ctx)),
            install_hint: self.install_hint().map(ToOwned::to_owned),
        })
    }

    fn connection_hint(&self, addr: &str, _model_name: &str) -> Option<String> {
        Some(format!(
            "OPENAI_BASE_URL=http://{addr}/v1 OPENAI_API_KEY=inferrax HERMES_API_TIMEOUT=1800 hermes"
        ))
    }
}

/// Launcher harness for **Claude Code** (`claude`, matching `ollama launch claude`).
///
/// Routes Claude Code to `inferrax`'s native Anthropic Messages endpoint (`http://<addr>`) via
/// `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN`, clears `ANTHROPIC_API_KEY` so cloud keys do
/// not conflict, and spawns `claude --model <model>`.
#[derive(Clone, Debug, Default)]
pub struct ClaudeHarness;

impl Harness for ClaudeHarness {
    fn name(&self) -> &'static str {
        "claude"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["claude-code", "claudecode"]
    }

    fn description(&self) -> &'static str {
        "Launch Claude Code pointed at inferrax's Anthropic Messages API"
    }

    fn api(&self) -> HarnessApi {
        HarnessApi::Anthropic
    }

    fn is_launcher(&self) -> bool {
        true
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("claude")
    }

    fn install_hint(&self) -> Option<&'static str> {
        Some("curl -fsSL https://claude.ai/install.sh | bash  (or: npm install -g @anthropic-ai/claude-code)")
    }

    fn min_recommended_context(&self) -> usize {
        32_768
    }

    fn build_launch_plan(&self, ctx: &HarnessLaunchContext) -> Result<HarnessLaunchPlan, String> {
        let mut args = vec!["--model".into(), ctx.model_name.clone()];
        args.extend(ctx.passthrough_args.iter().cloned());
        Ok(HarnessLaunchPlan {
            program: "claude".into(),
            args,
            env_set: vec![
                ("ANTHROPIC_BASE_URL".into(), ctx.base_url_root()),
                ("ANTHROPIC_AUTH_TOKEN".into(), "inferrax".into()),
                ("ANTHROPIC_API_KEY".into(), String::new()),
                ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".into(), "1".into()),
                ("ANTHROPIC_DEFAULT_HAIKU_MODEL".into(), ctx.model_name.clone()),
                ("ANTHROPIC_DEFAULT_SONNET_MODEL".into(), ctx.model_name.clone()),
                ("ANTHROPIC_DEFAULT_OPUS_MODEL".into(), ctx.model_name.clone()),
            ],
            env_remove: vec![
                "CLAUDE_CODE_USE_BEDROCK".into(),
                "CLAUDE_CODE_USE_VERTEX".into(),
            ],
            config_path: None,
            install_hint: self.install_hint().map(ToOwned::to_owned),
        })
    }

    fn connection_hint(&self, addr: &str, model_name: &str) -> Option<String> {
        Some(format!(
            "ANTHROPIC_BASE_URL=http://{addr} ANTHROPIC_AUTH_TOKEN=inferrax ANTHROPIC_API_KEY=\"\" claude --model {model_name}"
        ))
    }
}

/// Launcher harness for **Codex CLI** (`codex`, matching `ollama launch codex`).
///
/// Injects an inline `inferrax` OpenAI Responses API provider via `-c` overrides
/// without mutating `~/.codex/config.toml` and spawns `codex`.
#[derive(Clone, Debug, Default)]
pub struct CodexHarness;

impl Harness for CodexHarness {
    fn name(&self) -> &'static str {
        "codex"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["codex-cli"]
    }

    fn description(&self) -> &'static str {
        "Launch OpenAI Codex CLI wired to inferrax's local /v1/responses endpoint"
    }

    fn is_launcher(&self) -> bool {
        true
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("codex")
    }

    fn install_hint(&self) -> Option<&'static str> {
        Some("npm install -g @openai/codex")
    }

    fn min_recommended_context(&self) -> usize {
        32_768
    }

    fn build_launch_plan(&self, ctx: &HarnessLaunchContext) -> Result<HarnessLaunchPlan, String> {
        let base_v1 = ctx.base_url_v1();
        let mut args = vec![
            "-c".into(),
            "model_provider=\"inferrax\"".into(),
            "-c".into(),
            "model_providers.inferrax.name=\"inferrax\"".into(),
            "-c".into(),
            format!("model_providers.inferrax.base_url=\"{base_v1}\""),
            "-c".into(),
            "model_providers.inferrax.env_key=\"OPENAI_API_KEY\"".into(),
            "-c".into(),
            "model_providers.inferrax.wire_api=\"responses\"".into(),
            "-m".into(),
            ctx.model_name.clone(),
        ];
        args.extend(ctx.passthrough_args.iter().cloned());
        Ok(HarnessLaunchPlan {
            program: "codex".into(),
            args,
            env_set: vec![
                ("OPENAI_BASE_URL".into(), base_v1),
                ("OPENAI_API_KEY".into(), "inferrax".into()),
            ],
            env_remove: Vec::new(),
            config_path: None,
            install_hint: self.install_hint().map(ToOwned::to_owned),
        })
    }

    fn connection_hint(&self, addr: &str, model_name: &str) -> Option<String> {
        Some(format!(
            "OPENAI_BASE_URL=http://{addr}/v1 OPENAI_API_KEY=inferrax codex -c 'model_provider=\"inferrax\"' -c 'model_providers.inferrax.name=\"inferrax\"' -c 'model_providers.inferrax.base_url=\"http://{addr}/v1\"' -c 'model_providers.inferrax.env_key=\"OPENAI_API_KEY\"' -c 'model_providers.inferrax.wire_api=\"responses\"' -m {model_name}"
        ))
    }
}

/// Launcher harness for **OpenCode** (`opencode`, matching `ollama launch opencode`).
///
/// Merges an `"inferrax"` `@ai-sdk/openai-compatible` provider entry into
/// `$XDG_CONFIG_HOME/opencode/opencode.json` (or existing `opencode.jsonc`, default
/// `~/.config/opencode/opencode.json`) with the exact model context limit and spawns `opencode`.
#[derive(Clone, Debug, Default)]
pub struct OpenCodeHarness;

impl OpenCodeHarness {
    pub fn config_path(ctx: &HarnessLaunchContext) -> PathBuf {
        let dir = if let Some(root) = &ctx.config_home_override {
            root.clone()
        } else if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
            let t = xdg.trim();
            if !t.is_empty() {
                expand_tilde_path(t).join("opencode")
            } else {
                user_home_dir().join(".config").join("opencode")
            }
        } else {
            user_home_dir().join(".config").join("opencode")
        };
        let json_path = dir.join("opencode.json");
        let jsonc_path = dir.join("opencode.jsonc");
        if !json_path.is_file() && jsonc_path.is_file() {
            jsonc_path
        } else {
            json_path
        }
    }
}

impl Harness for OpenCodeHarness {
    fn name(&self) -> &'static str {
        "opencode"
    }

    fn description(&self) -> &'static str {
        "Configure opencode.json and launch OpenCode against inferrax"
    }

    fn is_launcher(&self) -> bool {
        true
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("opencode")
    }

    fn install_hint(&self) -> Option<&'static str> {
        Some("curl -fsSL https://opencode.ai/install | bash")
    }

    fn min_recommended_context(&self) -> usize {
        32_768
    }

    fn configure(&self, ctx: &HarnessLaunchContext) -> Result<Option<PathBuf>, String> {
        let path = Self::config_path(ctx);
        let mut doc: Value = if path.is_file() {
            let raw = fs::read_to_string(&path)
                .map_err(|e| format!("reading existing {}: {e}", path.display()))?;
            let stripped = strip_jsonc(&raw);
            if stripped.trim().is_empty() {
                json!({})
            } else {
                let parsed: Value = serde_json::from_str(&stripped).map_err(|e| {
                    format!(
                        "refusing to overwrite invalid JSON/JSONC in {}: {e} (fix or back up the file first)",
                        path.display()
                    )
                })?;
                if !parsed.is_object() {
                    return Err(format!(
                        "refusing to overwrite {}: expected top-level JSON object",
                        path.display()
                    ));
                }
                parsed
            }
        } else {
            json!({})
        };

        let obj = doc.as_object_mut().ok_or("invalid opencode.json")?;
        obj.entry("$schema".to_owned())
            .or_insert_with(|| json!("https://opencode.ai/config.json"));
        obj.insert("model".into(), json!(format!("inferrax/{}", ctx.model_name)));
        if !obj.get("provider").is_some_and(Value::is_object) {
            obj.insert("provider".into(), Value::Object(Map::new()));
        }

        let mut models = Map::new();
        models.insert(
            ctx.model_name.clone(),
            json!({
                "name": ctx.model_name,
                "limit": {
                    "context": ctx.max_model_len,
                    "output": 16384.min(ctx.max_model_len),
                }
            }),
        );
        obj.get_mut("provider")
            .and_then(Value::as_object_mut)
            .unwrap()
            .insert(
                "inferrax".into(),
                json!({
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "inferrax",
                    "options": {
                        "baseURL": ctx.base_url_v1(),
                        "apiKey": "inferrax",
                    },
                    "models": Value::Object(models),
                }),
            );

        let serialized = format!(
            "{}\n",
            serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("serializing {}: {e}", path.display()))?
        );
        atomic_write_private(&path, serialized.as_bytes())?;
        Ok(Some(path))
    }

    fn build_launch_plan(&self, ctx: &HarnessLaunchContext) -> Result<HarnessLaunchPlan, String> {
        let cfg_path = Self::config_path(ctx);
        let mut env_set = Vec::new();
        if ctx.config_home_override.is_some() {
            env_set.push(("OPENCODE_CONFIG".into(), cfg_path.display().to_string()));
        }
        Ok(HarnessLaunchPlan {
            program: "opencode".into(),
            args: ctx.passthrough_args.clone(),
            env_set,
            env_remove: Vec::new(),
            config_path: Some(cfg_path),
            install_hint: self.install_hint().map(ToOwned::to_owned),
        })
    }

    fn connection_hint(&self, addr: &str, model_name: &str) -> Option<String> {
        Some(format!(
            "opencode (configured provider 'inferrax' → http://{addr}/v1, model inferrax/{model_name})"
        ))
    }
}

// ============================================================================
// Pluggable Registry & Process Spawner
// ============================================================================

/// Registry of available [`Harness`] implementations.
pub struct HarnessRegistry {
    harnesses: Vec<Arc<dyn Harness>>,
}

impl Default for HarnessRegistry {
    fn default() -> Self {
        let mut reg = Self {
            harnesses: Vec::new(),
        };
        reg.register(Arc::new(OpenAiHarness));
        reg.register(Arc::new(ChatHarness));
        reg.register(Arc::new(XerxesHarness));
        reg.register(Arc::new(HermesHarness));
        reg.register(Arc::new(ClaudeHarness));
        reg.register(Arc::new(CodexHarness));
        reg.register(Arc::new(OpenCodeHarness));
        reg
    }
}

impl HarnessRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a custom [`Harness`] (replaces any existing harness with the same canonical name).
    pub fn register(&mut self, harness: Arc<dyn Harness>) {
        self.harnesses.retain(|h| h.name() != harness.name());
        self.harnesses.push(harness);
    }

    /// Look up a harness by canonical name or alias (case-insensitive).
    pub fn get(&self, name: &str) -> Result<Arc<dyn Harness>, String> {
        let needle = name.trim().to_ascii_lowercase();
        for h in &self.harnesses {
            if h.name().eq_ignore_ascii_case(&needle)
                || h.aliases().iter().any(|a| a.eq_ignore_ascii_case(&needle))
            {
                return Ok(Arc::clone(h));
            }
        }
        let known: Vec<&str> = self.harnesses.iter().map(|h| h.name()).collect();
        Err(format!(
            "unknown --harness '{name}' (available: {})",
            known.join(", ")
        ))
    }

    /// List canonical names and descriptions of all registered harnesses.
    pub fn list(&self) -> Vec<(&'static str, &'static str)> {
        self.harnesses
            .iter()
            .map(|h| (h.name(), h.description()))
            .collect()
    }
}

/// Resolve a built-in harness by name or alias.
pub fn resolve_harness(name: &str) -> Result<Arc<dyn Harness>, String> {
    HarnessRegistry::default().get(name)
}

/// Canonical names of built-in harnesses.
pub fn available_harnesses() -> Vec<&'static str> {
    HarnessRegistry::default()
        .list()
        .into_iter()
        .map(|(n, _)| n)
        .collect()
}

/// Locate an executable in `$PATH` and standard user CLI bin directories.
pub fn resolve_executable(program: &str) -> Option<PathBuf> {
    let p = Path::new(program);
    if p.components().count() > 1 {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    let mut dirs: Vec<PathBuf> = env::var_os("PATH")
        .map(|v| env::split_paths(&v).collect())
        .unwrap_or_default();
    let home = user_home_dir();
    for extra in [
        home.join(".local").join("bin"),
        home.join(".opencode").join("bin"),
        home.join(".bun").join("bin"),
        home.join(".cargo").join("bin"),
        home.join(".npm-global").join("bin"),
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ] {
        if !dirs.contains(&extra) {
            dirs.push(extra);
        }
    }
    for dir in dirs {
        let candidate = dir.join(program);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Pre-flight check resolving a launcher harness's executable before downloading weights or
/// writing any configuration files.
pub fn preflight_executable(
    harness: &dyn Harness,
    binary_override: Option<&Path>,
) -> Result<PathBuf, String> {
    let program = harness
        .binary_name()
        .ok_or_else(|| format!("harness '{}' is a server-only mode and cannot be launched", harness.name()))?;
    if let Some(override_bin) = binary_override {
        if is_executable_file(override_bin) {
            return Ok(override_bin.to_path_buf());
        }
        return Err(format!(
            "harness executable override is not executable: {}",
            override_bin.display()
        ));
    }
    if let Ok(env_bin) = env::var("INFERRAX_HARNESS_BIN") {
        let trimmed = env_bin.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if is_executable_file(&p) {
                return Ok(p);
            }
            return Err(format!(
                "INFERRAX_HARNESS_BIN is not executable: {}",
                p.display()
            ));
        }
    }
    match resolve_executable(program) {
        Some(bin) => Ok(bin),
        None => {
            let install = harness
                .install_hint()
                .map(|h| format!("\n  Install with: {h}"))
                .unwrap_or_default();
            Err(format!(
                "harness '{}' executable '{program}' not found in PATH.{install}\n  \
                 (Or re-run with --config-only / --no-launch to serve without spawning it.)",
                harness.name(),
            ))
        }
    }
}

/// Configure and spawn a launcher [`Harness`] attached to the caller's terminal (`stdin`/`stdout`/`stderr`).
pub fn spawn_harness(
    harness: &dyn Harness,
    ctx: &HarnessLaunchContext,
) -> Result<(HarnessLaunchPlan, ExitStatus), String> {
    // Verify the binary exists BEFORE mutating any user config files.
    let resolved_bin = preflight_executable(harness, ctx.binary_override.as_deref())?;
    let written_cfg = harness.configure(ctx)?;
    let mut plan = harness.build_launch_plan(ctx)?;
    if written_cfg.is_some() {
        plan.config_path = written_cfg;
    }

    let mut cmd = Command::new(&resolved_bin);
    cmd.args(&plan.args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    for key in &plan.env_remove {
        cmd.env_remove(key);
    }
    for (k, v) in &plan.env_set {
        cmd.env(k, v);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch {}: {e}", resolved_bin.display()))?;
    ACTIVE_CHILD_PID.store(child.id() as i32, Ordering::SeqCst);
    let wait_res = child.wait();
    ACTIVE_CHILD_PID.store(0, Ordering::SeqCst);
    let status = wait_res
        .map_err(|e| format!("waiting for {}: {e}", resolved_bin.display()))?;
    Ok((plan, status))
}

// ============================================================================
// Helpers (Safe Atomic Writes, YAML Upsert, Minimal Tool-Arg Hygiene)
// ============================================================================

fn normalize_tool_call_basic(call: &mut HarnessToolCall, call_seq: usize, harness_name: &str) {
    call.name = call.name.trim().to_owned();
    if call.id.trim().is_empty() {
        call.id = format!("call_{harness_name}_{call_seq}");
    }
    let trimmed = call.arguments_json.trim();
    if trimmed.is_empty() {
        call.arguments_json = "{}".to_owned();
    } else if serde_json::from_str::<Value>(trimmed).is_err() {
        let repaired = escape_control_chars_in_json_strings(trimmed);
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&repaired) {
            call.arguments_json = Value::Object(obj).to_string();
        }
    }
}

fn escape_control_chars_in_json_strings(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let mut in_str = false;
    let mut escaped = false;
    for ch in input.chars() {
        if in_str {
            if escaped {
                out.push(ch);
                escaped = false;
            } else if ch == '\\' {
                out.push(ch);
                escaped = true;
            } else if ch == '"' {
                out.push(ch);
                in_str = false;
            } else {
                match ch {
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
        } else {
            if ch == '"' {
                in_str = true;
            }
            out.push(ch);
        }
    }
    out
}

fn user_home_dir() -> PathBuf {
    env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn expand_tilde_path(raw: &str) -> PathBuf {
    if raw == "~" {
        return user_home_dir();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        return user_home_dir().join(rest);
    }
    PathBuf::from(raw)
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Strip `//` line comments, `/* ... */` block comments, and trailing commas from JSONC while
/// leaving string literals intact.
fn strip_jsonc(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut no_comments = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            let ch = input[i..].chars().next().unwrap();
            no_comments.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if b == b'"' {
            in_str = true;
            no_comments.push('"');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    no_comments.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        no_comments.push(ch);
        i += ch.len_utf8();
    }

    // Second pass: drop trailing commas immediately preceding `}` or `]`.
    let nb = no_comments.as_bytes();
    let mut out = String::with_capacity(no_comments.len());
    let mut j = 0usize;
    in_str = false;
    escaped = false;
    while j < nb.len() {
        let ch = no_comments[j..].chars().next().unwrap();
        if in_str {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            j += ch.len_utf8();
            continue;
        }
        if ch == '"' {
            in_str = true;
            out.push(ch);
            j += 1;
            continue;
        }
        if ch == ',' {
            let mut k = j + 1;
            while k < nb.len() && nb[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < nb.len() && matches!(nb[k], b'}' | b']') {
                j += 1;
                continue;
            }
        }
        out.push(ch);
        j += ch.len_utf8();
    }
    out
}

fn atomic_write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    // Follow existing symlinks so dotfile managers (Stow/Nix/chezmoi) aren't broken.
    let target = if fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
    {
        fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let created_parent = !parent.exists();
    fs::create_dir_all(parent).map_err(|e| format!("creating {}: {e}", parent.display()))?;
    #[cfg(unix)]
    if created_parent {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{}.{}.{seq}.tmp",
        target.file_name().and_then(|s| s.to_str()).unwrap_or("cfg"),
        std::process::id()
    );
    let tmp_path = parent.join(tmp_name);
    fs::write(&tmp_path, bytes).map_err(|e| format!("writing {}: {e}", tmp_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp_path, &target).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("renaming {}: {e}", target.display())
    })
}

fn yaml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || (c as u32) == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn is_matching_yaml_key<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = line
        .strip_prefix(key)
        .or_else(|| {
            line.strip_prefix('"')
                .and_then(|s| s.strip_prefix(key))
                .and_then(|s| s.strip_prefix('"'))
        })
        .or_else(|| {
            line.strip_prefix('\'')
                .and_then(|s| s.strip_prefix(key))
                .and_then(|s| s.strip_prefix('\''))
        })?;
    let after_colon = rest.strip_prefix(':')?;
    if after_colon.is_empty()
        || after_colon.starts_with(' ')
        || after_colon.starts_with('\t')
        || after_colon.starts_with('#')
    {
        Some(after_colon)
    } else {
        None
    }
}

fn yaml_flow_delta(s: &str) -> isize {
    let mut delta = 0isize;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in s.chars() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '#' => break,
            '"' => in_double = true,
            '\'' => in_single = true,
            '{' | '[' => delta += 1,
            '}' | ']' => delta -= 1,
            _ => {}
        }
    }
    delta
}

/// Replace an existing top-level YAML block (`<key>:` plus its children) or append it,
/// preserving unrelated sections, comments, and `...` document end markers.
pub fn upsert_yaml_top_section(existing: &str, key: &str, replacement: &str) -> String {
    let lines: Vec<&str> = existing.lines().collect();
    let mut out = String::with_capacity(existing.len() + replacement.len() + 16);
    let mut replaced = false;
    let mut skipping = false;
    let mut flow_depth: isize = 0;
    let mut pending_comments: Vec<&str> = Vec::new();

    for line in &lines {
        let trimmed = line.trim();
        let is_doc_marker = trimmed == "..." || trimmed == "---";
        let is_col0 = !line.starts_with(' ') && !line.starts_with('\t');
        let is_col0_seq_item = is_col0 && (trimmed == "-" || trimmed.starts_with("- "));
        let is_top_level =
            is_col0 && !trimmed.is_empty() && !trimmed.starts_with('#') && !is_col0_seq_item;

        if skipping {
            if flow_depth > 0 {
                flow_depth = (flow_depth + yaml_flow_delta(line)).max(0);
                continue;
            }
            if trimmed.is_empty() || trimmed.starts_with('#') {
                pending_comments.push(line);
                continue;
            }
            if is_top_level || is_doc_marker {
                skipping = false;
                for c in pending_comments.drain(..) {
                    out.push_str(c);
                    out.push('\n');
                }
            } else {
                // Indented child or column-0 sequence item belonging to the replaced key.
                pending_comments.clear();
                continue;
            }
        }

        if !replaced && is_doc_marker && trimmed == "..." {
            if !out.is_empty() && !out.ends_with("\n\n") {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push('\n');
            }
            out.push_str(replacement);
            if !replacement.ends_with('\n') {
                out.push('\n');
            }
            replaced = true;
            out.push_str(line);
            out.push('\n');
            continue;
        }

        if is_top_level && is_matching_yaml_key(line, key).is_some() {
            let after_colon = is_matching_yaml_key(line, key).unwrap_or("");
            if !replaced {
                out.push_str(replacement);
                if !replacement.ends_with('\n') {
                    out.push('\n');
                }
                replaced = true;
            }
            skipping = true;
            flow_depth = yaml_flow_delta(after_colon).max(0);
            pending_comments.clear();
            continue;
        }

        out.push_str(line);
        out.push('\n');
    }

    if skipping {
        // Flush any trailing comments at EOF after the replaced section.
        for c in pending_comments.drain(..) {
            out.push_str(c);
            out.push('\n');
        }
    }

    if !replaced {
        if !out.is_empty() && !out.ends_with("\n\n") {
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push('\n');
        }
        out.push_str(replacement);
        if !replacement.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}
