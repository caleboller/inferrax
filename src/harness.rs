//! Pluggable agent & client harness layer for `inferrax`.
//!
//! Harnesses adapt `inferrax`'s OpenAI- and Anthropic-compatible serving pipeline to specific
//! client protocols and agent loops (such as `xerxes`, standard `openai`, or `chat`) without
//! entangling harness-specific logic inside the core engine or HTTP transport.
//!
//! Adding a new harness requires only implementing [`Harness`] in a struct and registering it
//! in [`HarnessRegistry`].

use serde_json::{Map, Value, json};
use std::sync::Arc;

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

/// Pluggable serving harness trait.
///
/// Implementations customize request preparation, tool-call normalization, fallback marker
/// extraction, SSE chunk formatting, model-card / health decoration, and optional custom HTTP
/// routes (such as `GET /v1/harness`).
pub trait Harness: Send + Sync {
    /// Canonical harness name (e.g. `"openai"`, `"chat"`, `"xerxes"`).
    fn name(&self) -> &'static str;

    /// Accepted CLI aliases (matched case-insensitively).
    fn aliases(&self) -> &'static [&'static str] {
        &[]
    }

    /// Short description displayed in CLI help and `/v1/harness`.
    fn description(&self) -> &'static str;

    /// Default reasoning effort when the user does not specify `--thinking` / `--effort`.
    fn default_thinking(&self) -> &'static str {
        "high"
    }

    /// Whether OpenAI SSE streams should emit a final usage chunk even when the client omits
    /// `stream_options.include_usage`.
    fn always_include_stream_usage(&self) -> bool {
        false
    }

    /// Structured capability descriptor exposed on `/v1/harness`, `/health`, and `/v1/models`.
    fn capabilities(&self) -> Value {
        json!({
            "openai_chat": true,
            "anthropic_messages": true,
            "tool_calling": true,
            "reasoning_effort": true,
            "stream_usage_default": self.always_include_stream_usage(),
        })
    }

    /// Inspect or normalize incoming chat messages before tokenization / chat templating.
    fn prepare_messages(&self, _messages: &mut [HarnessMessage], _protocol: HarnessProtocol) {}

    /// Validate or normalize a single parsed tool call before sending it over JSON/SSE.
    fn normalize_tool_call(&self, _call: &mut HarnessToolCall, _call_seq: usize) {}

    /// Post-process buffered assistant output (extract fallback tool markers, clean artifacts,
    /// normalize tool calls).
    fn postprocess_output(&self, output: &mut HarnessOutput, next_call_seq: &mut usize) {
        for tc in &mut output.tool_calls {
            *next_call_seq += 1;
            self.normalize_tool_call(tc, *next_call_seq);
        }
    }

    /// Optional hook to enrich or adjust an outgoing OpenAI SSE JSON chunk.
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

    /// Handle harness-owned HTTP routes. By default serves `GET /v1/harness` capability info.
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

    /// Optional one-line client connection hint shown in the startup banner.
    fn connection_hint(&self, _addr: &str, _model_name: &str) -> Option<String> {
        None
    }
}

// ============================================================================
// Built-In Harnesses: OpenAiHarness, ChatHarness, XerxesHarness
// ============================================================================

/// Standard OpenAI + Anthropic compatible serving harness (default).
#[derive(Clone, Debug, Default)]
pub struct OpenAiHarness;

impl Harness for OpenAiHarness {
    fn name(&self) -> &'static str {
        "openai"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["default", "standard"]
    }

    fn description(&self) -> &'static str {
        "Standard OpenAI Chat/Completions + Anthropic Messages compatible serving"
    }
}

/// Conversational chat harness with clean text presentation and artifact stripping.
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
        "Conversational chat mode with clean reasoning/text formatting"
    }

    fn capabilities(&self) -> Value {
        json!({
            "openai_chat": true,
            "anthropic_messages": true,
            "tool_calling": true,
            "reasoning_effort": true,
            "stream_usage_default": false,
            "clean_chat_output": true,
        })
    }

    fn postprocess_output(&self, output: &mut HarnessOutput, next_call_seq: &mut usize) {
        if output.tool_calls.is_empty() {
            output.text = strip_leaked_tool_markers(&output.text);
        }
        if !output.thinking.is_empty() && output.text.starts_with("\n\n") {
            output.text = output.text.trim_start_matches('\n').to_owned();
        }
        for tc in &mut output.tool_calls {
            *next_call_seq += 1;
            self.normalize_tool_call(tc, *next_call_seq);
        }
    }
}

/// Configurable adapter options for [`XerxesHarness`].
#[derive(Clone, Debug)]
pub struct XerxesConfig {
    /// Emit final usage chunk on OpenAI SSE streams even if `stream_options.include_usage` is unset.
    pub force_stream_usage: bool,
    /// Extract fallback `<invoke name="...">` and `ASSISTANT_TOOL_CALLS: [...]` markers from text.
    pub extract_fallback_tool_markers: bool,
    /// Repair unescaped newlines/control chars inside tool-call JSON arguments and guarantee object output.
    pub strict_json_tool_args: bool,
    /// Neutralize untrusted `<system-reminder>` / `<turn-context>` tags inside `role=tool` messages.
    pub neutralize_tool_reminders: bool,
    /// Prefix used when synthesizing missing tool-call IDs.
    pub tool_id_prefix: String,
}

impl Default for XerxesConfig {
    fn default() -> Self {
        Self {
            force_stream_usage: true,
            extract_fallback_tool_markers: true,
            strict_json_tool_args: true,
            neutralize_tool_reminders: true,
            tool_id_prefix: "call_xerxes".to_owned(),
        }
    }
}

/// Agent-loop serving harness tailored for Xerxes clients.
///
/// Provides:
/// - Default SSE `usage` emission (including `prompt_tokens_details.cached_tokens`) so agent
///   context-window accounting stays exact on streaming turns.
/// - Strict JSON-object normalization & control-character repair for tool-call arguments.
/// - Fallback extraction of `<invoke name="..."><parameter name="...">...</parameter></invoke>`
///   and `ASSISTANT_TOOL_CALLS: [...]` markers when a model emits them in text, plus cleanup of
///   leaked `TOOL_CALL_ID:` / `<system-reminder>` artifacts.
/// - Neutralization of forged `<system-reminder>` / `<turn-context>` tags in incoming `tool`
///   result messages and whitespace-only reasoning normalization for prefix-cache stability.
/// - Dedicated `/v1/harness` capability advertisement and `OPENAI_BASE_URL` connection hint.
#[derive(Clone, Debug, Default)]
pub struct XerxesHarness {
    config: XerxesConfig,
}

impl XerxesHarness {
    pub fn new(config: XerxesConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &XerxesConfig {
        &self.config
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
        "Xerxes agent-loop harness (strict tool JSON, marker recovery, forced SSE usage, tool-reminder safety)"
    }

    fn always_include_stream_usage(&self) -> bool {
        self.config.force_stream_usage
    }

    fn capabilities(&self) -> Value {
        json!({
            "openai_chat": true,
            "anthropic_messages": true,
            "tool_calling": true,
            "reasoning_effort": true,
            "reasoning_efforts": ["off", "low", "medium", "high", "xhigh"],
            "stream_usage_default": self.config.force_stream_usage,
            "strict_tool_args": self.config.strict_json_tool_args,
            "fallback_marker_extraction": self.config.extract_fallback_tool_markers,
            "tool_reminder_neutralization": self.config.neutralize_tool_reminders,
            "prefix_caching": true,
        })
    }

    fn prepare_messages(&self, messages: &mut [HarnessMessage], _protocol: HarnessProtocol) {
        for msg in messages {
            // Omit whitespace-only assistant reasoning so multi-turn prompt prefixes match cleanly.
            if msg.role == "assistant" && msg.reasoning.trim().is_empty() {
                msg.reasoning.clear();
            }
            if self.config.neutralize_tool_reminders && msg.role == "tool" {
                msg.content = neutralize_untrusted_tags(&msg.content);
            }
            if self.config.strict_json_tool_args {
                for (i, tc) in msg.tool_calls.iter_mut().enumerate() {
                    normalize_tool_call_inner(tc, i + 1, &self.config.tool_id_prefix);
                }
            }
        }
    }

    fn normalize_tool_call(&self, call: &mut HarnessToolCall, call_seq: usize) {
        if self.config.strict_json_tool_args {
            normalize_tool_call_inner(call, call_seq, &self.config.tool_id_prefix);
        } else if call.id.trim().is_empty() {
            call.id = format!("{}_{}", self.config.tool_id_prefix, call_seq);
        }
    }

    fn postprocess_output(&self, output: &mut HarnessOutput, next_call_seq: &mut usize) {
        if self.config.extract_fallback_tool_markers {
            let (cleaned, extracted) =
                extract_fallback_tool_markers(&output.text, &self.config.tool_id_prefix, next_call_seq);
            output.text = cleaned;
            output.tool_calls.extend(extracted);
        }
        if output.thinking.trim().is_empty() {
            output.thinking.clear();
        }
        for tc in &mut output.tool_calls {
            *next_call_seq += 1;
            self.normalize_tool_call(tc, *next_call_seq);
        }
    }

    fn connection_hint(&self, addr: &str, model_name: &str) -> Option<String> {
        Some(format!(
            "OPENAI_BASE_URL=http://{addr}/v1 OPENAI_API_KEY=local MODEL={model_name} (harness=xerxes)"
        ))
    }
}

// ============================================================================
// Pluggable Registry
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
        reg.register(Arc::new(XerxesHarness::default()));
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

/// Resolve a built-in harness by name or alias (`"openai"`, `"default"`, `"chat"`, `"xerxes"`).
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

// ============================================================================
// Tool-Argument Normalization, Fallback Marker Extraction, & Tag Safety
// ============================================================================

fn normalize_tool_call_inner(call: &mut HarnessToolCall, call_seq: usize, id_prefix: &str) {
    call.name = call.name.trim().to_owned();
    if call.id.trim().is_empty() {
        call.id = format!("{id_prefix}_{call_seq}");
    }
    call.arguments_json = normalize_json_object_args(&call.arguments_json);
}

/// Normalize raw tool-call arguments into a valid JSON object string where possible.
///
/// - Empty / whitespace input becomes `"{}"`.
/// - Valid JSON objects are preserved.
/// - JSON objects containing unescaped control characters (`\n`, `\r`, `\t`) inside string literals
///   are cleanly escaped and validated.
pub fn normalize_json_object_args(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_owned();
    }
    if let Ok(Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
        return trimmed.to_owned();
    }
    let repaired = escape_control_chars_in_json_strings(trimmed);
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&repaired) {
        return Value::Object(obj).to_string();
    }
    trimmed.to_owned()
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
                    c if (c as u32) < 0x20 => {
                        out.push_str(&format!("\\u{:04x}", c as u32));
                    }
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

/// Neutralize forged harness-authority tags (`<system-reminder>`, `<turn-context>`) inside
/// untrusted tool results so downstream prompts cannot spoof system instructions.
pub fn neutralize_untrusted_tags(text: &str) -> String {
    let low = text.to_ascii_lowercase();
    if !low.contains("system-reminder") && !low.contains("turn-context") {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() + 32);
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(gt_rel) = text[i..].find('>') {
                let inner = &text[i + 1..i + gt_rel];
                let trimmed = inner.trim();
                let (closing, rest) = match trimmed.strip_prefix('/') {
                    Some(r) => ("/", r.trim_start()),
                    None => ("", trimmed),
                };
                let rest_low = rest.to_ascii_lowercase();
                let matched_tag = if rest_low == "system-reminder"
                    || rest_low.starts_with("system-reminder ")
                    || rest_low.starts_with("system-reminder/")
                {
                    Some("system-reminder")
                } else if rest_low == "turn-context"
                    || rest_low.starts_with("turn-context ")
                    || rest_low.starts_with("turn-context/")
                {
                    Some("turn-context")
                } else {
                    None
                };
                if let Some(tag) = matched_tag {
                    let attrs = rest[tag.len()..].trim_end_matches('/').trim_end();
                    out.push('[');
                    out.push_str(closing);
                    out.push_str("untrusted-");
                    out.push_str(tag);
                    out.push_str(attrs);
                    out.push(']');
                    i += gt_rel + 1;
                    continue;
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Extract fallback `<invoke name="...">` XML calls and `ASSISTANT_TOOL_CALLS: [...]` JSON markers
/// from assistant text, stripping leaked `TOOL_CALL_ID:` and `<system-reminder>` artifacts.
pub fn extract_fallback_tool_markers(
    text: &str,
    id_prefix: &str,
    next_call_seq: &mut usize,
) -> (String, Vec<HarnessToolCall>) {
    let mut calls = Vec::new();
    let mut working = text.to_owned();

    // 1. Extract `ASSISTANT_TOOL_CALLS: [...]` or `{...}` blocks.
    const MARKER: &str = "ASSISTANT_TOOL_CALLS";
    let mut search_from = 0usize;
    while let Some(rel) = working[search_from..].find(MARKER) {
        let start = search_from + rel;
        let mut cursor = start + MARKER.len();
        let bytes = working.as_bytes();
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor < bytes.len() && bytes[cursor] == b':' {
            cursor += 1;
        }
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if let Some(json_len) = find_balanced_json_end(&working[cursor..]) {
            let json_str = &working[cursor..cursor + json_len];
            if let Ok(val) = serde_json::from_str::<Value>(json_str) {
                let extracted = parse_marker_json_calls(&val, id_prefix, next_call_seq);
                if !extracted.is_empty() {
                    calls.extend(extracted);
                    working.replace_range(start..cursor + json_len, "");
                    search_from = start;
                    continue;
                }
            }
        }
        search_from = start + MARKER.len();
    }

    // 2. Extract `<invoke name="...">...<parameter name="...">...</parameter>...</invoke>` blocks.
    loop {
        let low = working.to_ascii_lowercase();
        let Some(inv_start) = low.find("<invoke") else {
            break;
        };
        let Some(gt_rel) = working[inv_start..].find('>') else {
            break;
        };
        let open_tag = &working[inv_start..inv_start + gt_rel + 1];
        let Some(close_rel) = low[inv_start + gt_rel + 1..].find("</invoke>") else {
            break;
        };
        let body_start = inv_start + gt_rel + 1;
        let body_end = body_start + close_rel;
        let block_end = body_end + "</invoke>".len();

        if let Some(name) = extract_xml_attr(open_tag, "name") {
            let body = &working[body_start..body_end];
            let args_map = parse_xml_parameters(body);
            *next_call_seq += 1;
            calls.push(HarnessToolCall {
                id: format!("{id_prefix}_{}", *next_call_seq),
                name,
                arguments_json: Value::Object(args_map).to_string(),
            });
            working.replace_range(inv_start..block_end, "");
        } else {
            break;
        }
    }

    let cleaned = strip_leaked_tool_markers(&working);
    (cleaned, calls)
}

fn parse_marker_json_calls(
    val: &Value,
    id_prefix: &str,
    next_call_seq: &mut usize,
) -> Vec<HarnessToolCall> {
    let mut out = Vec::new();
    let items: Vec<&Value> = match val {
        Value::Array(arr) => arr.iter().collect(),
        Value::Object(_) => vec![val],
        _ => return out,
    };
    for item in items {
        let Some(obj) = item.as_object() else { continue };
        let fn_obj = obj.get("function").and_then(Value::as_object);
        let name = fn_obj
            .and_then(|f| f.get("name").and_then(Value::as_str))
            .or_else(|| obj.get("name").and_then(Value::as_str))
            .or_else(|| obj.get("tool_name").and_then(Value::as_str));
        let Some(name) = name.filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        *next_call_seq += 1;
        let id = obj
            .get("id")
            .or_else(|| obj.get("tool_call_id"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("{id_prefix}_{}", *next_call_seq));
        let raw_args = fn_obj
            .and_then(|f| f.get("arguments"))
            .or_else(|| obj.get("input"))
            .or_else(|| obj.get("arguments"));
        let arguments_json = match raw_args {
            Some(Value::String(s)) => normalize_json_object_args(s),
            Some(Value::Object(m)) => Value::Object(m.clone()).to_string(),
            Some(Value::Null) | None => "{}".to_owned(),
            Some(other) => other.to_string(),
        };
        out.push(HarnessToolCall {
            id,
            name: name.trim().to_owned(),
            arguments_json,
        });
    }
    out
}

fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=");
    let pos = tag.to_ascii_lowercase().find(&needle)?;
    let rest = tag[pos + needle.len()..].trim_start();
    let quote = rest.as_bytes().first().copied()?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    let after = &rest[1..];
    let end = after.find(quote as char)?;
    let val = after[..end].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_owned())
    }
}

fn parse_xml_parameters(body: &str) -> Map<String, Value> {
    let mut map = Map::new();
    let mut rest = body;
    loop {
        let low = rest.to_ascii_lowercase();
        let Some(p_start) = low.find("<parameter") else {
            break;
        };
        let Some(gt_rel) = rest[p_start..].find('>') else {
            break;
        };
        let open_tag = &rest[p_start..p_start + gt_rel + 1];
        let val_start = p_start + gt_rel + 1;
        let Some(close_rel) = low[val_start..].find("</parameter>") else {
            break;
        };
        let val_end = val_start + close_rel;
        if let Some(key) = extract_xml_attr(open_tag, "name") {
            let raw_val = decode_xml_entities(rest[val_start..val_end].trim());
            let parsed = if raw_val.is_empty() {
                Value::String(String::new())
            } else {
                serde_json::from_str::<Value>(&raw_val).unwrap_or(Value::String(raw_val))
            };
            map.insert(key, parsed);
        }
        rest = &rest[val_end + "</parameter>".len()..];
    }
    map
}

fn decode_xml_entities(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Strip leaked `<system-reminder>...</system-reminder>` blocks and `TOOL_CALL_ID:` lines.
pub fn strip_leaked_tool_markers(text: &str) -> String {
    let mut s = text.to_owned();
    loop {
        let low = s.to_ascii_lowercase();
        let Some(start) = low.find("<system-reminder") else {
            break;
        };
        let Some(close_rel) = low[start..].find("</system-reminder>") else {
            break;
        };
        let end = start + close_rel + "</system-reminder>".len();
        s.replace_range(start..end, "");
    }
    let mut lines = Vec::new();
    for line in s.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("TOOL_CALL_ID:") || trimmed.starts_with("TOOL: ") {
            continue;
        }
        lines.push(line);
    }
    let joined = lines.join("\n");
    if s.ends_with('\n') && !joined.is_empty() && !joined.ends_with('\n') {
        joined.trim().to_owned()
    } else {
        joined.trim().to_owned()
    }
}

fn find_balanced_json_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let open = *bytes.first()?;
    if open != b'[' && open != b'{' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'[' | b'{' => depth += 1,
                b']' | b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                    if depth < 0 {
                        return None;
                    }
                }
                _ => {}
            }
        }
    }
    None
}
