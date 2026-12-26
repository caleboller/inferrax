//! CLI text/token conversion, interactive chat, serving dashboard, and measurement.
//! Model execution stays in the library.

use inferrax::{
    ActQuantMode, Checkpoint, DFlash2, KvCacheMode, QuantFormat, Server, greedy_token,
    cli::{ChatArgs, ServeArgs, parse_byte_size, parse_token_count},
    harness::{
        HarnessLaunchContext, forward_signal_to_active_child, preflight_executable,
        resolve_harness, spawn_harness,
    },
    hf::{
        HfOptions, ModelSpec, ResolvedModel, parse_model_spec, resolve_hf_repo,
        resolve_model_spec, validate_revision,
    },
    rax,
    scheduler::{Scheduler, SchedulerOptions},
    server::{ChatDelta, ChatFormatter, ChatTurn},
    ui,
};
use serde_json::json;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

// Minimal async-signal-safe SIGINT/SIGTERM handlers so `inferrax serve` interrupts any
// in-flight prefill, restores the terminal alternate screen if active, and exits cleanly
// on first signal, or forces immediate POSIX `_exit` on a second signal so it can never hang.
static SIGINT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TUI_ACTIVE: AtomicBool = AtomicBool::new(false);

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

fn restore_tui_async_safe() {
    if TUI_ACTIVE.swap(false, Ordering::Relaxed) {
        const SEQ: &[u8] = b"\x1b[?25h\x1b[?1049l";
        // SAFETY: `write(2)` is async-signal-safe per POSIX.
        unsafe {
            let _ = write(2, SEQ.as_ptr().cast(), SEQ.len());
        }
    }
}

extern "C" fn handle_stop_signal(sig: i32) {
    let n = SIGINT_COUNT.fetch_add(1, Ordering::Relaxed);
    inferrax::request_interrupt();
    if n >= 1 {
        restore_tui_async_safe();
        let code = if sig == SIGTERM { 143 } else { 130 };
        // SAFETY: `_exit` is async-signal-safe per POSIX.
        unsafe { _exit(code); }
    }
}

// Custom no-op SIGINT handler used while an interactive child harness owns the terminal:
// POSIX `execve` resets caught handlers back to SIG_DFL in the child (unlike SIG_IGN),
// so Ctrl-C works natively inside `xerxes`/`claude`/`hermes` without prematurely killing
// the background `inferrax` server.
extern "C" fn pass_sigint_to_child(_sig: i32) {}

// Forward SIGTERM cleanly to the active child harness and interrupt the background server.
extern "C" fn handle_launcher_sigterm(_sig: i32) {
    forward_signal_to_active_child(SIGTERM);
    inferrax::request_interrupt();
}

unsafe extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
    fn _exit(status: i32) -> !;
}

fn install_sigint_bridge(shutdown: Arc<AtomicBool>) -> thread::JoinHandle<()> {
    SIGINT_COUNT.store(0, Ordering::Relaxed);
    inferrax::clear_interrupt();
    // SAFETY: `handle_stop_signal` only performs lock-free atomic ops and async-signal-safe syscalls.
    unsafe {
        signal(SIGINT, handle_stop_signal);
        signal(SIGTERM, handle_stop_signal);
    }
    thread::spawn(move || {
        while !shutdown.load(Ordering::Relaxed) {
            if SIGINT_COUNT.load(Ordering::Relaxed) > 0 {
                shutdown.store(true, Ordering::Relaxed);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
    })
}

pub(super) fn resolve_cli_model(
    spec: &str,
    revision: Option<&str>,
    offline: bool,
    preferred_quant: Option<QuantFormat>,
) -> Result<ResolvedModel, String> {
    let mut opts = HfOptions::default();
    if offline {
        opts.offline = true;
    }
    opts.preferred_quant = preferred_quant;
    match parse_model_spec(spec)? {
        ModelSpec::Local(_) => resolve_model_spec(spec, &opts),
        ModelSpec::HuggingFace(mut repo) => {
            if let Some(rev) = revision {
                repo.revision = Some(rev.to_owned());
            }
            resolve_hf_repo(&repo, &opts)
        }
    }
}

fn tokenizer(dir: &Path) -> Result<Tokenizer, String> {
    let primary = dir.join("tokenizer.json");
    let compat = dir.join("tokenizer-compat").join("tokenizer.json");
    let mut t = if primary.is_file() {
        Tokenizer::from_file(&primary).map_err(|e| format!("{}: {e}", primary.display()))?
    } else if compat.is_file() {
        Tokenizer::from_file(&compat).map_err(|e| format!("{}: {e}", compat.display()))?
    } else {
        let bytes = rax::load_tokenizer_bytes(dir)?;
        Tokenizer::from_bytes(&bytes)
            .map_err(|e| format!("embedded tokenizer.json in {}: {e}", dir.display()))?
    };
    t.with_padding(None);
    t.with_truncation(None)
        .map_err(|e| format!("disabling truncation: {e}"))?;
    Ok(t)
}

fn encode(t: &Tokenizer, prompt: &str) -> Result<Vec<u32>, String> {
    t.encode(prompt, false)
        .map(|encoding| encoding.get_ids().to_vec())
        .map_err(|e| format!("encoding prompt: {e}"))
}

fn decode(t: &Tokenizer, ids: &[u32]) -> Result<String, String> {
    t.decode(ids, false)
        .map_err(|e| format!("decoding response: {e}"))
}

fn positive(name: &str, value: &str, max: usize) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|n| (1..=max).contains(n))
        .ok_or_else(|| format!("{name} must be between 1 and {max}"))
}

pub(super) fn run(cmd: &str, model_spec: &str, raw_args: &[String]) -> Result<(), String> {
    let is_batch = matches!(cmd, "batch" | "bench-batch");
    let (mut expert, mut shared, mut lookahead) = (None, None, None);
    let (mut draft_spec, mut draft_fmt, mut draft_clip): (
        Option<String>,
        Option<QuantFormat>,
        Option<Option<f32>>,
    ) = (None, None, None);
    let mut target_quant: Option<Option<QuantFormat>> = None;
    let mut act_quant: Option<ActQuantMode> = None;
    let mut kv_cache: Option<KvCacheMode> = None;
    let mut max_model_len: Option<usize> = None;
    let mut revision: Option<String> = None;
    let mut offline = false;
    let mut no_draft = false;
    let mut positional: Vec<&str> = Vec::new();

    let mut i = 0;
    while i < raw_args.len() {
        let tok = raw_args[i].as_str();
        if !tok.starts_with('-') {
            positional.push(tok);
            i += 1;
            continue;
        }
        let (flag, eq_val) = if tok.starts_with("--") {
            match tok.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (tok, None),
            }
        } else {
            (tok, None)
        };
        let next_val = |idx: &mut usize| -> Result<&str, String> {
            if let Some(v) = eq_val {
                Ok(v)
            } else {
                let v = raw_args
                    .get(*idx + 1)
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                *idx += 1;
                Ok(v.as_str())
            }
        };
        match flag {
            "--offline" => {
                offline = eq_val.map_or(true, |v| !matches!(v.to_ascii_lowercase().as_str(), "false" | "0" | "no" | "off"));
            }
            "--no-draft" => {
                no_draft = eq_val.map_or(true, |v| !matches!(v.to_ascii_lowercase().as_str(), "false" | "0" | "no" | "off"));
            }
            "--quant" | "--model-format" => {
                if target_quant.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                let n = next_val(&mut i)?;
                if n.eq_ignore_ascii_case("native") || n.eq_ignore_ascii_case("auto") {
                    target_quant = Some(None);
                } else {
                    target_quant = Some(Some(QuantFormat::parse(n)?));
                }
            }
            "--act-quant" => {
                if act_quant.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                act_quant = Some(ActQuantMode::parse(next_val(&mut i)?)?);
            }
            "--kv-cache" => {
                if kv_cache.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                kv_cache = Some(KvCacheMode::parse(next_val(&mut i)?)?);
            }
            "--max-model-len" => {
                if max_model_len.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                max_model_len = Some(parse_token_count(flag, next_val(&mut i)?, i32::MAX as usize - 1)?);
            }
            "--revision" => {
                if revision.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                let r = next_val(&mut i)?;
                validate_revision(r)?;
                revision = Some(r.to_owned());
            }
            "--expert-cache-mib" | "--expert-cap" => {
                if expert.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                let bytes = parse_byte_size(flag, next_val(&mut i)?, true)?;
                expert = Some(
                    usize::try_from(bytes).map_err(|_| format!("invalid {flag} size"))?,
                );
            }
            "--shared-cache-mib" => {
                if shared.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                let bytes = parse_byte_size(flag, next_val(&mut i)?, true)?;
                shared = Some(
                    usize::try_from(bytes).map_err(|_| format!("invalid {flag} size"))?,
                );
            }
            "--lookahead" => {
                if lookahead.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                let n = next_val(&mut i)?;
                let v = n
                    .parse::<usize>()
                    .map_err(|_| format!("invalid {flag} value: {n}"))?;
                if v > 15 {
                    return Err(format!("{flag} must be between 0 and 15 (got {v})"));
                }
                lookahead = Some(v);
            }
            "--draft" => {
                if draft_spec.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                draft_spec = Some(next_val(&mut i)?.to_owned());
            }
            "--draft-format" => {
                if draft_fmt.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                draft_fmt = Some(QuantFormat::parse(next_val(&mut i)?)?);
            }
            "--draft-clip" if is_batch => {
                if draft_clip.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                let n = next_val(&mut i)?;
                if n.eq_ignore_ascii_case("auto") {
                    draft_clip = Some(None);
                } else {
                    let v = n
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                        .ok_or_else(|| format!("invalid {flag} value: {n}"))?;
                    draft_clip = Some(Some(v));
                }
            }
            other => return Err(format!("unknown {cmd} option: {other}")),
        }
        i += 1;
    }
    let args = positional.as_slice();
    let start = Instant::now();
    let resolved = resolve_cli_model(
        model_spec,
        revision.as_deref(),
        offline,
        target_quant.flatten(),
    )?;
    let dir = resolved.model_path.as_path();
    let mut resolved_draft = if no_draft {
        None
    } else if let Some(dspec) = &draft_spec {
        Some(resolve_cli_model(dspec, None, offline, draft_fmt)?.model_path)
    } else {
        resolved.companion_draft.clone()
    };
    if no_draft {
        lookahead = Some(0);
    }
    // SAFETY: all generation commands require completed, immutable checkpoints.
    let mut model = unsafe { Checkpoint::open(dir) }?;
    let (rec_shared, rec_expert) = inferrax::server::recommended_cache_budgets(&model);
    let cache_bytes = expert.unwrap_or(rec_expert);
    let shared_bytes = shared.unwrap_or(rec_shared);
    if let Some(q) = target_quant {
        model.set_target_quant(q);
    }
    if let Some(aq) = act_quant {
        model.set_act_quant(aq);
    }
    if let Some(kv) = kv_cache {
        model.set_kv_cache(kv);
    }
    model.set_expert_cache_bytes(cache_bytes)?;
    model.set_shared_cache_bytes(shared_bytes);
    if matches!(cmd, "bench-decode" | "bench-batch") {
        let _ = model.prewarm_experts();
    }
    if let Some(dpath) = resolved_draft.as_deref() {
        if model.is_inkling2_mtp_target() && !Checkpoint::is_dflash2_dir(dpath) {
            let fmt = draft_fmt.unwrap_or(QuantFormat::MxFp8);
            model.set_mtp_path(dpath, fmt)?;
            resolved_draft = None;
        }
    }
    if is_batch {
        let [count, slots, budget, prompts @ ..] = args else {
            return Err(format!(
                "Usage: inferrax {cmd} <MODEL> <NEW_TOKENS> <CC> <TOKEN_BUDGET> <PROMPT...>"
            ));
        };
        if prompts.is_empty() {
            return Err("batch requires at least one prompt".into());
        }
        let count = positive("NEW_TOKENS", count, 65536)?;
        let slots = positive("MAX_SEQUENCES", slots, 4096)?;
        let budget = parse_token_count("TOKEN_BUDGET", budget, i32::MAX as usize)?;
        let t = tokenizer(dir)?;
        if let Some(dpath) = resolved_draft.as_deref() {
            let fmt = draft_fmt.unwrap_or_else(|| {
                if model.is_inkling2_mtp_target() {
                    QuantFormat::MxFp8
                } else {
                    QuantFormat::MxFp4
                }
            });
            // SAFETY: immutable DFlash2 draft checkpoint directory.
            let mut draft = unsafe { DFlash2::open_with_format(dpath, &model, fmt) }?;
            let draft_limit = draft.max_tree_drafts();
            let max_drafts = lookahead
                .unwrap_or(draft_limit)
                .min(draft_limit);
            match draft_clip.unwrap_or(None) {
                None => draft.set_throughput_sizing(true, 0),
                Some(c) => draft.set_adaptive_clip(c, 0),
            }
            let scheduler = Scheduler::with_options(
                &model,
                Some(&draft),
                SchedulerOptions {
                    max_sequences: slots,
                    token_budget: budget,
                    lookahead: max_drafts,
                    max_model_len,
                    prefix_cache_entries: 0,
                },
            )?;
            let measure = (cmd == "bench-batch").then_some((&model, max_drafts));
            return batch(scheduler, &t, prompts, count, measure);
        }
        let window = lookahead.unwrap_or_else(|| model.default_mtp_lookahead());
        let mut scheduler = Scheduler::with_options(
            &model,
            None,
            SchedulerOptions {
                max_sequences: slots,
                token_budget: budget,
                lookahead: window,
                max_model_len,
                prefix_cache_entries: 0,
            },
        )?;
        if window > 0 && !model.has_builtin_mtp() {
            scheduler.set_draft_tokenizer(&t);
        }
        let measure = (cmd == "bench-batch").then_some((&model, window));
        return batch(scheduler, &t, prompts, count, measure);
    }
    if resolved_draft.is_some() {
        return Err(format!(
            "`inferrax {cmd}` does not run external DFlash2 drafters; use `inferrax chat`, `inferrax serve`, or `inferrax batch` with `--draft`"
        ));
    }
    let [prompt, count] = args else {
        return Err(format!(
            "Usage: inferrax {cmd} <MODEL> <PROMPT|IDS> <NEW_TOKENS>"
        ));
    };
    let count = positive("NEW_TOKENS", count, 65536)?;
    let t = (cmd != "decode").then(|| tokenizer(dir)).transpose()?;
    let tokens = if let Some(t) = &t {
        encode(t, prompt)?
    } else {
        prompt
            .split(',')
            .map(|s| s.parse().map_err(|_| format!("invalid token ID: {s:?}")))
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut decoder = model.decoder()?;
    let mtp_depth = if model.has_builtin_mtp() && lookahead != Some(0) {
        let d = lookahead.unwrap_or_else(|| model.default_mtp_lookahead());
        if d > 0 {
            decoder.enable_mtp()?;
        }
        d
    } else {
        0
    };
    let ready = Instant::now();
    let logits = decoder.prefill(&tokens)?;
    let prefilled = Instant::now();
    let prefill_waits = model.metal_waits();
    let mut token = greedy_token(&logits)?;
    let first = Instant::now();
    let mut generated = vec![token];
    let mut draft_verified = 0usize;
    let mut draft_accepted = 0usize;

    // Live incremental streaming to stdout when running `generate` on a TTY.
    let live_stream = cmd == "generate" && io::stdout().is_terminal();
    let mut emitted_bytes = 0usize;
    let flush_live = |tok: &Tokenizer, ids: &[u32], emitted: &mut usize, eof: bool| -> Result<(), String> {
        let full = decode(tok, ids)?;
        if full.len() > *emitted {
            let delta = &full[*emitted..];
            let safe_end = if !eof && delta.ends_with('\u{FFFD}') {
                delta
                    .char_indices()
                    .rev()
                    .find(|&(_, ch)| ch != '\u{FFFD}')
                    .map(|(i, ch)| i + ch.len_utf8())
                    .unwrap_or(0)
            } else {
                delta.len()
            };
            if safe_end > 0 {
                let mut out = io::stdout();
                let _ = out.write_all(delta[..safe_end].as_bytes());
                let _ = out.flush();
                *emitted += safe_end;
            }
        }
        Ok(())
    };
    if live_stream {
        if let Some(tok) = &t {
            flush_live(tok, &generated, &mut emitted_bytes, false)?;
        }
    }

    while generated.len() < count && !model.is_eos(token) {
        if mtp_depth > 0 {
            let rem = count - generated.len();
            let room = decoder.context_limit().saturating_sub(decoder.position().unwrap_or(0) + 1);
            let max_d = mtp_depth.min(rem.saturating_sub(1)).min(room);
            if max_d > 0 {
                let drafts = decoder.propose_mtp(token, max_d)?;
                if !drafts.is_empty() {
                    let submitted = drafts.len();
                    let emitted = decoder.verify_greedy(token, &drafts)?;
                    draft_verified += submitted;
                    draft_accepted += emitted.len().saturating_sub(1);
                    for &tok_id in &emitted {
                        token = tok_id;
                        generated.push(tok_id);
                        if generated.len() >= count || model.is_eos(tok_id) {
                            break;
                        }
                    }
                    if live_stream {
                        if let Some(tok) = &t {
                            flush_live(tok, &generated, &mut emitted_bytes, false)?;
                        }
                    }
                    continue;
                }
            }
        }
        token = decoder.greedy(&[token])?;
        generated.push(token);
        if live_stream {
            if let Some(tok) = &t {
                flush_live(tok, &generated, &mut emitted_bytes, false)?;
            }
        }
    }
    let end = Instant::now();
    let Some(t) = t else {
        println!("tokens={generated:?}");
        return Ok(());
    };
    if cmd != "bench-decode" {
        if live_stream {
            flush_live(&t, &generated, &mut emitted_bytes, true)?;
            println!();
            let err_st = ui::Style::stderr();
            if err_st.tty {
                let steps = generated.len().saturating_sub(1);
                let decode_s = (end - first).as_secs_f64();
                let ttft_ms = (first - ready).as_secs_f64() * 1000.0;
                let tok_s = if steps > 0 && decode_s > 0.0 {
                    steps as f64 / decode_s
                } else {
                    0.0
                };
                eprintln!(
                    "\n  {} {}  {}  {} tok  {}  ttft {:.0} ms",
                    err_st.cyan_bold("⚡"),
                    err_st.cyan_bold(&format!("{tok_s:.1} tok/s")),
                    err_st.muted("•"),
                    generated.len(),
                    err_st.muted("•"),
                    ttft_ms
                );
            }
        } else {
            let output = decode(&t, &generated)?;
            println!("{output}");
        }
        return Ok(());
    }
    let output = decode(&t, &generated)?;
    // The prefill result supplies the first token; it is not a decode step.
    let steps = generated.len() - 1;
    let decode_secs = (end - first).as_secs_f64();
    let prefill = (prefilled - ready).as_secs_f64();
    let cache = model.expert_stats().map(|s| {
        json!({
            "budget_bytes": cache_bytes, "hits": s.hits, "misses": s.misses,
            "bytes_read": s.bytes_read, "resident_bytes": s.resident_bytes, "evictions": s.evictions,
        })
    });
    println!(
        "{}",
        json!({
            "setup_ms": (ready - start).as_secs_f64() * 1000.,
            "prompt_ids": tokens, "output_ids": generated, "text": output,
            "prefill_ms": prefill * 1000., "prefill_tok_s": tokens.len() as f64 / prefill,
            "ttft_ms": (first - ready).as_secs_f64() * 1000.,
            "decode_tokens": steps, "decode_ms": decode_secs * 1000.,
            "decode_tok_s": (steps > 0 && decode_secs > 0.).then(|| steps as f64 / decode_secs),
            "prefill_waits": prefill_waits, "decode_waits": model.metal_waits() - prefill_waits,
            "drafts": (draft_verified > 0).then(|| json!({
                "verified": draft_verified, "accepted": draft_accepted, "depth": mtp_depth,
            })),
            "expert_cache": cache,
            "shared_cache": (shared_bytes > 0).then(|| json!({
                "budget_bytes": shared_bytes, "resident_bytes": model.shared_cache_bytes(),
            })),
        })
    );
    Ok(())
}

fn batch(
    mut scheduler: Scheduler<'_>,
    t: &Tokenizer,
    prompts: &[&str],
    count: usize,
    measure: Option<(&Checkpoint, usize)>,
) -> Result<(), String> {
    let mut outputs = vec![Vec::new(); prompts.len()];
    let mut errors = vec![None; prompts.len()];
    for (i, prompt) in prompts.iter().enumerate() {
        scheduler.submit(&i.to_string(), encode(t, prompt)?, count)?;
    }
    // Measure scheduler execution including prompt processing, first-token
    // sampling and draining the queue. Tokenization and printing are outside.
    let start = Instant::now();
    while !scheduler.is_empty() {
        for event in scheduler.tick()? {
            let i: usize = event.id.parse().map_err(|_| "invalid scheduler ID")?;
            if let Some(token) = event.token {
                outputs[i].push(token);
            }
            errors[i] = event.error;
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let mut requests = Vec::new();
    for (i, ids) in outputs.iter().enumerate() {
        let row = json!({"id": i, "output_ids": ids, "text": decode(t, ids)?, "error": errors[i]});
        if measure.is_some() {
            requests.push(row);
        } else {
            println!("{row}");
        }
    }
    if let Some((model, window)) = measure {
        let tokens: usize = outputs.iter().map(Vec::len).sum();
        let mem = model.memory_stats();
        let mut report = json!({
            "requests": requests, "output_tokens": tokens, "elapsed_ms": seconds * 1000.,
            "output_tok_s": (seconds > 0.).then(|| tokens as f64 / seconds),
            "metal_waits": model.metal_waits(), "batched_dispatches": model.batched_dispatches(),
            "shared_cache_bytes": model.shared_cache_bytes(),
            "expert_resident_bytes": model.expert_stats().map_or(0, |s| s.resident_bytes),
            "peak_phys_bytes": mem.phys_footprint_peak_bytes,
            "phys_bytes": mem.phys_footprint_bytes,
            "peak_rss_bytes": mem.rss_peak_bytes,
            "metal_allocated_bytes": mem.metal_allocated_bytes,
        });
        if window > 0 {
            let stats = scheduler.draft_stats();
            report["lookahead"] = json!(window);
            report["drafts"] = json!({
                "verified": stats.verified, "accepted": stats.accepted, "replayed": stats.replayed,
            });
        }
        println!("{report}");
    }
    if errors.iter().any(Option::is_some) {
        return Err("batch contains failed requests".into());
    }
    Ok(())
}

pub(super) fn serve(args: ServeArgs) -> Result<(), String> {
    let st = ui::Style::stderr();
    eprint!("{}", ui::banner(st));

    let selected_harness = resolve_harness(&args.harness)?;
    let launch_child = selected_harness.is_launcher() && !args.config_only;

    // Fast-fail if the requested agent CLI binary is not installed BEFORE downloading weights.
    if launch_child {
        preflight_executable(selected_harness.as_ref(), None)?;
    }

    let resolved = resolve_cli_model(
        &args.model,
        args.revision.as_deref(),
        args.offline,
        args.target_quant,
    )?;
    let resolved_draft = if args.no_draft {
        None
    } else if let Some(draft_spec) = &args.draft {
        let rd = resolve_cli_model(draft_spec, None, args.offline, Some(args.draft_format))?;
        Some(rd.model_path)
    } else {
        resolved.companion_draft.clone()
    };

    let mut cfg = args.into_server_config(
        resolved.model_path.clone(),
        resolved.display_name.clone(),
        resolved_draft,
    );
    // In launcher mode, pick an ephemeral port unless the user explicitly passed `--port`
    // so multiple agent sessions can run side-by-side without port 8080 collisions.
    if launch_child && !args.port_explicit {
        cfg.port = 0;
    }
    let plain_mode = args.plain_mode;
    let config_only = args.config_only;
    let harness_args = args.harness_args.clone();
    let draft_format_explicit = args.draft_format_explicit;

    if cfg.draft_dir.is_some() && !draft_format_explicit {
        // Inkling-2 DSpark prefers MXFP8 by default unless the caller chose another format.
        if let Some(p) = &cfg.draft_dir {
            let is_mtp = !Checkpoint::is_dflash2_dir(p)
                && (p.is_file() || p.join("mtp.safetensors").is_file());
            if is_mtp {
                cfg.draft_format = QuantFormat::MxFp8;
            }
        }
    }
    let use_tui = st.tty && st.color && !ui::is_dumb_term() && !plain_mode && !launch_child;
    cfg.log_requests = !use_tui && !launch_child;
    let load_label = if cfg.draft_dir.is_some() {
        format!(
            "Booting {} [{}] + spec ({})...",
            cfg.model_name,
            cfg.harness,
            cfg.draft_format.name()
        )
    } else {
        format!("Booting {} [{}]...", cfg.model_name, cfg.harness)
    };
    let spinner = ui::Spinner::start(load_label);

    // SAFETY: local immutable checkpoint directories.
    let server = match unsafe { Server::start(cfg.clone()) } {
        Ok(s) => {
            spinner.finish_ok(&format!("Mounted {}", st.white_bold(&cfg.model_name)));
            s
        }
        Err(e) => {
            spinner.finish_clear();
            return Err(e);
        }
    };

    let addr = server.local_addr();
    let harness = server.harness();
    let launch_ctx = HarnessLaunchContext {
        addr: addr.to_string(),
        model_name: cfg.model_name.clone(),
        max_model_len: server.max_model_len(),
        default_thinking: cfg.default_thinking.clone(),
        supports_vision: server.supports_vision(),
        supports_thinking: server.supports_thinking(),
        passthrough_args: harness_args,
        config_home_override: None,
        binary_override: None,
    };

    if harness.is_launcher() {
        let min_ctx = harness.min_recommended_context();
        if min_ctx > 0 && server.max_model_len() < min_ctx {
            eprintln!(
                "  {} Context window is {} tokens; {} recommends at least {} (try `--max-model-len {}`).",
                st.amber_bold("!"),
                ui::fmt_num(server.max_model_len()),
                harness.name(),
                ui::fmt_num(min_ctx),
                ui::fmt_num(min_ctx),
            );
        }
    }

    // Ollama-style launcher mode: keep `inferrax` serving in the background, configure the
    // external agent CLI, hand over the terminal to it, and tear down cleanly when it exits.
    if launch_child {
        let shutdown = server.shutdown_handle();
        let model_name_disp = cfg.model_name.clone();
        let max_len_disp = server.max_model_len();
        let harness_name = harness.name();

        let bg = thread::Builder::new()
            .name("inferrax-serve-bg".into())
            .spawn(move || {
                let r = server.run();
                (server, r)
            })
            .map_err(|e| format!("failed to spawn background server thread: {e}"))?;

        // SAFETY: `pass_sigint_to_child` and `handle_launcher_sigterm` only perform lock-free
        // atomic ops / async-signal-safe `kill(2)`; `execve` resets caught handlers back to
        // SIG_DFL inside the spawned child harness so Ctrl-C works natively there.
        unsafe {
            signal(SIGINT, pass_sigint_to_child);
            signal(SIGTERM, handle_launcher_sigterm);
        }

        eprintln!(
            "  {} Launching {} → {}  {}  {} tok\n",
            st.green_bold("◈"),
            st.magenta_bold(harness_name),
            st.cyan_bold(&launch_ctx.base_url_root()),
            st.white_bold(&model_name_disp),
            ui::fmt_num(max_len_disp),
        );

        let spawn_res = spawn_harness(harness.as_ref(), &launch_ctx);

        // Restore normal stop signal handling and interrupt any in-flight prefill before join.
        unsafe {
            signal(SIGINT, handle_stop_signal);
            signal(SIGTERM, handle_stop_signal);
        }
        inferrax::request_interrupt();
        shutdown.store(true, Ordering::Relaxed);
        let (server, srv_res) = bg
            .join()
            .map_err(|_| "background server thread panicked".to_owned())?;
        inferrax::clear_interrupt();

        let (plan, exit_status) = match spawn_res {
            Ok(pair) => pair,
            Err(err) => return Err(err),
        };

        let stats = server.stats();
        let mut summary_lines = vec![
            format!(
                "{}  {} ({})   {} {}",
                st.muted("Harness:   "),
                st.magenta_bold(harness_name),
                st.white_bold(&plan.program),
                st.muted("endpoint:"),
                st.cyan(&launch_ctx.base_url_root()),
            ),
            format!(
                "{}  {}   {} {} hits ({} cached tok)",
                st.muted("Requests:  "),
                st.white_bold(&stats.total_requests.to_string()),
                st.muted("prefix cache:"),
                st.green_bold(&stats.prefix.hits.to_string()),
                st.green(&ui::fmt_num(stats.prefix.cached_tokens_read)),
            ),
            format!(
                "{}  {} peak phys  •  {} peak rss  •  {} Metal",
                st.muted("Memory:    "),
                st.cyan_bold(&ui::fmt_bytes(stats.memory.phys_footprint_peak_bytes as usize)),
                st.white_bold(&ui::fmt_bytes(stats.memory.rss_peak_bytes as usize)),
                st.white_bold(&ui::fmt_bytes(stats.memory.metal_allocated_bytes as usize)),
            ),
        ];
        if let Some(cfg_path) = &plan.config_path {
            summary_lines.push(format!(
                "{}  {}",
                st.muted("Config:    "),
                st.dim(&cfg_path.display().to_string()),
            ));
        }
        eprint!(
            "\n{}",
            ui::render_card(st, &st.magenta_bold("SESSION DEBRIEF"), &summary_lines, 64)
        );
        srv_res?;
        #[cfg(unix)]
        let interrupted_by_sigint = {
            use std::os::unix::process::ExitStatusExt;
            exit_status.signal() == Some(2) || exit_status.code() == Some(130)
        };
        #[cfg(not(unix))]
        let interrupted_by_sigint = exit_status.code() == Some(130);
        if !exit_status.success() && !interrupted_by_sigint {
            return Err(format!("harness '{harness_name}' exited with {exit_status}"));
        }
        return Ok(());
    }

    let configured_path = if harness.is_launcher() && config_only {
        let p = harness.configure(&launch_ctx)?;
        if let Some(path) = &p {
            eprintln!(
                "  {} Configured {} → {}",
                st.green_bold("✓"),
                st.magenta_bold(harness.name()),
                st.white_bold(&path.display().to_string()),
            );
        }
        p
    } else {
        None
    };
    let spec_label_plain = if let Some(fmt) = server.spec_format() {
        fmt.to_owned()
    } else if cfg.lookahead > 0 {
        format!("lookahead={}", cfg.lookahead)
    } else {
        "off".to_owned()
    };
    let spec_badge = if let Some(fmt) = server.spec_format() {
        if fmt.starts_with("mtp") {
            format!("{} {}", st.badge_green("MTP"), st.muted(fmt))
        } else {
            let clip = match cfg.draft_clip {
                None => "adaptive".to_owned(),
                Some(c) => format!("clip={c:.2}"),
            };
            format!(
                "{} {}",
                st.badge_green(&format!("DFLASH2 {}", fmt.to_uppercase())),
                st.muted(&clip)
            )
        }
    } else if cfg.lookahead > 0 {
        st.amber(&format!("lookahead={}", cfg.lookahead))
    } else {
        st.muted("off")
    };

    let shutdown = server.shutdown_handle();
    let bridge = install_sigint_bridge(Arc::clone(&shutdown));

    let mut final_tps_hist: Vec<f64> = Vec::new();
    let mut final_peak_tps: f64 = 0.0;

    let res = if use_tui {
        let meta = ui::DashboardMeta {
            addr: addr.to_string(),
            model_name: cfg.model_name.clone(),
            harness: server.harness_name().to_owned(),
            template: server.template_name().to_owned(),
            thinking: cfg.default_thinking.clone(),
            weights_fmt: cfg.target_quant.map_or("native", QuantFormat::name).to_owned(),
            act_quant: cfg.act_quant.name().to_owned(),
            max_model_len: server.max_model_len(),
            concurrency: server.concurrency(),
            token_budget: cfg.token_budget,
            spec_label: spec_label_plain,
            kv_fmt: cfg.kv_cache.name().to_owned(),
            expert_budget_bytes: cfg.expert_cache_bytes,
            total_ram_bytes: inferrax::server::total_memory_bytes(),
        };
        let telemetry = server.telemetry();
        let tui_stop = Arc::clone(&shutdown);
        let mut guard = ui::TuiGuard::enter();
        TUI_ACTIVE.store(true, Ordering::Relaxed);
        let ui_thread = std::thread::Builder::new()
            .name("inferrax-hud".into())
            .spawn(move || -> (Vec<f64>, f64) {
                let mut dash = ui::DashboardState::new();
                let mut err = io::stderr();
                while !tui_stop.load(Ordering::Relaxed) {
                    let sample = telemetry.dashboard_sample();
                    dash.push_sample(&sample);
                    let (cols, rows) = ui::term_size();
                    let frame = dash.render_frame(st, &meta, &sample, cols, rows);
                    let _ = err.write_all(frame.as_bytes());
                    let _ = err.flush();
                    for _ in 0..5 {
                        if tui_stop.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
                (dash.tps_history.into_iter().collect(), dash.peak_tps)
            })
            .ok();

        let r = server.run();
        shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = ui_thread {
            if let Ok((hist, pk)) = h.join() {
                final_tps_hist = hist;
                final_peak_tps = pk;
            }
        }
        TUI_ACTIVE.store(false, Ordering::Relaxed);
        guard.leave();
        r
    } else {
        let mut card_lines = vec![
            format!(
                "{}  {}   {} {}   {} {}   {} {}",
                st.muted("Model:     "),
                st.white_bold(&cfg.model_name),
                st.muted("harness:"),
                st.magenta_bold(server.harness_name()),
                st.muted("template:"),
                st.indigo(server.template_name()),
                st.muted("thinking:"),
                if cfg.default_thinking == "off" {
                    st.muted("off")
                } else {
                    st.amber(&cfg.default_thinking)
                }
            ),
            format!(
                "{}  weights {}   {} {}",
                st.muted("Precision: "),
                st.cyan_bold(cfg.target_quant.map_or("native", QuantFormat::name)),
                st.muted("act-quant:"),
                st.amber(cfg.act_quant.name()),
            ),
            format!(
                "{}  {} tok   {} {}   {} {}",
                st.muted("Context:   "),
                st.cyan_bold(&ui::fmt_num(server.max_model_len())),
                st.muted("cc:"),
                st.cyan_bold(&server.concurrency().to_string()),
                st.muted("budget:"),
                st.white_bold(&cfg.token_budget.to_string())
            ),
            format!("{}  {spec_badge}", st.muted("Speculate: ")),
            format!(
                "{}  shared {}  •  expert {}  •  kv {}  •  prefix {} slots",
                st.muted("Memory:    "),
                st.white_bold(&ui::fmt_bytes(
                    server.stats().shared_cache_bytes.max(cfg.shared_cache_bytes)
                )),
                st.white_bold(&ui::fmt_bytes(cfg.expert_cache_bytes)),
                st.cyan_bold(cfg.kv_cache.name()),
                st.green_bold(&cfg.prefix_cache_entries.to_string()),
            ),
            String::new(),
            format!(
                "{}  {}",
                st.cyan_bold("OpenAI:    "),
                st.white_bold(&format!("http://{addr}/v1"))
            ),
            format!(
                "{}  {}",
                st.muted("           "),
                st.muted("/v1/chat/completions  •  /v1/responses  •  /v1/completions  •  /v1/models  •  /v1/harness")
            ),
            format!(
                "{}  {}",
                st.indigo_bold("Anthropic: "),
                st.white_bold(&format!("http://{addr}"))
            ),
            format!(
                "{}  {}",
                st.muted("           "),
                st.muted("/v1/messages  •  /v1/messages/count_tokens  •  /health")
            ),
            String::new(),
            format!(
                "{}  {}",
                st.muted("Claude Code:"),
                st.dim(&format!(
                    "ANTHROPIC_BASE_URL=http://{addr} ANTHROPIC_AUTH_TOKEN=inferrax ANTHROPIC_API_KEY=\"\" claude --model {}",
                    cfg.model_name
                ))
            ),
        ];
        if let Some(path) = &configured_path {
            card_lines.push(format!(
                "{}  {}",
                st.green_bold("Config:    "),
                st.dim(&path.display().to_string())
            ));
        }
        if let Some(hint) = server.harness_hint() {
            card_lines.push(format!(
                "{}  {}",
                st.magenta_bold("Harness:   "),
                st.dim(&hint)
            ));
        }
        eprint!(
            "\n{}",
            ui::render_card(
                st,
                &format!("{} {}", st.green_bold("◈ LIVE"), st.white_bold(&format!("http://{addr}"))),
                &card_lines,
                68
            )
        );
        eprintln!(
            "  {} {}\n",
            st.muted("Live telemetry:"),
            st.dim("press Ctrl-C to stop")
        );
        let r = server.run();
        shutdown.store(true, Ordering::Relaxed);
        r
    };
    let _ = bridge.join();

    let stats = server.stats();
    let acc_pct = if stats.draft.verified > 0 {
        format!(
            "{:.1}% ({}/{})",
            100.0 * stats.draft.accepted as f64 / stats.draft.verified as f64,
            stats.draft.accepted,
            stats.draft.verified
        )
    } else {
        "—".into()
    };
    let mut summary_lines = vec![
        format!(
            "{}  {}   {} {} hits ({} cached tok)",
            st.muted("Requests:  "),
            st.white_bold(&stats.total_requests.to_string()),
            st.muted("prefix cache:"),
            st.green_bold(&stats.prefix.hits.to_string()),
            st.green(&ui::fmt_num(stats.prefix.cached_tokens_read)),
        ),
        format!(
            "{}  {}   {} {}",
            st.muted("Drafting:  "),
            st.cyan(&acc_pct),
            st.muted("expert resident:"),
            st.white_bold(&ui::fmt_bytes(stats.expert_resident_bytes)),
        ),
        format!(
            "{}  {} peak phys  •  {} peak rss  •  {} Metal",
            st.muted("Memory:    "),
            st.cyan_bold(&ui::fmt_bytes(stats.memory.phys_footprint_peak_bytes as usize)),
            st.white_bold(&ui::fmt_bytes(stats.memory.rss_peak_bytes as usize)),
            st.white_bold(&ui::fmt_bytes(stats.memory.metal_allocated_bytes as usize)),
        ),
    ];
    if final_peak_tps > 0.5 {
        summary_lines.push(format!(
            "{}  {}  {}",
            st.muted("Velocity:  "),
            st.magenta_bold(&format!("peak {:.1} tok/s", final_peak_tps)),
            ui::render_sparkline(st, &final_tps_hist, 32),
        ));
    }
    eprint!(
        "\n{}",
        ui::render_card(st, &st.magenta_bold("SESSION DEBRIEF"), &summary_lines, 62)
    );
    res
}

pub(super) fn chat(args: ChatArgs) -> Result<(), String> {
    let st = ui::Style::stderr();
    let out_st = ui::Style::stdout();
    eprint!("{}", ui::banner(st));

    let resolved = resolve_cli_model(
        &args.model,
        args.revision.as_deref(),
        args.offline,
        args.target_quant,
    )?;
    let dir = resolved.model_path.as_path();
    let draft_dir = if args.no_draft {
        None
    } else if let Some(dspec) = &args.draft {
        let rd = resolve_cli_model(dspec, None, args.offline, Some(args.draft_format))?;
        Some(rd.model_path)
    } else {
        resolved.companion_draft.clone()
    };

    let shared_bytes = args.shared_cache_bytes;
    let shared_explicit = args.shared_cache_explicit;
    let expert_bytes = args.expert_cache_bytes;
    let kv_cache = args.kv_cache;
    let max_model_len = args.max_model_len;
    let max_tokens = args.max_tokens;
    let lookahead = if args.no_draft { 0 } else { args.lookahead };
    let lookahead_explicit = args.lookahead_explicit || args.no_draft;
    let draft_format = args.draft_format;
    let draft_format_explicit = args.draft_format_explicit;
    let draft_clip = args.draft_clip;
    let mut thinking = args.thinking;
    let system_prompt = args.system_prompt;
    let target_quant = args.target_quant;
    let act_quant = args.act_quant;
    let model_name = resolved.display_name;
    let spin_label = match &draft_dir {
        Some(p) if !Checkpoint::is_dflash2_dir(p) && (p.is_file() || p.join("mtp.safetensors").is_file()) => {
            let fmt = if draft_format_explicit { draft_format } else { QuantFormat::MxFp8 };
            format!("Loading {model_name} + DSpark ({})...", fmt.name())
        }
        Some(_) => format!("Loading {model_name} + DFlash2 ({})...", draft_format.name()),
        None => format!("Loading {model_name}..."),
    };
    let spinner = ui::Spinner::start(spin_label);

    let init_res: Result<(Checkpoint, ChatFormatter, Option<DFlash2>, QuantFormat, Option<usize>), String> = (|| {
        // SAFETY: local immutable checkpoint directories.
        let mut model = unsafe { Checkpoint::open(dir) }?;
        model.set_target_quant(target_quant);
        model.set_act_quant(act_quant);
        let model_type = model
            .text()
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let (rec_shared, _) = inferrax::server::recommended_cache_budgets(&model);
        let effective_shared = if shared_explicit {
            shared_bytes
        } else {
            rec_shared
        };
        model.set_shared_cache_bytes(effective_shared);
        model.set_expert_cache_bytes(expert_bytes)?;
        model.set_kv_cache(kv_cache);
        if model_type == "mistral_large5" {
            model.preflight_expert_slab()?;
        }
        let _ = model.prewarm_experts();
        let formatter = ChatFormatter::load(dir, &model_type, model.eos_ids().to_vec())?;
        let (draft, eff_draft_fmt) = if let Some(dpath) = &draft_dir {
            if model.is_inkling2_mtp_target() && !Checkpoint::is_dflash2_dir(dpath) {
                let fmt = if draft_format_explicit { draft_format } else { QuantFormat::MxFp8 };
                model.set_mtp_path(dpath, fmt)?;
                (None, fmt)
            } else {
                let fmt = if draft_format_explicit {
                    draft_format
                } else if model.is_inkling2_mtp_target() {
                    QuantFormat::MxFp8
                } else {
                    draft_format
                };
                let mut d = unsafe { DFlash2::open_with_format(dpath, &model, fmt) }?;
                d.set_use_selector(true);
                match draft_clip {
                    None => d.set_throughput_sizing(true, 0),
                    Some(c) => d.set_adaptive_clip(c, 0),
                }
                (Some(d), fmt)
            }
        } else {
            (None, draft_format)
        };

        let effective_len = match max_model_len {
            Some(n) => Some(n),
            None if model_type == "qwen4_moe_text" || model_type == "mistral_large5" => {
                let model_max = model
                    .text()
                    .get("max_position_embeddings")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(32768) as usize;
                Some(32768.min(model_max))
            }
            None => None,
        };
        Ok((model, formatter, draft, eff_draft_fmt, effective_len))
    })();

    let (model, formatter, draft, eff_draft_fmt, effective_len) = match init_res {
        Ok(tuple) => tuple,
        Err(e) => {
            spinner.finish_clear();
            return Err(e);
        }
    };

    let (active_lookahead, sched_res): (usize, Result<Scheduler<'_>, String>) = match &draft {
        Some(df) => {
            let max_d = if lookahead > 0 {
                lookahead.min(df.max_tree_drafts())
            } else {
                df.max_tree_drafts()
            };
            (
                max_d,
                Scheduler::with_options(
                    &model,
                    Some(df),
                    SchedulerOptions {
                        max_sequences: 1,
                        token_budget: 24576,
                        lookahead: max_d,
                        max_model_len: effective_len,
                        prefix_cache_entries: 4,
                    },
                ),
            )
        }
        None => {
            let mut eff_la = if lookahead_explicit {
                lookahead
            } else if lookahead > 0 {
                lookahead
            } else {
                model.default_mtp_lookahead()
            };
            let opts = |la| SchedulerOptions {
                max_sequences: 1,
                token_budget: 24576,
                lookahead: la,
                max_model_len: effective_len,
                prefix_cache_entries: 4,
            };
            let s_res = match Scheduler::with_options(&model, None, opts(eff_la)) {
                Err(error)
                    if !lookahead_explicit
                        && eff_la > 0
                        && error.contains("lookahead requires resident") =>
                {
                    eprintln!("inferrax: speculative decoding unavailable for this checkpoint ({error}); continuing without it");
                    eff_la = 0;
                    Scheduler::with_options(&model, None, opts(0))
                }
                other => other,
            };
            (
                eff_la,
                s_res.map(|mut s| {
                    if eff_la > 0 && !model.has_builtin_mtp() {
                        s.set_draft_tokenizer(formatter.tokenizer());
                    }
                    s
                }),
            )
        }
    };
    let mut sched = match sched_res {
        Ok(s) => s,
        Err(e) => {
            spinner.finish_clear();
            return Err(e);
        }
    };
    spinner.finish_ok(&format!("Ready — {}", st.white_bold(&model_name)));

    let spec_str = if draft.is_some() {
        st.badge_green(&format!("DFLASH2 {}", eff_draft_fmt.name().to_uppercase()))
    } else if active_lookahead > 0 && model.has_builtin_mtp() {
        if model.has_inkling2_mtp() {
            st.badge_green(&format!(
                "DSPARK {} depth={active_lookahead}",
                model.dspark_format().name().to_uppercase()
            ))
        } else {
            st.badge_green(&format!("MTP depth={active_lookahead}"))
        }
    } else if active_lookahead > 0 {
        st.amber(&format!("lookahead={active_lookahead}"))
    } else {
        st.muted("off")
    };
    let card_lines = vec![
        format!(
            "{}  {}   {} {}",
            st.muted("Model:    "),
            st.white_bold(&model_name),
            st.muted("template:"),
            st.indigo(formatter.template_name())
        ),
        format!(
            "{}  {} tok   {} {}   {} {}",
            st.muted("Context:  "),
            st.cyan_bold(&ui::fmt_num(sched.max_model_len())),
            st.muted("thinking:"),
            st.amber(&thinking),
            st.muted("speculate:"),
            spec_str
        ),
        format!(
            "{}  {}",
            st.muted("Commands: "),
            st.cyan("/think <level>  •  /stats  •  /clear  •  /exit")
        ),
    ];
    eprint!(
        "\n{}",
        ui::render_card(st, &st.cyan_bold("Interactive Chat"), &card_lines, 62)
    );

    let mut history: Vec<ChatTurn> = Vec::new();
    if let Some(sys) = system_prompt {
        history.push(ChatTurn {
            role: "system".into(),
            content: sys,
            reasoning: String::new(),
        });
    }

    let stdin = io::stdin();
    let mut stdin_lock = stdin.lock();
    let mut turn_num: u64 = 0;
    let mut turn_tps: Vec<f64> = Vec::new();
    let mut turn_ttft: Vec<f64> = Vec::new();

    loop {
        eprint!(
            "\n{} {} {} ",
            st.magenta_bold(&format!("◢ T{:02}", turn_num + 1)),
            st.amber(&format!("◈{thinking}")),
            st.cyan_bold("❯")
        );
        let _ = io::stderr().flush();
        let mut line = String::new();
        let n = stdin_lock
            .read_line(&mut line)
            .map_err(|e| format!("reading stdin: {e}"))?;
        if n == 0 {
            eprintln!();
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        if let Some(cmd) = input.strip_prefix('/') {
            let mut parts = cmd.split_whitespace();
            match parts.next().unwrap_or("") {
                "exit" | "quit" | "q" => break,
                "clear" | "reset" => {
                    history.retain(|m| m.role == "system");
                    sched.clear_prefix_cache();
                    eprintln!("  {} Conversation cleared.", st.green("✓"));
                }
                "think" => {
                    if let Some(lvl) = parts.next() {
                        let norm = match lvl.to_ascii_lowercase().as_str() {
                            "off" | "none" => Some("off"),
                            "low" | "minimal" => Some("low"),
                            "medium" => Some("medium"),
                            "high" => Some("high"),
                            "xhigh" | "max" => Some("xhigh"),
                            _ => None,
                        };
                        if let Some(canonical) = norm {
                            thinking = canonical.to_owned();
                            eprintln!("  {} Reasoning effort → {}", st.green("✓"), st.amber_bold(&thinking));
                        } else {
                            eprintln!("  {} Expected one of: off, low, medium, high, xhigh", st.amber("!"));
                        }
                    } else {
                        eprintln!("  Current reasoning effort: {}", st.amber_bold(&thinking));
                    }
                }
                "stats" => {
                    let pc = sched.prefix_cache_stats();
                    let ds = sched.draft_stats();
                    let mem = model.memory_stats();
                    let mut stats_lines = Vec::new();
                    if !turn_tps.is_empty() {
                        stats_lines.extend(ui::render_braille_chart(
                            st,
                            &turn_tps,
                            60,
                            4,
                            ui::ChartTheme::CyberVelocity,
                            "tok/s",
                            true,
                        ));
                        let pk = turn_tps.iter().copied().fold(0.0f64, f64::max);
                        let avg = turn_tps.iter().sum::<f64>() / turn_tps.len() as f64;
                        stats_lines.push(format!(
                            "{} {}  {} {}  {} {}",
                            st.muted("AVG"),
                            st.cyan_bold(&format!("{avg:.1} tok/s")),
                            st.muted("PEAK"),
                            st.magenta_bold(&format!("{pk:.1} tok/s")),
                            st.muted("TTFT"),
                            ui::render_sparkline(st, &turn_ttft, 18),
                        ));
                    }
                    let pc_ratio = if pc.hits + pc.misses > 0 {
                        pc.hits as f64 / (pc.hits + pc.misses) as f64
                    } else {
                        0.0
                    };
                    stats_lines.push(format!(
                        "{} {} {} hits / {} misses ({} cached tok)",
                        st.green_bold("PREFIX "),
                        ui::render_hud_bar(st, pc_ratio, 14, ui::BarTheme::Emerald),
                        pc.hits,
                        pc.misses,
                        ui::fmt_num(pc.cached_tokens_read),
                    ));
                    let d_ratio = if ds.verified > 0 {
                        ds.accepted as f64 / ds.verified as f64
                    } else {
                        0.0
                    };
                    stats_lines.push(format!(
                        "{} {} {:.1}% ({}/{})",
                        st.indigo_bold("SPEC   "),
                        ui::render_hud_bar(st, d_ratio, 14, ui::BarTheme::Violet),
                        d_ratio * 100.0,
                        ds.accepted,
                        ds.verified,
                    ));
                    if let Some(e) = model.expert_stats() {
                        let er = if expert_bytes > 0 {
                            e.resident_bytes as f64 / expert_bytes as f64
                        } else {
                            0.0
                        };
                        stats_lines.push(format!(
                            "{} {} {}/{} ({} H / {} M)",
                            st.amber_bold("EXPERTS"),
                            ui::render_hud_bar(st, er, 14, ui::BarTheme::Thermal),
                            ui::fmt_bytes(e.resident_bytes),
                            ui::fmt_bytes(expert_bytes),
                            e.hits,
                            e.misses,
                        ));
                    }
                    stats_lines.push(format!(
                        "{} phys {} (peak {})  •  Metal {}",
                        st.cyan_bold("MEMORY "),
                        st.white_bold(&ui::fmt_bytes(mem.phys_footprint_bytes as usize)),
                        st.magenta(&ui::fmt_bytes(mem.phys_footprint_peak_bytes as usize)),
                        st.cyan(&ui::fmt_bytes(mem.metal_allocated_bytes as usize)),
                    ));
                    eprint!(
                        "\n{}",
                        ui::render_card(st, &st.cyan_bold("NEURAL SESSION TELEMETRY"), &stats_lines, 64)
                    );
                }
                "help" | "h" => {
                    eprintln!(
                        "  {} {}  •  {}  •  {}  •  {}",
                        st.muted("Commands:"),
                        st.cyan("/think off|low|medium|high|xhigh"),
                        st.cyan("/stats"),
                        st.cyan("/clear"),
                        st.cyan("/exit")
                    );
                }
                other => {
                    eprintln!("  {} Unknown command /{other} (try /help)", st.amber("!"));
                }
            }
            continue;
        }

        history.push(ChatTurn {
            role: "user".into(),
            content: input.to_owned(),
            reasoning: String::new(),
        });

        let (prompt_ids, mut stream) = formatter.render(&history, &thinking)?;
        let prompt_len = prompt_ids.len();
        turn_num += 1;
        let req_id = format!("chat-{turn_num}");
        let draft_before = sched.draft_stats();
        let started = Instant::now();
        let cached = sched.submit_with_cache(&req_id, prompt_ids, max_tokens)?;

        let mut ttft: Option<Instant> = None;
        let mut out_tokens = 0usize;
        let mut think_acc = String::new();
        let mut text_acc = String::new();
        let mut in_think = false;
        let mut printed_any_text = false;
        let mut stdout = io::stdout();

        let emit_deltas = |deltas: Vec<ChatDelta>,
                           out: &mut io::Stdout,
                           think_acc: &mut String,
                           text_acc: &mut String,
                           in_think: &mut bool,
                           printed_any_text: &mut bool| {
            for d in deltas {
                match d {
                    ChatDelta::Thinking(s) => {
                        if !*in_think {
                            *in_think = true;
                            let _ = writeln!(out, "\n  {}", out_st.indigo("╭─ thinking"));
                            let _ = write!(out, "  {} ", out_st.indigo("│"));
                        }
                        think_acc.push_str(&s);
                        for (seg_idx, seg) in s.split('\n').enumerate() {
                            if seg_idx > 0 {
                                let _ = write!(out, "\n  {} ", out_st.indigo("│"));
                            }
                            if !seg.is_empty() {
                                let _ = write!(out, "{}", out_st.wrap("2;3;38;5;141", seg));
                            }
                        }
                        let _ = out.flush();
                    }
                    ChatDelta::Text(s) => {
                        if *in_think {
                            *in_think = false;
                            let _ = writeln!(out, "\n  {}\n", out_st.indigo("╰─"));
                        } else if !*printed_any_text {
                            let _ = writeln!(out);
                        }
                        *printed_any_text = true;
                        text_acc.push_str(&s);
                        let _ = write!(out, "{s}");
                        let _ = out.flush();
                    }
                    ChatDelta::ToolCall { name, arguments_json } => {
                        if *in_think {
                            *in_think = false;
                            let _ = writeln!(out, "\n  {}\n", out_st.indigo("╰─"));
                        }
                        let _ = writeln!(
                            out,
                            "\n  {} {} {}",
                            out_st.amber_bold("⚙ tool_call"),
                            out_st.cyan_bold(&name),
                            out_st.muted(&arguments_json)
                        );
                        let _ = out.flush();
                    }
                }
            }
        };

        while !sched.is_empty() {
            for ev in sched.tick()? {
                if let Some(err) = ev.error {
                    history.pop();
                    return Err(err);
                }
                if let Some(tok) = ev.token {
                    if ttft.is_none() {
                        ttft = Some(Instant::now());
                    }
                    out_tokens += 1;
                    if !formatter.is_eos(tok) {
                        let deltas = stream.push_token(&formatter, tok)?;
                        emit_deltas(
                            deltas,
                            &mut stdout,
                            &mut think_acc,
                            &mut text_acc,
                            &mut in_think,
                            &mut printed_any_text,
                        );
                    }
                }
            }
        }
        let tail = stream.finish(&formatter)?;
        emit_deltas(
            tail,
            &mut stdout,
            &mut think_acc,
            &mut text_acc,
            &mut in_think,
            &mut printed_any_text,
        );
        if in_think {
            let _ = writeln!(stdout, "\n  {}", out_st.indigo("╰─"));
        }
        let _ = writeln!(stdout);
        let _ = stdout.flush();

        let ended = Instant::now();
        let draft_after = sched.draft_stats();
        let d_ver = draft_after.verified.saturating_sub(draft_before.verified);
        let d_acc = draft_after.accepted.saturating_sub(draft_before.accepted);

        let ttft_ms = ttft
            .map(|t| (t - started).as_secs_f64() * 1000.0)
            .unwrap_or_else(|| (ended - started).as_secs_f64() * 1000.0);
        let decode_s = ttft
            .map(|t| (ended - t).as_secs_f64())
            .unwrap_or_else(|| (ended - started).as_secs_f64());
        let tok_s = if out_tokens > 1 && decode_s > 0.0 {
            (out_tokens - 1) as f64 / decode_s
        } else if out_tokens > 0 {
            out_tokens as f64 / (ended - started).as_secs_f64().max(1e-6)
        } else {
            0.0
        };

        turn_tps.push(tok_s);
        turn_ttft.push(ttft_ms);

        let mut meta = format!(
            "  {} {}  {}  {} tok  {}  ttft {:.0} ms",
            st.magenta_bold("⚡"),
            st.cyan_bold(&format!("{tok_s:.1} tok/s")),
            st.muted("•"),
            out_tokens,
            st.muted("•"),
            ttft_ms
        );
        if turn_tps.len() > 1 {
            meta.push_str(&format!(
                "  {}  {}",
                st.muted("•"),
                ui::render_sparkline(st, &turn_tps, 14)
            ));
        }
        if d_ver > 0 {
            meta.push_str(&format!(
                "  {}  draft {:.0}% ({}/{})",
                st.muted("•"),
                100.0 * d_acc as f64 / d_ver as f64,
                d_acc,
                d_ver
            ));
        }
        if cached > 0 {
            meta.push_str(&format!(
                "  {}  {}",
                st.muted("•"),
                st.green_bold(&format!("⚡cache HIT {cached}/{prompt_len}"))
            ));
        }
        eprintln!("{meta}");

        history.push(ChatTurn {
            role: "assistant".into(),
            content: text_acc,
            reasoning: think_acc,
        });
    }

    eprintln!("  {}\n", st.muted("Bye!"));
    Ok(())
}
