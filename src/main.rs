mod fixture;
mod generation;

use fixture::{fixture, max_error, reference};
use inferrax::{
    Checkpoint, MetalMoe, Shape,
    cli::{CliCommand, InspectArgs, PackArgs, PushArgs, parse_cli_args},
    hf::{PushOptions, push_to_hub},
    rax::{self, PackOptions, RaxReader, RaxTensorStorage},
    ui,
};
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "Usage: inferrax <command> [options] (run `inferrax --help` for full usage)";
const QWEN3_BLOCK: Shape = Shape {
    width: 2048,
    hidden: 768,
    experts: 128,
    top_k: 8,
};
const SMALL: Shape = Shape {
    width: 320,
    hidden: 288,
    experts: 37,
    top_k: 8,
};

fn benchmark(shape: Shape) -> Result<(), String> {
    const WARMUP: usize = 16;
    const SAMPLES: usize = 200;
    let (weights, mut input) = fixture(shape);
    let mut block = MetalMoe::new(shape, &weights)?;
    // Vary routing without including fixture generation or the oracle in the timer.
    let mut cases = Vec::new();
    for _ in 0..8 {
        cases.push((input.clone(), reference(shape, &weights, &input)));
        input.rotate_left(73);
    }
    drop(weights);

    let mut output = vec![0.0; shape.width as usize];
    let mut times = Vec::with_capacity(SAMPLES);
    let mut worst = 0.0_f32;
    for i in 0..WARMUP + SAMPLES {
        let (input, expected) = &cases[i % cases.len()];
        let start = Instant::now();
        block.forward(input, &mut output)?;
        let elapsed = start.elapsed();
        if i >= WARMUP {
            times.push(elapsed);
        }
        worst = worst.max(max_error(&output, expected)?);
    }
    times.sort_unstable();
    let percentile_us =
        |p: usize| times[(times.len() * p).div_ceil(100) - 1].as_secs_f64() * 1e6;
    let st = ui::Style::stdout();
    if st.tty && st.color {
        let samples_us: Vec<f64> = times.iter().map(|d| d.as_secs_f64() * 1e6).collect();
        let p50 = percentile_us(50);
        let p95 = percentile_us(95);
        let mut lines = vec![
            format!(
                "{}  {}   {} {}×{}  {} {}/{}  {} 4b/g32",
                st.muted("Device: "),
                st.cyan_bold(block.device_name()),
                st.muted("shape:"),
                shape.width,
                shape.hidden,
                st.muted("experts:"),
                shape.top_k,
                shape.experts,
                st.muted("quant:")
            ),
            format!(
                "{}  {}  {} {}  {} {:.3e}",
                st.muted("Latency:"),
                st.green_bold(&format!("p50 {p50:.1} µs")),
                st.amber_bold(&format!("p95 {p95:.1} µs")),
                st.muted(&format!("({SAMPLES} samples)")),
                st.muted("max_err:"),
                worst
            ),
        ];
        lines.extend(ui::render_braille_chart(
            st,
            &samples_us,
            64,
            4,
            ui::ChartTheme::CyberVelocity,
            "us",
            false,
        ));
        print!(
            "\n{}",
            ui::render_card(st, &st.cyan_bold("METAL RESIDENT MOE BENCHMARK"), &lines, 68)
        );
    } else {
        println!("resident_moe_block device=\"{}\"", block.device_name());
        println!(
            "width={} hidden={} experts={} top_k={} bits=4 group=32",
            shape.width, shape.hidden, shape.experts, shape.top_k
        );
        println!(
            "inputs={} warmup={WARMUP} samples={SAMPLES} p50_us={:.3} p95_us={:.3} max_abs_error={worst:.6e}",
            cases.len(),
            percentile_us(50),
            percentile_us(95)
        );
    }
    Ok(())
}

fn inspect(args: InspectArgs) -> Result<(), String> {
    let resolved = generation::resolve_cli_model(
        &args.target,
        args.revision.as_deref(),
        args.offline,
        None,
    )?;
    let path = resolved.model_path.as_path();
    let st = ui::Style::stdout();

    if rax::is_rax_path(path) {
        // SAFETY: CLI requires a completed, immutable .rax file or directory.
        let reader = unsafe { RaxReader::open(path) }?;
        let info = reader.inspect_summary();
        let verify_report = if args.verify {
            Some(reader.verify()?)
        } else {
            None
        };

        if st.color {
            let mut dist_rows: Vec<(String, f64, String)> = info
                .quant_bytes
                .iter()
                .map(|(fmt, &(cnt, bytes))| {
                    let pct = if info.total_file_bytes > 0 {
                        100.0 * bytes as f64 / info.total_file_bytes as f64
                    } else {
                        0.0
                    };
                    (
                        fmt.clone(),
                        bytes as f64,
                        format!(
                            "{} ({pct:4.1}%, {} tensors)",
                            ui::fmt_bytes(bytes as usize),
                            ui::fmt_num(cnt)
                        ),
                    )
                })
                .collect();
            dist_rows.sort_by(|a, b| b.1.total_cmp(&a.1));

            let mut rows = vec![
                format!(
                    "{}  {}",
                    st.muted("Path:    "),
                    st.white_bold(&path.display().to_string())
                ),
                format!(
                    "{}  v{} ({})  •  {} shard(s)  •  {} tensors  •  {}",
                    st.muted("Format:  "),
                    st.cyan_bold(&info.version.to_string()),
                    st.muted(&info.producer),
                    st.white_bold(&info.shard_count.to_string()),
                    st.cyan_bold(&ui::fmt_num(info.tensor_count)),
                    st.magenta_bold(&ui::fmt_bytes(info.total_file_bytes as usize)),
                ),
                format!(
                    "{}  model_type={}  layers={}  width={}  quant={}",
                    st.muted("Arch:    "),
                    st.cyan(&info.architecture.model_type),
                    info.architecture
                        .num_hidden_layers
                        .map_or("?".into(), |n| n.to_string()),
                    info.architecture
                        .hidden_size
                        .map_or("?".into(), |n| n.to_string()),
                    st.amber(
                        info.architecture
                            .default_quant
                            .as_deref()
                            .unwrap_or("native")
                    ),
                ),
            ];
            if !info.asset_names.is_empty() {
                rows.push(format!(
                    "{}  {}",
                    st.muted("Assets:  "),
                    st.green(&info.asset_names.join(", "))
                ));
            }
            if let Some(dm) = &info.draft_meta {
                rows.push(format!(
                    "{}  {} (lookahead={:?})",
                    st.muted("Draft:   "),
                    st.indigo(&dm.kind),
                    dm.lookahead
                ));
            }
            if let Some(vr) = &verify_report {
                rows.push(format!(
                    "{}  {} ({} shards, {} tensors, {} assets, {} verified)",
                    st.muted("SHA-256: "),
                    st.green_bold("VERIFIED OK"),
                    vr.shards_verified,
                    vr.tensors_verified,
                    vr.assets_verified,
                    ui::fmt_bytes(vr.total_bytes_verified as usize),
                ));
            }
            if !dist_rows.is_empty() {
                rows.push(String::new());
                rows.push(st.indigo_bold("◢ RAX QUANTIZATION & TENSOR FOOTPRINT"));
                rows.extend(ui::render_hbar_chart(st, &dist_rows, 22));
            }
            print!(
                "\n{}",
                ui::render_card(
                    st,
                    &st.cyan_bold(&format!("RAX INSPECTOR // {}", resolved.display_name)),
                    &rows,
                    68
                )
            );
        } else {
            println!(
                "format=rax version={} producer={} model_type={} layers={} width={} shards={} tensors={} bytes={} quant={}",
                info.version,
                info.producer,
                info.architecture.model_type,
                info.architecture
                    .num_hidden_layers
                    .map_or("null".into(), |n| n.to_string()),
                info.architecture
                    .hidden_size
                    .map_or("null".into(), |n| n.to_string()),
                info.shard_count,
                info.tensor_count,
                info.total_file_bytes,
                info.architecture
                    .default_quant
                    .as_deref()
                    .unwrap_or("native")
            );
            if !info.asset_names.is_empty() {
                println!("assets={}", info.asset_names.join(","));
            }
            if let Some(vr) = &verify_report {
                println!(
                    "integrity=ok shards={} tensors={} assets={} bytes={}",
                    vr.shards_verified,
                    vr.tensors_verified,
                    vr.assets_verified,
                    vr.total_bytes_verified
                );
            }
        }
        if let Some(filter) = args.filter.as_deref() {
            let mut tensors: Vec<_> = reader
                .tensors()
                .filter(|t| t.name.contains(filter))
                .collect();
            tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
            for t in tensors {
                let kind = match &t.storage {
                    RaxTensorStorage::Raw { dtype } => format!("raw:{dtype}"),
                    RaxTensorStorage::PrepackedQuant {
                        format,
                        group_size,
                        ..
                    } => {
                        if *group_size > 0 {
                            format!("rax:{format}(g{group_size})")
                        } else {
                            format!("rax:{format}")
                        }
                    }
                };
                if st.color {
                    println!(
                        "  {}  {}  {}  {}",
                        st.cyan(&t.name),
                        st.amber(&kind),
                        st.muted(&format!("{:?}", t.shape)),
                        st.dim(&format!("@0x{:x} ({}B)", t.offset, t.byte_len)),
                    );
                } else {
                    println!("{} {kind} {:?} offset={} bytes={}", t.name, t.shape, t.offset, t.byte_len);
                }
            }
        }
        return Ok(());
    }

    // Standard SafeTensors checkpoint inspection (100% backwards-compatible).
    // SAFETY: the CLI requires a completed, immutable checkpoint directory.
    let c = unsafe { Checkpoint::open(path) }?;
    let summary = c.summary();
    if st.color {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("checkpoint");
        let mut by_dtype: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        let mut total_tensors = 0usize;
        let mut total_bytes = 0usize;
        for (_, dtype, shape) in c.tensors() {
            let elems: usize = shape.iter().copied().product::<usize>().max(1);
            let b = elems.saturating_mul(dtype.bitsize()) / 8;
            total_tensors += 1;
            total_bytes = total_bytes.saturating_add(b);
            let e = by_dtype.entry(format!("{dtype:?}")).or_insert((0, 0));
            e.0 += 1;
            e.1 = e.1.saturating_add(b);
        }
        let mut dist_rows: Vec<(String, f64, String)> = by_dtype
            .into_iter()
            .map(|(dt, (cnt, bytes))| {
                let pct = if total_bytes > 0 {
                    100.0 * bytes as f64 / total_bytes as f64
                } else {
                    0.0
                };
                (
                    dt,
                    bytes as f64,
                    format!(
                        "{} ({pct:4.1}%, {} tensors)",
                        ui::fmt_bytes(bytes),
                        ui::fmt_num(cnt)
                    ),
                )
            })
            .collect();
        dist_rows.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut rows = vec![
            format!(
                "{}  {}",
                st.muted("Path:   "),
                st.white_bold(&path.display().to_string())
            ),
            format!("{}  {}", st.muted("Summary:"), st.cyan(&summary)),
            format!(
                "{}  {} tensors  •  {} on disk",
                st.muted("Storage:"),
                st.cyan_bold(&ui::fmt_num(total_tensors)),
                st.magenta_bold(&ui::fmt_bytes(total_bytes)),
            ),
        ];
        if !c.eos_ids().is_empty() {
            rows.push(format!(
                "{}  {}",
                st.muted("EOS IDs:"),
                st.amber(&format!("{:?}", c.eos_ids()))
            ));
        }
        if !dist_rows.is_empty() {
            rows.push(String::new());
            rows.push(st.indigo_bold("◢ TENSOR & QUANTIZATION FOOTPRINT"));
            rows.extend(ui::render_hbar_chart(st, &dist_rows, 22));
        }
        print!(
            "\n{}",
            ui::render_card(
                st,
                &st.cyan_bold(&format!("CHECKPOINT SCANNER // {name}")),
                &rows,
                66
            )
        );
    } else {
        println!("{summary}");
    }
    if let Some(filter) = args.filter.as_deref() {
        let mut tensors: Vec<_> = c
            .tensors()
            .filter(|(name, _, _)| name.contains(filter))
            .collect();
        tensors.sort_unstable_by_key(|(name, _, _)| *name);
        if st.color {
            println!(
                "  {} matching tensors for {:?}:\n",
                st.white_bold(&tensors.len().to_string()),
                filter
            );
            for (name, dtype, shape) in tensors {
                println!(
                    "  {}  {}  {}",
                    st.cyan(name),
                    st.amber(&format!("{dtype:?}")),
                    st.muted(&format!("{shape:?}"))
                );
            }
            println!();
        } else {
            for (name, dtype, shape) in tensors {
                println!("{name} {dtype:?} {shape:?}");
            }
        }
    }
    Ok(())
}

fn pack(args: PackArgs) -> Result<(), String> {
    let st = ui::Style::stderr();
    let started = Instant::now();
    let resolved = generation::resolve_cli_model(
        &args.source,
        args.revision.as_deref(),
        args.offline,
        None,
    )?;

    let opts = PackOptions {
        quant: args.quant,
        quant_lm_head: args.quant_lm_head,
        shard_size_bytes: args.shard_size_bytes,
        ..PackOptions::default()
    };

    let show_prog = st.tty && !ui::is_dumb_term();
    let mut progress = |done: usize, total: usize, name: &str| {
        if show_prog {
            let ratio = done as f64 / total.max(1) as f64;
            let bar = ui::render_hud_bar(st, ratio, 18, ui::BarTheme::Violet);
            let mut err = io::stderr();
            let _ = write!(
                err,
                "\r\x1b[2K  {} {} {done:>4}/{total}  {}",
                st.indigo_bold("PACK"),
                bar,
                st.muted(name),
            );
            let _ = err.flush();
        }
    };

    let report = rax::pack_checkpoint(
        &resolved.model_path,
        &args.out,
        &opts,
        if show_prog { Some(&mut progress) } else { None },
    )?;
    if show_prog {
        eprint!("\r\x1b[2K");
        let _ = io::stderr().flush();
    }

    let elapsed = started.elapsed().as_secs_f64();
    let out_st = ui::Style::stdout();
    if out_st.color {
        let lines = vec![
            format!(
                "{}  {} → {}",
                out_st.muted("Route:   "),
                out_st.white_bold(&resolved.display_name),
                out_st.cyan_bold(&report.output_path.display().to_string())
            ),
            format!(
                "{}  {} ({} shard(s))  •  {} tensors ({} prepacked, {} raw)",
                out_st.muted("Output:  "),
                out_st.magenta_bold(&ui::fmt_bytes(report.total_bytes as usize)),
                report.shard_count,
                report.total_tensors,
                out_st.green_bold(&report.prepacked_tensors.to_string()),
                report.raw_tensors,
            ),
            format!(
                "{}  {}  ({:.2}s)",
                out_st.muted("Quant:   "),
                out_st.amber(args.quant.map_or("native", |q| q.name())),
                elapsed,
            ),
        ];
        print!(
            "\n{}",
            ui::render_card(out_st, &out_st.green_bold("RAX PACK COMPLETE"), &lines, 66)
        );
    } else {
        println!(
            "packed path={} shards={} tensors={} prepacked={} raw={} bytes={} elapsed_s={:.2}",
            report.output_path.display(),
            report.shard_count,
            report.total_tensors,
            report.prepacked_tensors,
            report.raw_tensors,
            report.total_bytes,
            elapsed
        );
    }

    if let Some(repo_id) = args.push_repo {
        let push_args = PushArgs {
            source: report.output_path,
            repo_id,
            private: args.private,
            quant: None, // Already packed above!
            quant_lm_head: false,
            shard_size_bytes: None,
            message: args.message,
            revision: "main".into(),
        };
        push(push_args)?;
    }
    Ok(())
}

fn push(args: PushArgs) -> Result<(), String> {
    let mut opts = PushOptions::new(&args.repo_id);
    opts.revision = args.revision;
    opts.private = args.private;
    opts.quant = args.quant;
    opts.quant_lm_head = args.quant_lm_head;
    opts.shard_size_bytes = args.shard_size_bytes;
    if let Some(msg) = args.message {
        opts.commit_message = msg;
    }

    let report = push_to_hub(&args.source, &opts)?;
    let st = ui::Style::stdout();
    if st.color {
        let mut lines = vec![
            format!(
                "{}  {} ({})",
                st.muted("Repo:    "),
                st.cyan_bold(&report.repo_id),
                st.muted(&report.revision)
            ),
            format!(
                "{}  {} files ({} LFS, {} inline)  •  {}",
                st.muted("Payload: "),
                st.white_bold(&report.files_uploaded.to_string()),
                report.lfs_files,
                report.regular_files,
                st.magenta_bold(&ui::fmt_bytes(report.total_bytes as usize)),
            ),
        ];
        if let Some(oid) = &report.commit_oid {
            lines.push(format!("{}  {}", st.muted("Commit:  "), st.green(oid)));
        }
        if let Some(url) = &report.commit_url {
            lines.push(format!("{}  {}", st.muted("URL:     "), st.white_bold(url)));
        }
        print!(
            "\n{}",
            ui::render_card(st, &st.green_bold("HF HUB PUSH COMPLETE"), &lines, 66)
        );
    } else {
        println!(
            "pushed repo={} revision={} files={} lfs={} regular={} bytes={} commit={}",
            report.repo_id,
            report.revision,
            report.files_uploaded,
            report.lfs_files,
            report.regular_files,
            report.total_bytes,
            report.commit_oid.as_deref().unwrap_or("none")
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let raw_os: Vec<_> = std::env::args_os().skip(1).collect();
    if raw_os.is_empty() {
        ui::print_help(true);
        return ExitCode::from(2);
    }
    let args: Vec<String> = match raw_os
        .into_iter()
        .map(|s| s.into_string().map_err(|_| "expected UTF-8 CLI argument".to_owned()))
        .collect()
    {
        Ok(v) => v,
        Err(e) => {
            ui::print_error(&e);
            return ExitCode::from(2);
        }
    };

    let cmd = match parse_cli_args(&args) {
        Ok(c) => c,
        Err(err) => {
            if err == USAGE {
                ui::print_help(true);
            } else {
                ui::print_error(&err);
            }
            return ExitCode::from(2);
        }
    };

    let result = match cmd {
        CliCommand::Help(None) => {
            ui::print_help(false);
            return ExitCode::SUCCESS;
        }
        CliCommand::Help(Some(sub)) => {
            if let Err(err) = ui::print_subcommand_help(&sub) {
                ui::print_error(&err);
                return ExitCode::from(2);
            }
            return ExitCode::SUCCESS;
        }
        CliCommand::Version => {
            let st = ui::Style::stdout();
            println!(
                "{} {} {}",
                st.cyan_bold("inferrax"),
                st.white_bold(ui::VERSION),
                st.muted("(Apple Silicon Metal)")
            );
            return ExitCode::SUCCESS;
        }
        CliCommand::Bench { small } => benchmark(if small { SMALL } else { QWEN3_BLOCK }),
        CliCommand::Inspect(inspect_args) => inspect(inspect_args),
        CliCommand::Serve(serve_args) => generation::serve(serve_args),
        CliCommand::Chat(chat_args) => generation::chat(chat_args),
        CliCommand::Pack(pack_args) => pack(pack_args),
        CliCommand::Push(push_args) => push(push_args),
        CliCommand::LegacyGeneration { cmd, model, rest } => generation::run(&cmd, &model, &rest),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if error == USAGE {
                ui::print_help(true);
                return ExitCode::from(2);
            }
            ui::print_error(&error);
            ExitCode::FAILURE
        }
    }
}
