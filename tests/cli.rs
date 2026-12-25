use std::process::Command;

#[test]
fn times_a_verified_block_not_tokens() {
    let result = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["bench", "--small"])
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    let text = String::from_utf8(result.stdout).unwrap();
    let field = |key: &str| -> f64 {
        text.split_whitespace()
            .find_map(|part| part.strip_prefix(key))
            .unwrap_or_else(|| panic!("missing {key} in {text}"))
            .parse()
            .unwrap()
    };
    assert!(text.contains("device="));
    assert!(text.contains("resident_moe_block"));
    assert_eq!(field("width="), 320.0);
    assert_eq!(field("top_k="), 8.0);
    assert!(field("warmup=") > 0.0 && field("samples=") >= 20.0);
    assert!(field("p50_us=") > 0.0);
    assert!(field("p95_us=") >= field("p50_us="));
    assert!((0.0..0.001).contains(&field("max_abs_error=")));
    assert!(!text.contains("tokens/s"));
}

#[test]
fn refuses_unknown_benchmark_options() {
    let result = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["bench", "--unknown"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Usage:"));
}

#[test]
fn help_and_version_commands_succeed_cleanly() {
    for args in [
        &["--help"][..],
        &["-h"],
        &["help"],
        &["help", "serve"],
        &["help", "chat"],
        &["help", "pack"],
        &["help", "convert"],
        &["help", "push"],
        &["help", "inspect"],
        &["serve", "--help"],
        &["chat", "--help"],
        &["pack", "--help"],
        &["push", "--help"],
        &["inspect", "--help"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "args={args:?} out={out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("Usage:"), "args={args:?} stdout={text}");
    }
    let ver = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8(ver.stdout).unwrap().contains("inferrax"));
}

#[test]
fn cli_pack_and_inspect_verify_roundtrip() {
    let dir = std::env::temp_dir().join(format!("inferrax-cli-rax-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        src.join("config.json"),
        r#"{"model_type":"test","num_hidden_layers":1,"hidden_size":64}"#,
    )
    .unwrap();
    // Minimal SafeTensors file with one 64x64 F32 matrix.
    let vals: Vec<u8> = (0..64 * 64)
        .flat_map(|i| ((i as f32) * 0.001).to_le_bytes())
        .collect();
    let mut hdr = format!(
        r#"{{"proj.weight":{{"dtype":"F32","shape":[64,64],"data_offsets":[0,{}]}}}}"#,
        vals.len()
    );
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&vals);
    std::fs::write(src.join("model.safetensors"), st_bytes).unwrap();

    let out_rax = dir.join("packed.rax");
    let pack_out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["pack", src.to_str().unwrap(), "--out", out_rax.to_str().unwrap(), "--quant", "mxfp4"])
        .output()
        .unwrap();
    assert!(pack_out.status.success(), "pack failed: {pack_out:?}");
    let pack_stdout = String::from_utf8_lossy(&pack_out.stdout);
    assert!(pack_stdout.contains("packed path="), "stdout={pack_stdout}");

    let insp_out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["inspect", out_rax.to_str().unwrap(), "proj", "--verify"])
        .output()
        .unwrap();
    assert!(insp_out.status.success(), "inspect failed: {insp_out:?}");
    let insp_stdout = String::from_utf8_lossy(&insp_out.stdout);
    assert!(insp_stdout.contains("format=rax"), "stdout={insp_stdout}");
    assert!(insp_stdout.contains("integrity=ok"), "stdout={insp_stdout}");
    assert!(insp_stdout.contains("proj.weight"), "stdout={insp_stdout}");

    // Unauthenticated push must fail fast with an actionable HF_TOKEN message.
    let push_out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env("HF_HOME", dir.join("empty-hf-home"))
        .env("HOME", dir.join("empty-home"))
        .args(["push", out_rax.to_str().unwrap(), "org/test-rax"])
        .output()
        .unwrap();
    assert!(!push_out.status.success());
    let push_stderr = String::from_utf8_lossy(&push_out.stderr);
    assert!(
        push_stderr.contains("HF_TOKEN"),
        "expected actionable HF_TOKEN auth error, got: {push_stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
