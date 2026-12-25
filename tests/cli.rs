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
        &["help", "launch"],
        &["help", "chat"],
        &["help", "pack"],
        &["help", "convert"],
        &["help", "push"],
        &["help", "inspect"],
        &["serve", "--help"],
        &["launch", "--help"],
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

#[test]
fn cli_serve_launcher_spawns_xerxes_against_live_rax_server() {
    let dir = std::env::temp_dir().join(format!("inferrax-cli-launch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();

    // Minimal valid qwen3_next checkpoint so `Server::start` boots cleanly.
    let hidden = 64usize;
    let vocab = 64usize;
    std::fs::write(
        src.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3_next","num_hidden_layers":1,"hidden_size":{hidden},"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":2,"vocab_size":{vocab},"max_position_embeddings":64,"layer_types":["linear_attention"],"tie_word_embeddings":false,"rms_norm_eps":1e-6}}"#
        ),
    )
    .unwrap();
    let mut tok_vocab = String::from("{");
    for i in 0..vocab {
        if i > 0 {
            tok_vocab.push(',');
        }
        tok_vocab.push_str(&format!("\"t{i}\":{i}"));
    }
    tok_vocab.push('}');
    std::fs::write(
        src.join("tokenizer.json"),
        format!(
            r#"{{"version":"1.0","model":{{"type":"WordLevel","vocab":{tok_vocab},"unk_token":"t0"}},"pre_tokenizer":{{"type":"Whitespace"}}}}"#
        ),
    )
    .unwrap();

    // Build minimal SafeTensors payload matching qwen3_next layer 0.
    let specs: Vec<(&str, Vec<usize>, f32)> = vec![
        ("model.embed_tokens.weight", vec![vocab, hidden], 0.01),
        ("model.layers.0.input_layernorm.weight", vec![hidden], 1.0),
        ("model.layers.0.post_attention_layernorm.weight", vec![hidden], 1.0),
        ("model.layers.0.linear_attn.in_proj_qkvz.weight", vec![256, hidden], 0.01),
        ("model.layers.0.linear_attn.in_proj_ba.weight", vec![4, hidden], 0.01),
        ("model.layers.0.linear_attn.conv1d.weight", vec![192, 1, 2], 0.01),
        ("model.layers.0.linear_attn.A_log", vec![2], 0.0),
        ("model.layers.0.linear_attn.dt_bias", vec![2], 0.0),
        ("model.layers.0.linear_attn.norm.weight", vec![32], 1.0),
        ("model.layers.0.linear_attn.out_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.gate_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.up_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.down_proj.weight", vec![hidden, hidden], 0.01),
        ("model.norm.weight", vec![hidden], 1.0),
        ("lm_head.weight", vec![vocab, hidden], 0.01),
    ];
    let mut data = Vec::new();
    let mut header_entries = Vec::new();
    for (name, shape, val) in &specs {
        let count: usize = shape.iter().product();
        let start = data.len();
        for _ in 0..count {
            data.extend_from_slice(&val.to_le_bytes());
        }
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    let mut hdr = format!("{{{}}}", header_entries.join(","));
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut st = (hdr.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(hdr.as_bytes());
    st.extend_from_slice(&data);
    std::fs::write(src.join("model.safetensors"), st).unwrap();

    // Pack to standalone `.rax`, then launch `inferrax serve --model <rax> --harness xerxes`
    // with an isolated XERXES_HOME and stub executable.
    let rax_file = dir.join("tiny.rax");
    let pack = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["pack", src.to_str().unwrap(), "--out", rax_file.to_str().unwrap(), "--quant", "mxfp4"])
        .output()
        .unwrap();
    assert!(pack.status.success(), "pack failed: {pack:?}");

    let xerxes_home = dir.join("xerxes-home");
    let captured = dir.join("captured.txt");
    let stub = dir.join("stub-xerxes.sh");
    std::fs::write(
        &stub,
        format!(
            "#!/bin/sh\nset -e\n\
             printf 'BASE=%s\\nMODEL=%s\\nARGS=%s\\n' \"$XERXES_BASE_URL\" \"$XERXES_MODEL\" \"$*\" > \"{}\"\n\
             test -f \"$XERXES_HOME/profiles.json\"\n",
            captured.display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let run = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .env("XERXES_HOME", &xerxes_home)
        .env("INFERRAX_HARNESS_BIN", &stub)
        .args([
            "serve",
            "--model",
            rax_file.to_str().unwrap(),
            "--harness",
            "xerxes",
            "--port",
            "0",
            "--max-model-len",
            "64",
            "--cc",
            "2",
            "--",
            "--resume",
            "check",
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "launcher serve failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("Launching xerxes"), "stderr={stderr}");
    assert!(stderr.contains("SESSION DEBRIEF"), "stderr={stderr}");

    let cap = std::fs::read_to_string(&captured).unwrap();
    assert!(cap.contains("BASE=http://127.0.0.1:"), "cap={cap}");
    assert!(cap.contains("/v1\n"), "cap={cap}");
    assert!(cap.contains("ARGS=--resume check"), "cap={cap}");

    let profiles = std::fs::read_to_string(xerxes_home.join("profiles.json")).unwrap();
    assert!(profiles.contains("\"active\": \"inferrax\""), "profiles={profiles}");
    assert!(profiles.contains("\"context_limit\": 64"), "profiles={profiles}");

    let _ = std::fs::remove_dir_all(&dir);
}
