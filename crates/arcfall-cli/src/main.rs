mod chat_format;
mod gpu;
mod image;
mod lane_prefix_cache;
mod qwen4_chat;
mod qwen4_server;
mod request_log;
mod settings;

use arcfall_backend_hip::{HipBackend, HipRuntime};
use arcfall_core::{ModelArch, ModelSpec, ResidualKind};
use arcfall_io::gguf::GgufSet;
use arcfall_io::tokenizer::{BpeTokenizer, Utf8Stream};
use arcfall_qwen4::{GenericDenseEngine, GenericEngineConfig};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const USAGE: &str = "\
ArcFall — High-Throughput AMD RDNA 4 Serving Engine

Usage:
  arcfall start [--port 8000] [--host 127.0.0.1] [--model <dir>]         Start OpenAI-compatible API server
  arcfall status [--port 8000]                                           Check live server health & model
  arcfall pack <model-dir> [--force]                                     Pack Safetensors MoE weights (.stide)
  arcfall import-gguf <gguf-path> <out-dir> [--base-dir <dir>] [--force] Convert GGUF to ArcFall Safetensors + .stide

Zero config files needed: `arcfall start` automatically probes GPU VRAM & System RAM to configure optimal budgets.";

fn set_default(key: &str, val: &str) {
    if std::env::var_os(key).is_none() {
        std::env::set_var(key, val);
    }
}

/// Scans standard `models/` roots for any valid model directory containing `config.json`,
/// preferring directories that already have a packed `.stide` or `model.safetensors`.
fn auto_detect_model_dir() -> Option<PathBuf> {
    let mut roots = vec![
        PathBuf::from("models"),
        PathBuf::from("../models"),
        PathBuf::from("../SmallTide/models"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for ancestor in dir.ancestors().take(4) {
                roots.push(ancestor.join("models"));
                roots.push(ancestor.join("SmallTide/models"));
            }
        }
    }
    let mut fallback: Option<PathBuf> = None;
    for root in roots {
        let Ok(rd) = std::fs::read_dir(&root) else { continue };
        let mut dirs: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && p.join("config.json").exists())
            .collect();
        dirs.sort();
        for d in dirs {
            if d.join("experts_nvfp4.stide").exists() || d.join("experts_fp8.stide").exists() {
                return Some(d);
            }
            if fallback.is_none() {
                fallback = Some(d);
            }
        }
    }
    fallback
}

/// Queries total physical System RAM in MiB via OS API (no external crates).
fn detect_system_ram_mb() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut ms = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 && ms.ull_total_phys > 0 {
            return ms.ull_total_phys / (1024 * 1024);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = std::fs::read_to_string("/proc/meminfo") {
            for line in raw.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return kb / 1024;
                        }
                    }
                }
            }
        }
    }
    32768 // safe fallback
}

/// Probes GPU VRAM in MiB via ROCm HIP (`hipMemGetInfo`) without loading kernels.
fn detect_gpu_vram_mb() -> u64 {
    if let Ok(rt) = HipRuntime::load() {
        if let Ok(dev) = rt.select_device() {
            if let Ok(rep) = rt.probe_device(dev) {
                if rep.total_vram_bytes > 0 {
                    return (rep.total_vram_bytes as u64) / (1024 * 1024);
                }
            }
        }
    }
    16384 // safe fallback
}

/// Dynamically computes optimal VRAM, System RAM, Pinned RAM, and KV budgets from the
/// host's actual GPU VRAM and physical RAM (any RDNA 4 card + any RAM size).
fn apply_hardware_defaults(model_dir_override: Option<&Path>) {
    if let Some(dir) = model_dir_override {
        std::env::set_var("ARCFALL_MODEL_DIR", dir);
    } else if std::env::var_os("ARCFALL_MODEL_DIR").is_none() {
        if let Some(dir) = auto_detect_model_dir() {
            std::env::set_var("ARCFALL_MODEL_DIR", &dir);
        }
    }

    let vram_mb = detect_gpu_vram_mb();
    let ram_mb = detect_system_ram_mb();

    // Dynamic max_seq scaled to GPU VRAM
    let max_seq: u64 = if vram_mb >= 15000 {
        212992
    } else if vram_mb >= 11000 {
        131072
    } else {
        32768
    };

    // Dynamic expert VRAM budget: reserve ~9.8 GiB for dense + 200K KV + MTP + scratch on >=16 GB cards
    let expert_vram_mb: u64 = if vram_mb >= 15000 && vram_mb <= 17000 {
        6300
    } else if vram_mb > 17000 {
        vram_mb.saturating_sub(9800)
    } else {
        ((vram_mb * 38) / 100).max(2048)
    };

    // Dynamic System RAM expert cache (~44% of physical RAM)
    let expert_ram_mb: u64 = ((ram_mb * 44) / 100).clamp(4096, 65536);

    // Dynamic pinned RAM: Windows WDDM hard-caps pinned allocations at ~7168 MiB on 32 GB hosts
    let expert_ram_pinned_mb: u64 = if cfg!(windows) {
        ((ram_mb * 22) / 100).clamp(1024, 7168)
    } else {
        ((ram_mb * 40) / 100).clamp(2048, 32768)
    };

    eprintln!(
        "[arcfall] Hardware probe: GPU VRAM={} MiB, System RAM={} MiB -> expert_vram={} MiB, expert_ram={} MiB, pinned={} MiB, max_seq={}",
        vram_mb, ram_mb, expert_vram_mb, expert_ram_mb, expert_ram_pinned_mb, max_seq
    );

    set_default("ARCFALL_DRAFTER", "mtp");
    set_default("ARCFALL_MTP_K", "2");
    set_default("ARCFALL_MTP_MIN_P", "0.0");
    set_default("ARCFALL_MAX_SEQ", &max_seq.to_string());
    set_default("ARCFALL_KV_INITIAL_TOKENS", &max_seq.to_string());
    set_default("ARCFALL_MAX_TOKENS", &max_seq.to_string());
    set_default("ARCFALL_LANES", "1");
    set_default("ARCFALL_PREFILL_CHUNK", "3072");
    set_default("ARCFALL_VISION", "0");
    set_default("ARCFALL_PREFIX_CACHE", "1");
    set_default("ARCFALL_PREFIX_CACHE_MIB", "256");
    set_default("ARCFALL_PREFIX_CACHE_CONVS", "2");
    set_default("ARCFALL_QWEN4_DENSE", "fp8");
    set_default("ARCFALL_QWEN4_LM_HEAD", "q4");
    set_default("ARCFALL_EXPERT_VRAM_MB", &expert_vram_mb.to_string());
    set_default("ARCFALL_EXPERT_RAM_MB", &expert_ram_mb.to_string());
    set_default("ARCFALL_EXPERT_RAM_PINNED_MB", &expert_ram_pinned_mb.to_string());
    set_default("ARCFALL_RESCUE_RING_SLOTS", "64");
    set_default("ARCFALL_PREFILL_MISS_CAP", "52");
    set_default("ARCFALL_PREFILL_SUM_THRESHOLD", "1.5");
    set_default("ARCFALL_DECODE_SKIP_D2H", "0");
    set_default("ARCFALL_NON_D2H_VRAM_BOOST", "1.0");
    set_default("ARCFALL_DECODE_PINNED_THRESHOLD", "0.10");
    set_default("ARCFALL_DECODE_ROW_DECAY", "0.72");
    set_default("ARCFALL_PLE_RAM_MB", "512");
    set_default("ARCFALL_RESCUE_MODE", "threshold");
    set_default("ARCFALL_RESCUE_THRESHOLD", "0.14");
    set_default("ARCFALL_RESCUE_MUST_THRESHOLD", "0.25");
    set_default("ARCFALL_RESCUE_BUDGET", "120");
    set_default("ARCFALL_PERIODIC_REBALANCE_SWAPS", "96");
    set_default("ARCFALL_REBALANCE_INTERVAL", "8");
    set_default("ARCFALL_HOST", "127.0.0.1");
    set_default("ARCFALL_PORT", "8000");
}

fn extract_model_arg(args: &[String]) -> Option<PathBuf> {
    let mut i = 0;
    while i < args.len() {
        if (args[i] == "--model" || args[i] == "--model-dir") && i + 1 < args.len() {
            return Some(PathBuf::from(&args[i + 1]));
        }
        i += 1;
    }
    None
}

fn check_status(args: &[String]) {
    let mut host = std::env::var("ARCFALL_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut port = std::env::var("ARCFALL_PORT").unwrap_or_else(|_| "8000".to_string());
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => { host = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].clone(); i += 2; }
            _ => i += 1,
        }
    }
    let addr = format!("{host}:{port}");
    match std::net::TcpStream::connect(&addr) {
        Ok(mut s) => {
            use std::io::{Read, Write};
            let _ = s.write_all(format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes());
            let mut resp = String::new();
            let _ = s.read_to_string(&mut resp);
            let body = resp.split("\r\n\r\n").nth(1).unwrap_or(resp.trim());
            println!("ArcFall server is RUNNING at http://{addr}  ({body})");
        }
        Err(_) => {
            println!("ArcFall server is NOT running at http://{addr}");
            std::process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None | Some("help" | "--help" | "-h") => println!("{USAGE}"),
        Some("start" | "serve") => {
            settings::load_dotenv(None);
            let cli_model = extract_model_arg(&args[2..]);
            apply_hardware_defaults(cli_model.as_deref());
            let model_dir = PathBuf::from(
                std::env::var("ARCFALL_MODEL_DIR").unwrap_or_else(|_| fail("no model directory found; pass --model <dir>")),
            );
            let spec = ModelSpec::from_model_dir(&model_dir)
                .unwrap_or_else(|e| fail(&format!("parse ModelSpec: {e}")));
            match spec.residual {
                ResidualKind::HyperConnection { .. } => qwen4_server::run_qwen4_serve(&args[2..]),
                ResidualKind::Standard { .. } => run_generic_serve(&args[2..]),
            }
        }
        Some("status") => check_status(&args[2..]),
        Some("pack" | "pack-qwen4") if (3..=4).contains(&args.len()) => {
            let model_dir = Path::new(&args[2]);
            let force = match args.get(3).map(String::as_str) {
                None => false,
                Some("--force") => true,
                _ => fail(USAGE),
            };
            let arch = ModelArch::detect_from_dir(model_dir)
                .unwrap_or_else(|e| fail(&format!("detect model architecture: {e}")));
            match arch {
                ModelArch::Qwen4Moe => qwen4_server::run_qwen4_pack(model_dir, force),
                ModelArch::Unsupported(name) => fail(&format!(
                    "pack for architecture '{name}' is not yet implemented (currently supported: qwen4_moe)"
                )),
            }
        }
        Some("import-gguf") if args.len() >= 4 => {
            let gguf_path = Path::new(&args[2]);
            let out_dir = Path::new(&args[3]);
            let mut base_dir: Option<PathBuf> = None;
            let mut force = false;
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--base-dir" if i + 1 < args.len() => {
                        base_dir = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--force" => {
                        force = true;
                        i += 1;
                    }
                    _ => fail(USAGE),
                }
            }
            let gguf = GgufSet::open(gguf_path)
                .unwrap_or_else(|e| fail(&format!("open GGUF {}: {e}", gguf_path.display())));
            let arch = ModelArch::from_gguf_arch(gguf.kv_str("general.architecture").unwrap_or("unknown"));
            drop(gguf);
            match arch {
                ModelArch::Qwen4Moe => {
                    qwen4_server::run_qwen4_import_gguf(gguf_path, out_dir, base_dir.as_deref(), force)
                }
                ModelArch::Unsupported(name) => fail(&format!(
                    "GGUF architecture '{name}' is not yet implemented in ArcFall (currently supported: qwen4exp / qwen4_moe)"
                )),
            }
        }
        _ => fail(USAGE),
    }
}

pub fn fail(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(2);
}

fn auto_detect_dflash2(model_dir: &Path) -> Option<PathBuf> {
    if std::env::var("ARCFALL_DFLASH2").as_deref() == Ok("0") {
        return None;
    }
    if let Ok(p) = std::env::var("ARCFALL_DFLASH2_DIR") {
        let pb = PathBuf::from(p);
        if pb.join("model.safetensors").exists() {
            return Some(pb);
        }
    }
    if let (Some(parent), Some(stem)) = (model_dir.parent(), model_dir.file_name().and_then(|s| s.to_str())) {
        let base = stem.trim_end_matches("-NVFP4").trim_end_matches("-BF16");
        let cand = parent.join(format!("{base}-DFlash2"));
        if cand.join("model.safetensors").exists() {
            return Some(cand);
        }
    }
    None
}

fn format_generic_chat(arch: &str, messages: &[Value]) -> String {
    let mut s = String::new();
    let is_muse = arch.starts_with("muse_glimmer");
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
        if is_muse {
            s.push_str("<|header_start|>");
            s.push_str(role);
            s.push_str("<|header_end|>\n\n");
            s.push_str(content);
            s.push_str("<|eot|>");
        } else {
            s.push_str("<|im_start|>");
            s.push_str(role);
            s.push('\n');
            s.push_str(content);
            s.push_str("<|im_end|>\n");
        }
    }
    if is_muse {
        s.push_str("<|header_start|>assistant<|header_end|>\n\n");
    } else {
        s.push_str("<|im_start|>assistant\n");
    }
    s
}

fn run_generic_serve(args: &[String]) {
    let mut model_dir = std::env::var("ARCFALL_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| fail("no model directory found; pass --model <dir>"));
    let mut host = std::env::var("ARCFALL_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut port: u16 = std::env::var("ARCFALL_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(8000);
    let mut dflash2_override: Option<PathBuf> = None;
    let mut disable_dflash2 = false;
    let mut bench_mode = false;
    let mut bench_prompt_len: usize = 0;
    let mut bench_max_tokens: usize = 128;
    let mut max_seq: usize = 16_384;
    let mut chunk: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "--model-dir" if i + 1 < args.len() => { model_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--host" if i + 1 < args.len() => { host = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap_or(8000); i += 2; }
            "--dflash2" if i + 1 < args.len() => { dflash2_override = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--no-dflash2" => { disable_dflash2 = true; i += 1; }
            "--max-seq" if i + 1 < args.len() => { max_seq = args[i + 1].parse().unwrap_or(16_384); i += 2; }
            "--chunk" if i + 1 < args.len() => { chunk = Some(args[i + 1].parse().unwrap_or(256)); i += 2; }
            "--bench" => { bench_mode = true; i += 1; }
            "--bench-prompt-len" if i + 1 < args.len() => { bench_prompt_len = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--bench-max-tokens" if i + 1 < args.len() => { bench_max_tokens = args[i + 1].parse().unwrap_or(128); i += 2; }
            _ => i += 1,
        }
    }

    let dflash2_dir = if disable_dflash2 {
        None
    } else {
        dflash2_override.or_else(|| auto_detect_dflash2(&model_dir))
    };

    let tokenizer = BpeTokenizer::from_file(&model_dir.join("tokenizer.json"))
        .unwrap_or_else(|e| fail(&format!("load tokenizer: {e}")));

    set_default("ARCFALL_HIP_GRAPH", "1");
    let backend = Arc::new(HipBackend::new_auto().unwrap_or_else(|e| fail(&format!("init HIP: {e}"))));
    let mut ecfg = GenericEngineConfig::new(&model_dir);
    let eff_chunk = chunk.unwrap_or(if dflash2_dir.is_some() { 256 } else { 512 });
    ecfg.dflash2_dir = dflash2_dir;
    ecfg.max_seq = max_seq;
    ecfg.prefill_chunk = eff_chunk;

    let mut engine = GenericDenseEngine::load(backend, ecfg)
        .unwrap_or_else(|e| fail(&format!("load GenericDenseEngine: {e}")));

    let mut stop_tokens = engine.spec.stop_token_ids.clone();
    for s in ["<|eot|>", "<|im_end|>", "<|end_of_text|>"] {
        if let Some(id) = tokenizer.token_id(s) {
            if !stop_tokens.contains(&id) {
                stop_tokens.push(id);
            }
        }
    }

    if bench_mode {
        let ids = if bench_prompt_len == 0 {
            let prompt = format_generic_chat(&engine.spec.arch_name, &[json!({
                "role": "user",
                "content": "Explain in 3 concise bullet points how AMD RDNA 4 WMMA tensor cores accelerate 4-bit LLM inference."
            })]);
            tokenizer.encode(&prompt)
        } else {
            let unit = "The AMD Radeon RX 9070 XT utilizes RDNA 4 WMMA tensor cores for high-throughput FP8 and NVFP4 inference. ";
            let mut body = String::with_capacity(bench_prompt_len * 5);
            while body.len() < bench_prompt_len * 5 {
                body.push_str(unit);
            }
            let suffix = "\nSummarize the key hardware features in 3 bullet points.";
            let full = format_generic_chat(&engine.spec.arch_name, &[json!({
                "role": "user",
                "content": format!("{body}{suffix}")
            })]);
            let mut all_ids = tokenizer.encode(&full);
            if all_ids.len() > bench_prompt_len {
                // Trim from the middle so both user header and trailing assistant header stay intact!
                let tail_keep = 64.min(bench_prompt_len / 2);
                let head_keep = bench_prompt_len - tail_keep;
                let tail = all_ids[all_ids.len() - tail_keep..].to_vec();
                all_ids.truncate(head_keep);
                all_ids.extend_from_slice(&tail);
            }
            all_ids
        };
        let mut utf8 = Utf8Stream::default();
        let mut text = String::new();
        let (_out, st) = engine
            .generate(&ids, bench_max_tokens, 0.0, 1.0, 0, 42, &stop_tokens, |tok| {
                let s = utf8.push(tokenizer.token_bytes(tok));
                text.push_str(&s);
            })
            .unwrap_or_else(|e| fail(&format!("bench generate: {e}")));
        println!("=== ArcFall GenericEngine Benchmark ({}) ===", engine.spec.arch_name);
        println!("prompt_tokens   : {}", st.prompt_tokens);
        println!("generated_tokens: {}", st.generated_tokens);
        println!("prefill         : {:.1} ms  ({:.1} tok/s)", st.prefill_ms, st.prefill_tps);
        println!("decode          : {:.1} ms  ({:.2} tok/s)", st.decode_ms, st.decode_tps);
        if st.spec_steps > 0 {
            println!(
                "dflash2         : steps={} avg_accept={:.2} draft_ms={:.2} verify_ms={:.2}",
                st.spec_steps,
                st.spec_avg_accept,
                st.draft_ms_total / (st.spec_steps as f64),
                st.verify_ms_total / (st.spec_steps as f64),
            );
        }
        println!("--- output ---\n{}", text.trim());
        return;
    }

    let arch_name = engine.spec.arch_name.clone();
    let engine = Arc::new(Mutex::new(engine));
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| fail(&format!("bind {addr}: {e}")));
    eprintln!("[arcfall-generic] Listening on http://{addr} (arch={arch_name})");

    const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";

    for stream in listener.incoming().flatten() {
        let mut reader = BufReader::new(stream);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).is_err() { continue; }
        let mut content_len = 0usize;
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h).is_err() || h.trim().is_empty() { break; }
            if let Some((k, v)) = h.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body_buf = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body_buf).is_err() { continue; }
        let mut sock = reader.into_inner();
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("GET");
        let path = parts.next().unwrap_or("/");
        if method.eq_ignore_ascii_case("OPTIONS") {
            let _ = write!(sock, "HTTP/1.1 204 No Content\r\n{CORS}Content-Length: 0\r\nConnection: close\r\n\r\n");
            let _ = sock.flush();
            continue;
        }
        if path == "/health" {
            let b = r#"{"status":"ok"}"#;
            let _ = write!(sock, "HTTP/1.1 200 OK\r\n{CORS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", b.len(), b);
        } else if path == "/v1/models" {
            let b = json!({"object":"list","data":[{"id":arch_name,"object":"model"}]}).to_string();
            let _ = write!(sock, "HTTP/1.1 200 OK\r\n{CORS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", b.len(), b);
        } else if path == "/v1/chat/completions" {
            let req: Value = serde_json::from_slice(&body_buf).unwrap_or(json!({}));
            let msgs = req.get("messages").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            let max_tokens = req
                .get("max_completion_tokens")
                .or_else(|| req.get("max_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(256) as usize;
            let temp = req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let top_p = req.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32;
            let top_k = req.get("top_k").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let created = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let prompt = format_generic_chat(&arch_name, &msgs);
            let ids = tokenizer.encode(&prompt);
            let mut utf8 = Utf8Stream::default();

            if is_stream {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\n{CORS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                );
                if sock.write_all(hdr.as_bytes()).is_err() { continue; }
                let role_chunk = json!({
                    "id": "chatcmpl-arcfall",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": arch_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
                });
                let mut alive = write!(sock, "data: {}\n\n", role_chunk).is_ok() && sock.flush().is_ok();
                let res = {
                    let mut eng = engine.lock().unwrap();
                    eng.generate(&ids, max_tokens, temp, top_p, top_k, 42, &stop_tokens, |tok| {
                        let piece = utf8.push(tokenizer.token_bytes(tok));
                        if alive && !piece.is_empty() {
                            let chunk = json!({
                                "id": "chatcmpl-arcfall",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": arch_name,
                                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                            });
                            if write!(sock, "data: {}\n\n", chunk).is_err() || sock.flush().is_err() {
                                alive = false;
                            }
                        }
                    })
                };
                if alive {
                    match res {
                        Ok((toks, st)) => {
                            let hit_stop = toks.last().is_some_and(|t| stop_tokens.contains(t));
                            let finish_reason = if !hit_stop && st.generated_tokens >= max_tokens { "length" } else { "stop" };
                            let done = json!({
                                "id": "chatcmpl-arcfall",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": arch_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                "usage": {"prompt_tokens": st.prompt_tokens, "completion_tokens": st.generated_tokens, "total_tokens": st.prompt_tokens + st.generated_tokens},
                                "timings": {"prefill_tps": st.prefill_tps, "decode_tps": st.decode_tps}
                            });
                            let _ = write!(sock, "data: {}\n\ndata: [DONE]\n\n", done);
                        }
                        Err(e) => {
                            let err = json!({"error": {"message": e.to_string(), "type": "server_error"}});
                            let _ = write!(sock, "data: {}\n\ndata: [DONE]\n\n", err);
                        }
                    }
                    let _ = sock.flush();
                }
                let _ = sock.shutdown(std::net::Shutdown::Both);
            } else {
                let mut out_text = String::new();
                let res = {
                    let mut eng = engine.lock().unwrap();
                    eng.generate(&ids, max_tokens, temp, top_p, top_k, 42, &stop_tokens, |tok| {
                        out_text.push_str(&utf8.push(tokenizer.token_bytes(tok)));
                    })
                };
                match res {
                    Ok((toks, st)) => {
                        let hit_stop = toks.last().is_some_and(|t| stop_tokens.contains(t));
                        let finish_reason = if !hit_stop && st.generated_tokens >= max_tokens { "length" } else { "stop" };
                        let resp = json!({
                            "id": "chatcmpl-arcfall",
                            "object": "chat.completion",
                            "created": created,
                            "model": arch_name,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": out_text}, "finish_reason": finish_reason}],
                            "usage": {"prompt_tokens": st.prompt_tokens, "completion_tokens": st.generated_tokens, "total_tokens": st.prompt_tokens + st.generated_tokens},
                            "timings": {"prefill_tps": st.prefill_tps, "decode_tps": st.decode_tps}
                        }).to_string();
                        let _ = write!(sock, "HTTP/1.1 200 OK\r\n{CORS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", resp.len(), resp);
                    }
                    Err(e) => {
                        let resp = json!({"error": e.to_string()}).to_string();
                        let _ = write!(sock, "HTTP/1.1 500 Internal Server Error\r\n{CORS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", resp.len(), resp);
                    }
                }
            }
        } else {
            let _ = write!(sock, "HTTP/1.1 404 Not Found\r\n{CORS}Content-Length: 0\r\nConnection: close\r\n\r\n");
        }
    }
}
