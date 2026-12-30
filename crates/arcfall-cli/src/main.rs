mod chat_format;
mod gpu;
mod image;
mod lane_prefix_cache;
mod qwen4_chat;
mod qwen4_server;
mod request_log;
mod settings;

use std::path::{Path, PathBuf};

const USAGE: &str = "\
ArcFall — High-Throughput Qwen4-35B-A3B Serving Engine for AMD RX 9070 XT (RDNA 4)

Usage:
  arcfall start [--port 8000] [--host 127.0.0.1] [--model <dir>]   Start OpenAI-compatible API server
  arcfall status [--port 8000]                                     Check live server health & model
  arcfall pack <model-dir> [--force]                               Pack HuggingFace NVFP4 weights (.stide)

Zero config files needed: `arcfall start` automatically applies optimal RX 9070 XT 16 GB + 32 GB RAM settings.";

fn set_default(key: &str, val: &str) {
    if std::env::var_os(key).is_none() {
        std::env::set_var(key, val);
    }
}

fn auto_detect_model_dir() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("models/Qwen4-35B-A3B-NVFP4"),
        PathBuf::from("../models/Qwen4-35B-A3B-NVFP4"),
        PathBuf::from("../SmallTide/models/Qwen4-35B-A3B-NVFP4"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models/Qwen4-35B-A3B-NVFP4"));
            if let Some(p1) = dir.parent() {
                candidates.push(p1.join("models/Qwen4-35B-A3B-NVFP4"));
                candidates.push(p1.join("SmallTide/models/Qwen4-35B-A3B-NVFP4"));
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.join("models/Qwen4-35B-A3B-NVFP4"));
                    candidates.push(p2.join("SmallTide/models/Qwen4-35B-A3B-NVFP4"));
                }
            }
        }
    }
    candidates.into_iter().find(|p| p.join("config.json").exists())
}

/// Bakes in all proven RX 9070 XT 16 GB + 32 GB RAM Opt v13 defaults so `arcfall start`
/// works with a single command and zero `.env` configuration.
fn apply_mar_defaults() {
    if std::env::var_os("ARCFALL_MODEL_DIR").is_none() {
        if let Some(dir) = auto_detect_model_dir() {
            std::env::set_var("ARCFALL_MODEL_DIR", &dir);
        }
    }
    set_default("ARCFALL_DRAFTER", "mtp");
    set_default("ARCFALL_MTP_K", "2");
    set_default("ARCFALL_MTP_MIN_P", "0.0");
    set_default("ARCFALL_MAX_SEQ", "212992");
    set_default("ARCFALL_KV_INITIAL_TOKENS", "212992");
    set_default("ARCFALL_MAX_TOKENS", "212992");
    set_default("ARCFALL_LANES", "1");
    set_default("ARCFALL_PREFILL_CHUNK", "3072");
    set_default("ARCFALL_VISION", "0");
    set_default("ARCFALL_PREFIX_CACHE", "1");
    set_default("ARCFALL_PREFIX_CACHE_MIB", "256");
    set_default("ARCFALL_PREFIX_CACHE_CONVS", "2");
    set_default("ARCFALL_QWEN4_DENSE", "fp8");
    set_default("ARCFALL_QWEN4_LM_HEAD", "q4");
    set_default("ARCFALL_EXPERT_VRAM_MB", "6300");
    set_default("ARCFALL_EXPERT_RAM_MB", "14336");
    set_default("ARCFALL_EXPERT_RAM_PINNED_MB", "7168");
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
            apply_mar_defaults();
            qwen4_server::run_qwen4_serve(&args[2..]);
        }
        Some("status") => check_status(&args[2..]),
        Some("pack" | "pack-qwen4") if (3..=4).contains(&args.len()) => {
            let force = match args.get(3).map(String::as_str) {
                None => false,
                Some("--force") => true,
                _ => fail(USAGE),
            };
            qwen4_server::run_qwen4_pack(Path::new(&args[2]), force);
        }
        _ => fail(USAGE),
    }
}

pub fn fail(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(2);
}
