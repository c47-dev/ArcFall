//! Optional `.env` loader (not required — `arcfall start` works out of the box with optimal defaults).

use std::path::{Path, PathBuf};

pub fn load_dotenv(explicit: Option<&Path>) -> Option<PathBuf> {
    let path = if let Some(p) = explicit {
        p.to_path_buf()
    } else if let Some(p) = std::env::var_os("ARCFALL_ENV") {
        PathBuf::from(p)
    } else {
        let cwd_env = PathBuf::from(".env");
        if cwd_env.exists() {
            cwd_env
        } else {
            return None;
        }
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if explicit.is_some() => {
            eprintln!("error: could not read env file {}: {e}", path.display());
            std::process::exit(2);
        }
        Err(_) => return None,
    };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let mut v = v.trim();
        if (v.starts_with('"') && v.ends_with('"') && v.len() >= 2)
            || (v.starts_with('\'') && v.ends_with('\'') && v.len() >= 2)
        {
            v = &v[1..v.len() - 1];
        } else if let Some(i) = v.find(" #") {
            v = v[..i].trim_end();
        }
        if std::env::var_os(k).is_none() {
            std::env::set_var(k, v);
        }
    }
    Some(path)
}
