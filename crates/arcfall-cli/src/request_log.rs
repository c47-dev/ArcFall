use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum CacheOutcome {
    Hit,
    Miss,
    Bypassed,
}

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
pub struct RequestMetrics {
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    cached_tokens: Option<usize>,
    prefix_cache: Option<CacheOutcome>,
}

impl RequestMetrics {
    pub fn cache(&mut self, enabled: bool, tokens: usize) {
        self.cached_tokens = Some(tokens);
        self.prefix_cache = Some(match (enabled, tokens) {
            (false, _) => CacheOutcome::Bypassed,
            (true, 0) => CacheOutcome::Miss,
            (true, _) => CacheOutcome::Hit,
        });
    }
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Rejected,
    Interrupted,
    Failed,
    Completed,
}

#[derive(Deserialize, Serialize)]
struct Entry {
    timestamp_ms: u64,
    endpoint: String,
    status: Status,
    process_ms: f64,
    stream: Option<bool>,
    input_tokens: Option<usize>,
    output_tokens: Option<usize>,
    #[serde(flatten)]
    metrics: RequestMetrics,
}

#[derive(Default, Serialize)]
struct Totals {
    inference_requests: usize,
    prefix_hits: usize,
    prefix_misses: usize,
    cached_tokens: usize,
}

impl Totals {
    fn add(&mut self, entry: &Entry) {
        if matches!(entry.endpoint.as_str(), "/v1/chat/completions" | "/v1/completions") {
            self.inference_requests += 1;
        }
        match entry.metrics.prefix_cache {
            Some(CacheOutcome::Hit) => self.prefix_hits += 1,
            Some(CacheOutcome::Miss) => self.prefix_misses += 1,
            _ => {}
        }
        self.cached_tokens += entry.metrics.cached_tokens.unwrap_or(0);
    }
}

struct History {
    file: File,
    entries: Vec<Entry>,
    totals: Totals,
    write_failed: bool,
}

pub struct RequestLog(Mutex<History>);

impl RequestLog {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().create(true).read(true).append(true).open(path)?;
        let mut reader = BufReader::new(&file);
        let mut entries = Vec::new();
        let mut totals = Totals::default();
        let mut line = Vec::new();
        let mut incomplete_line = false;
        while reader.read_until(b'\n', &mut line)? != 0 {
            incomplete_line = line.last() != Some(&b'\n');
            if let Ok(entry) = serde_json::from_slice(&line) {
                totals.add(&entry);
                entries.push(entry);
            }
            line.clear();
        }
        if incomplete_line {
            // Keep the next record readable even after an interrupted append.
            (&file).write_all(b"\n")?;
        }
        Ok(Self(Mutex::new(History { file, entries, totals, write_failed: false })))
    }

    pub fn page(&self, before: Option<usize>) -> Value {
        let history = self.0.lock().unwrap();
        let end = before.unwrap_or(history.entries.len()).min(history.entries.len());
        let start = end.saturating_sub(50);
        let entries: Vec<_> = history.entries[start..end].iter().rev().collect();
        json!({
            "entries": entries,
            "total": history.entries.len(),
            "totals": history.totals,
            "next_before": (start > 0).then_some(start),
            "write_failed": history.write_failed,
        })
    }

    pub fn track<'a>(
        &'a self,
        method: &str,
        path: &str,
        started: Instant,
        timestamp: SystemTime,
    ) -> Request<'a> {
        let endpoint = match (method, path) {
            ("POST", "/v1/chat/completions") => Some("/v1/chat/completions"),
            ("POST", "/v1/completions") => Some("/v1/completions"),
            ("POST", "/v1/debug/prompt") => Some("/v1/debug/prompt"),
            ("GET", "/v1/models") => Some("/v1/models"),
            ("GET", "/v1/tide/stats") => Some("/v1/tide/stats"),
            ("GET", "/health") => Some("/health"),
            // Exclude the portal's own reads so refreshing it cannot grow the log.
            ("GET", "/" | "/requests" | "/v1/request-logs") => None,
            ("OPTIONS", _) => None,
            _ => Some("unknown"),
        };
        Request {
            log: self,
            started,
            row: endpoint.map(|endpoint| Entry {
                timestamp_ms: timestamp.duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64,
                endpoint: endpoint.into(),
                status: Status::Rejected,
                process_ms: 0.0,
                stream: None,
                input_tokens: None,
                output_tokens: None,
                metrics: RequestMetrics::default(),
            }),
            metrics: Arc::new(Mutex::new(RequestMetrics::default())),
        }
    }

    fn append(&self, entry: Entry) {
        let mut line = serde_json::to_vec(&entry).expect("serialize request metadata");
        line.push(b'\n');
        let mut history = self.0.lock().unwrap();
        if let Err(e) = history.file.write_all(&line) {
            if !history.write_failed {
                eprintln!("[request-log] append failed: {e}");
            }
            history.write_failed = true;
            let _ = history.file.write_all(b"\n");
        }
        history.totals.add(&entry);
        history.entries.push(entry);
    }
}

pub struct Request<'a> {
    log: &'a RequestLog,
    started: Instant,
    row: Option<Entry>,
    metrics: Arc<Mutex<RequestMetrics>>,
}

impl Request<'_> {
    pub fn metrics(&self) -> Arc<Mutex<RequestMetrics>> {
        Arc::clone(&self.metrics)
    }

    pub fn input(&mut self, tokens: usize, stream: bool) {
        if let Some(row) = &mut self.row {
            row.input_tokens = Some(tokens);
            row.stream = Some(stream);
        }
    }

    pub fn output(&mut self, tokens: usize) {
        if let Some(row) = &mut self.row {
            row.output_tokens = Some(tokens);
        }
    }

    pub fn accept(&mut self) {
        if let Some(row) = &mut self.row {
            row.status = Status::Interrupted;
        }
    }

    pub fn fail(&mut self) {
        if let Some(row) = &mut self.row {
            row.status = Status::Failed;
        }
    }

    pub fn complete(&mut self, tokens: usize) {
        if let Some(row) = &mut self.row {
            row.status = Status::Completed;
            if matches!(row.endpoint.as_str(), "/v1/chat/completions" | "/v1/completions") {
                row.output_tokens = Some(tokens);
            }
        }
    }
}

impl Drop for Request<'_> {
    fn drop(&mut self) {
        if let Some(mut row) = self.row.take() {
            row.process_ms = self.started.elapsed().as_secs_f64() * 1000.0;
            row.metrics = *self.metrics.lock().unwrap();
            self.log.append(row);
        }
    }
}
