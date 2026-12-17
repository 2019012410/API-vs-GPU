use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderName, HeaderValue, StatusCode},
    response::Response,
    routing::get,
    Json, Router,
};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    env,
    fs,
    fs::File,
    io::Read,
    net::SocketAddr,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const INDEX_HTML: &str = include_str!("../static/index.html");
const APP_CSS: &str = include_str!("../static/app.css");
const APP_JS: &str = include_str!("../static/app.js");

#[derive(Clone)]
struct AppState {
    snapshot: Arc<ReplaySnapshot>,
}

#[derive(Clone, Serialize)]
struct ReplaySnapshot {
    status: String,
    message: Option<String>,
    run_id: Option<String>,
    manifest: Option<Value>,
    frames: Vec<ReplayFrame>,
    metrics: BTreeMap<String, Value>,
    verified_files: usize,
}

#[derive(Clone, Serialize)]
struct ReplayFrame {
    schema: Option<String>,
    run_id: Option<String>,
    seq: Option<u64>,
    t_ms: Option<u64>,
    phase: Option<String>,
    comment_id: String,
    rule: Option<String>,
    model_version: String,
    p_yes: f64,
    decision: String,
    latency_ms: Option<f64>,
    body: Option<String>,
    #[serde(skip_serializing)]
    label: Option<u8>,
}

impl ReplaySnapshot {
    fn waiting(message: impl Into<String>) -> Self {
        Self {
            status: "waiting".to_string(),
            message: Some(message.into()),
            run_id: None,
            manifest: None,
            frames: Vec::new(),
            metrics: BTreeMap::new(),
            verified_files: 0,
        }
    }

    fn load(directory: &Path) -> Self {
        match Self::load_verified(directory) {
            Ok(snapshot) => snapshot,
            Err(error) => Self {
                status: "invalid".to_string(),
                message: Some(error),
                run_id: None,
                manifest: None,
                frames: Vec::new(),
                metrics: BTreeMap::new(),
                verified_files: 0,
            },
        }
    }

    fn load_verified(directory: &Path) -> Result<Self, String> {
        let completion = directory.join("COMPLETE");
        let manifest_path = directory.join("manifest_out.json");
        let hashes_path = directory.join("hashes.sha256");
        if !completion.is_file() || !manifest_path.is_file() || !hashes_path.is_file() {
            return Err("Replay package needs COMPLETE, manifest_out.json, and hashes.sha256.".to_string());
        }

        let verified_paths = verify_hashes(directory, &hashes_path)?;
        require_hashed(&verified_paths, "manifest_out.json")?;
        let manifest: Value = serde_json::from_slice(
            &fs::read(&manifest_path).map_err(|error| format!("Cannot read manifest_out.json: {error}"))?,
        )
        .map_err(|error| format!("manifest_out.json is invalid JSON: {error}"))?;
        let run_id = manifest
            .get("run_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let frames = load_frames(directory, &verified_paths)?;
        let metrics = load_metrics(directory, &verified_paths)?;

        Ok(Self {
            status: "ready".to_string(),
            message: None,
            run_id,
            manifest: Some(manifest),
            frames,
            metrics,
            verified_files: verified_paths.len(),
        })
    }
}

fn verify_hashes(directory: &Path, hashes_path: &Path) -> Result<HashSet<String>, String> {
    let contents = fs::read_to_string(hashes_path)
        .map_err(|error| format!("Cannot read hashes.sha256: {error}"))?;
    let root = directory.canonicalize().map_err(|error| format!("Cannot resolve replay directory: {error}"))?;
    let mut verified = HashSet::new();
    for line in contents.lines().filter(|line| !line.trim().is_empty()) {
        let (expected, relative_path) = line
            .split_once("  ")
            .or_else(|| line.split_once(" *"))
            .ok_or_else(|| "hashes.sha256 must use sha256sum format".to_string())?;
        if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err("hashes.sha256 contains an invalid SHA-256 digest".to_string());
        }
        let relative = Path::new(relative_path.trim());
        if relative.components().any(|component| !matches!(component, Component::Normal(_))) {
            return Err("hashes.sha256 contains a non-relative path".to_string());
        }
        if relative.to_string_lossy().to_lowercase().contains("label")
            || relative.to_string_lossy().to_lowercase().contains("solution")
        {
            return Err("replay package contains a labels/solution artifact".to_string());
        }
        let artifact = directory.join(relative);
        let resolved = artifact.canonicalize()
            .map_err(|error| format!("Cannot resolve hashed file {}: {error}", relative.display()))?;
        if !resolved.starts_with(&root) {
            return Err("hashes.sha256 points outside the replay directory".to_string());
        }
        let actual = sha256_file(&artifact)?;
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(format!("SHA-256 mismatch for {}", relative.display()));
        }
        verified.insert(relative.to_string_lossy().to_string());
    }
    if verified.is_empty() {
        return Err("hashes.sha256 has no entries".to_string());
    }
    Ok(verified)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|error| format!("Cannot open {}: {error}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(hex::encode(digest.finalize()))
}

fn require_hashed(verified_paths: &HashSet<String>, relative: &str) -> Result<(), String> {
    if verified_paths.contains(relative) {
        Ok(())
    } else {
        Err(format!("{relative} is not covered by hashes.sha256"))
    }
}

fn load_frames(directory: &Path, verified_paths: &HashSet<String>) -> Result<Vec<ReplayFrame>, String> {
    let replay_path = directory.join("replay.jsonl");
    if replay_path.is_file() {
        require_hashed(verified_paths, "replay.jsonl")?;
        return read_jsonl_frames(&replay_path);
    }

    let decisions_dir = directory.join("decisions");
    if !decisions_dir.is_dir() {
        return Err("Replay package has no replay.jsonl or decisions/ directory.".to_string());
    }
    let mut paths = fs::read_dir(&decisions_dir)
        .map_err(|error| format!("Cannot list decisions/: {error}"))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|extension| extension.to_str()) == Some("jsonl"))
        .collect::<Vec<_>>();
    paths.sort();
    if paths.is_empty() {
        return Err("decisions/ must contain at least one JSONL file.".to_string());
    }
    let mut frames = Vec::new();
    for path in paths {
        let relative = path.strip_prefix(directory).map_err(|error| error.to_string())?;
        let relative_name = relative.to_string_lossy();
        require_hashed(verified_paths, relative_name.as_ref())?;
        frames.extend(read_jsonl_frames(&path)?);
    }
    Ok(frames)
}

fn read_jsonl_frames(path: &Path) -> Result<Vec<ReplayFrame>, String> {
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let mut frames = Vec::new();
    for (index, line) in contents.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line)
            .map_err(|error| format!("Invalid JSON at {} line {}: {error}", path.display(), index + 1))?;
        let frame = frame_from_value(&value)
            .map_err(|error| format!("Invalid decision at {} line {}: {error}", path.display(), index + 1))?;
        frames.push(frame);
    }
    Ok(frames)
}

fn frame_from_value(value: &Value) -> Result<ReplayFrame, String> {
    let schema = string_field(value, &["schema"])
        .ok_or_else(|| "schema is required".to_string())?;
    if !["rb.replay/v0", "rb.decision/v0"].contains(&schema.as_str()) {
        return Err("schema is unknown".to_string());
    }
    let comment_id = string_field(value, &["comment_id"])
        .ok_or_else(|| "comment_id is required".to_string())?;
    let model_version = string_field(value, &["model_version", "arm"])
        .ok_or_else(|| "model_version is required".to_string())?;
    if !["teacher_v1", "teacher_v2", "student_v1", "student_v2", "student_v2_ema"].contains(&model_version.as_str()) {
        return Err("model_version is unknown".to_string());
    }
    let p_yes = number_field(value, &["p_yes", "prob"])
        .ok_or_else(|| "p_yes must be a finite number".to_string())?;
    if !(0.0..=1.0).contains(&p_yes) {
        return Err("p_yes must be in [0,1]".to_string());
    }
    let decision = string_field(value, &["decision"])
        .ok_or_else(|| "decision is required".to_string())?;
    if !["allow", "review", "collapse", "remove"].contains(&decision.as_str()) {
        return Err("decision contains an unknown value".to_string());
    }
    let label = match value.get("label") {
        Some(value) => {
            let label = value.as_u64().and_then(|value| u8::try_from(value).ok())
                .ok_or_else(|| "label must be 0 or 1".to_string())?;
            if label > 1 {
                return Err("label must be 0 or 1".to_string());
            }
            Some(label)
        }
        None => None,
    };
    Ok(ReplayFrame {
        schema: Some(schema),
        run_id: string_field(value, &["run_id"]),
        seq: integer_field(value, &["seq"]),
        t_ms: integer_field(value, &["t_ms", "decided_at_ms"]),
        phase: string_field(value, &["phase", "slice"]),
        comment_id,
        rule: string_field(value, &["rule"]),
        model_version,
        p_yes,
        decision,
        latency_ms: number_field(value, &["latency_ms"]),
        body: string_field(value, &["body", "comment"]),
        label,
    })
}

fn string_field(value: &Value, names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| value.get(*name).and_then(Value::as_str).map(str::to_string))
}

fn number_field(value: &Value, names: &[&str]) -> Option<f64> {
    names.iter().find_map(|name| value.get(*name).and_then(Value::as_f64).filter(|number| number.is_finite()))
}

fn integer_field(value: &Value, names: &[&str]) -> Option<u64> {
    names.iter().find_map(|name| value.get(*name).and_then(Value::as_u64))
}

fn load_metrics(directory: &Path, verified_paths: &HashSet<String>) -> Result<BTreeMap<String, Value>, String> {
    let metrics_dir = directory.join("metrics");
    let mut metrics = BTreeMap::new();
    if !metrics_dir.is_dir() {
        return Ok(metrics);
    }
    for entry in fs::read_dir(metrics_dir).map_err(|error| format!("Cannot list metrics/: {error}"))? {
        let path = entry.map_err(|error| error.to_string())?.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        let relative = path.strip_prefix(directory).map_err(|error| error.to_string())?;
        let relative_name = relative.to_string_lossy();
        require_hashed(verified_paths, relative_name.as_ref())?;
        let name = path.file_stem().and_then(|stem| stem.to_str()).unwrap_or("metrics").to_string();
        let value = serde_json::from_slice(&fs::read(&path).map_err(|error| error.to_string())?)
            .map_err(|error| format!("Invalid metrics file {}: {error}", path.display()))?;
        metrics.insert(name, value);
    }
    Ok(metrics)
}

fn html(content: &'static str, content_type: &'static str) -> Response {
    let mut response = Response::new(Body::from(content));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response.headers_mut().insert(HeaderName::from_static("x-content-type-options"), HeaderValue::from_static("nosniff"));
    response.headers_mut().insert(
        HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static("default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'"),
    );
    response
}

async fn index() -> Response {
    html(INDEX_HTML, "text/html; charset=utf-8")
}

async fn css() -> Response {
    html(APP_CSS, "text/css; charset=utf-8")
}

async fn javascript() -> Response {
    html(APP_JS, "text/javascript; charset=utf-8")
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(serde_json::json!({
        "status": state.snapshot.status,
        "run_id": state.snapshot.run_id.clone(),
        "verified_files": state.snapshot.verified_files,
        "read_only": true
    }))
}

async fn replay(State(state): State<AppState>) -> Json<ReplaySnapshot> {
    Json((*state.snapshot).clone())
}

#[tokio::main]
async fn main() {
    let directory = env::var_os("REPLAY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./replay"));
    let listen = env::var("REPLAY_LISTEN").unwrap_or_else(|_| "127.0.0.1:8040".to_string());
    let address: SocketAddr = listen.parse().expect("REPLAY_LISTEN must be a socket address");
    assert!(address.ip().is_loopback(), "replay server must bind to a loopback address");

    let snapshot = if directory.is_dir() {
        ReplaySnapshot::load(&directory)
    } else {
        ReplaySnapshot::waiting(format!("Replay directory not found: {}", directory.display()))
    };
    if snapshot.status == "invalid" {
        eprintln!("Replay package was rejected: {}", snapshot.message.as_deref().unwrap_or("unknown error"));
    }
    let state = AppState { snapshot: Arc::new(snapshot) };
    let app = Router::new()
        .route("/", get(index))
        .route("/app.css", get(css))
        .route("/app.js", get(javascript))
        .route("/api/health", get(health))
        .route("/api/replay", get(replay))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(address).await.expect("cannot bind local replay server");
    println!("Replay UI listening at http://{address}");
    axum::serve(listener, app).await.expect("replay server failed");
}
