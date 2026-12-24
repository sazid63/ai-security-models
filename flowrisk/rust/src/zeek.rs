//! Readers for Zeek conn.log in TSV (default Zeek format) and JSON-lines format.
use crate::features::Flow;
use serde_json::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct Record {
    pub uid: String,
    pub orig_h: String,
    pub resp_h: String,
    pub resp_p: String,
    pub flow: Flow,
}

const MAX_FIELD: usize = 4096;

fn num(v: Option<&str>) -> Result<f64, String> {
    match v.map(str::trim) {
        None | Some("") | Some("-") | Some("(empty)") => Ok(0.0),
        Some(s) => {
            let x: f64 = s.parse().map_err(|_| format!("not a number: {s:.40}"))?;
            if !x.is_finite() || x < 0.0 {
                return Err(format!("invalid value: {s:.40}"));
            }
            Ok(x)
        }
    }
}

fn text(v: Option<&str>) -> Result<String, String> {
    let s = v.unwrap_or("-");
    if s.len() > MAX_FIELD {
        return Err("field too long".into());
    }
    Ok(s.to_string())
}

/// Zeek TSV. Needs the `#fields` header line; honours `#separator`.
pub struct TsvReader {
    sep: String,
    index: HashMap<String, usize>,
}

impl Default for TsvReader {
    fn default() -> Self {
        TsvReader { sep: "\t".into(), index: HashMap::new() }
    }
}

impl TsvReader {
    /// Returns Ok(None) for header/comment lines.
    pub fn line(&mut self, line: &str) -> Result<Option<Record>, String> {
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            return Ok(None);
        }
        if let Some(rest) = line.strip_prefix("#separator ") {
            self.sep = rest.trim().replace("\\x09", "\t").replace("\\x2c", ",");
            return Ok(None);
        }
        if let Some(rest) = line.strip_prefix("#fields") {
            self.index = rest
                .trim_start_matches(|c: char| c == '\t' || c == ' ' || self.sep.contains(c))
                .split(self.sep.as_str())
                .enumerate()
                .map(|(i, f)| (f.to_string(), i))
                .collect();
            return Ok(None);
        }
        if line.starts_with('#') {
            return Ok(None);
        }
        if self.index.is_empty() {
            return Err("no #fields header before data".into());
        }
        let cols: Vec<&str> = line.split(self.sep.as_str()).collect();
        let get = |k: &str| self.index.get(k).and_then(|i| cols.get(*i)).copied();
        build(&get)
    }
}

fn build<'a>(get: &dyn Fn(&str) -> Option<&'a str>) -> Result<Option<Record>, String> {
    let flow = Flow {
        duration: num(get("duration"))?,
        src_bytes: num(get("orig_bytes"))?,
        dst_bytes: num(get("resp_bytes"))?,
        src_pkts: num(get("orig_pkts"))?,
        dst_pkts: num(get("resp_pkts"))?,
        proto: text(get("proto"))?,
        service: text(get("service"))?,
        conn_state: text(get("conn_state"))?,
    };
    Ok(Some(Record {
        uid: text(get("uid"))?,
        orig_h: text(get("id.orig_h"))?,
        resp_h: text(get("id.resp_h"))?,
        resp_p: text(get("id.resp_p"))?,
        flow,
    }))
}

/// One Zeek JSON log line (`LogAscii::use_json=T`).
pub fn json_line(line: &str) -> Result<Option<Record>, String> {
    let line = line.trim();
    if line.is_empty() {
        return Ok(None);
    }
    let v: Value = serde_json::from_str(line).map_err(|e| format!("bad JSON: {e}"))?;
    let obj = v.as_object().ok_or("JSON line is not an object")?;
    let owned: HashMap<String, String> = obj
        .iter()
        .map(|(k, v)| (k.clone(), match v { Value::String(s) => s.clone(), Value::Null => "-".into(), o => o.to_string() }))
        .collect();
    let get = |k: &str| owned.get(k).map(String::as_str);
    build(&get)
}
