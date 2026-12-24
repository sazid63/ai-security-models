//! Parity with the Python trainer: risk for the golden flows must match to 1e-6.
use flowrisk::{Flow, Scorer};
use std::path::PathBuf;

#[test]
fn golden_parity() {
    let dir = std::env::var("FLOWRISK_MODEL").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("model"));
    if !dir.join("golden.json").exists() {
        eprintln!("no golden.json in {dir:?}; skipping");
        return;
    }
    let s = Scorer::load(&dir).unwrap();
    let gold: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(dir.join("golden.json")).unwrap()).unwrap();
    assert!(!gold.is_empty());
    for g in gold {
        let f = Flow {
            duration: g["duration"].as_f64().unwrap(),
            src_bytes: g["src_bytes"].as_f64().unwrap(),
            dst_bytes: g["dst_bytes"].as_f64().unwrap(),
            src_pkts: g["src_pkts"].as_f64().unwrap(),
            dst_pkts: g["dst_pkts"].as_f64().unwrap(),
            proto: g["proto"].as_str().unwrap().into(),
            service: g["service"].as_str().unwrap().into(),
            conn_state: g["conn_state"].as_str().unwrap().into(),
        };
        let r = s.risk(&f);
        let want = g["risk"].as_f64().unwrap();
        assert!((r - want).abs() < 1e-6, "risk {r} vs python {want} for {g}");
    }
}
