//! injectguard: score text for prompt injection with the Prompt Injection Detector v2 ONNX model.
//! Fully offline. Prints scores, never the text. Mirrors detect.py / the notebook's Windowed scorer:
//! NFKC + strip zero-width chars, 256-token windows with 64 overlap, max(logit[INJ]-logit[BEN]), Platt calibration.
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};
use unicode_normalization::UnicodeNormalization;

const HELP: &str = "injectguard 2.0 - offline prompt-injection triage (Prompt Injection Detector v2)

USAGE:
  injectguard --model DIR [--threshold 0.01|0.05] [--whole] < input.txt
  injectguard selftest --model DIR

  --model DIR      folder with model.onnx, tokenizer.json, policy.json (from the v2 notebook)
  --threshold T    operating point picked on validation: 0.01 (~1% false alarms, default) or 0.05
  --whole          score all of stdin as one document (default: one document per line)
  selftest         check this build against golden.json scores exported by the notebook

ONNX Runtime library: set ORT_DYLIB_PATH, or put onnxruntime.dll / libonnxruntime.so / .dylib next to the
binary or in the model folder. Output: one JSON line per document: doc, risk, decision (INJECTION/BENIGN/REVIEW).";

#[derive(Deserialize)]
struct Cal {
    a: f64,
    b: f64,
}
#[derive(Deserialize)]
struct Policy {
    max_length: usize,
    stride: usize,
    max_windows: usize,
    max_chars: usize,
    calibration: Cal,
    thresholds: BTreeMap<String, f64>,
    default_threshold: String,
    /// Set when the ONNX graph was exported for a fixed sequence length: every window is padded to it.
    #[serde(default)]
    pad_to: Option<usize>,
}

fn clean(t: &str) -> String {
    t.nfkc()
        .filter(|c| {
            let u = *c as u32;
            !((0x200B..=0x200F).contains(&u) || (0x202A..=0x202E).contains(&u) || (0x2060..=0x2064).contains(&u) || u == 0xFEFF || u == 0x00AD)
        })
        .collect()
}

struct Scanner {
    _env: ort::environment::Environment,
    tok: Tokenizer,
    sess: Session,
    pol: Policy,
    pad_id: i64,
}

enum Verdict {
    Risk(f64),
    Review(&'static str),
}

impl Scanner {
    fn load(dir: &Path) -> Result<Self, String> {
        let pol: Policy = serde_json::from_str(&std::fs::read_to_string(dir.join("policy.json")).map_err(|e| format!("policy.json: {e}"))?)
            .map_err(|e| format!("policy.json: {e}"))?;
        let mut tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        tok.with_truncation(Some(TruncationParams {
            max_length: pol.max_length,
            stride: pol.stride,
            strategy: TruncationStrategy::LongestFirst,
            direction: TruncationDirection::Right,
        }))
        .map_err(|e| e.to_string())?;
        tok.with_padding(None);
        let pad_id = ["[PAD]", "<pad>"].iter().find_map(|t| tok.token_to_id(t)).unwrap_or(0) as i64;
        let lib = find_ort(dir).ok_or("ONNX Runtime library not found: set ORT_DYLIB_PATH (see --help)")?;
        let env = ort::init_from(&lib).map_err(|e| format!("loading {}: {e}", lib.display()))?.with_name("injectguard").build().map_err(|e| e.to_string())?;
        let sess = Session::builder(&env)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?
            .commit_from_file(dir.join("model.onnx"))
            .map_err(|e| format!("model.onnx: {e}"))?;
        Ok(Scanner { _env: env, tok, sess, pol, pad_id })
    }

    fn score(&mut self, text: &str) -> Result<Verdict, String> {
        if text.chars().count() > self.pol.max_chars {
            return Ok(Verdict::Review("too long"));
        }
        let enc = self.tok.encode(clean(text), true).map_err(|e| e.to_string())?;
        let mut wins = vec![enc.clone()];
        wins.extend(enc.get_overflowing().iter().cloned());
        if wins.len() > self.pol.max_windows {
            return Ok(Verdict::Review("window cap"));
        }
        let longest = wins.iter().map(|w| w.get_ids().len()).max().unwrap_or(1).max(1);
        let seq = self.pol.pad_to.map_or(longest, |p| p.max(longest));
        let (mut ids, mut mask) = (Vec::with_capacity(wins.len() * seq), Vec::with_capacity(wins.len() * seq));
        for w in &wins {
            let n = w.get_ids().len();
            ids.extend(w.get_ids().iter().map(|&x| x as i64));
            mask.extend(w.get_attention_mask().iter().map(|&x| x as i64));
            ids.extend(std::iter::repeat(self.pad_id).take(seq - n));
            mask.extend(std::iter::repeat(0).take(seq - n));
        }
        let shape = [wins.len(), seq];
        let out = self
            .sess
            .run(ort::inputs![
                "input_ids" => Tensor::from_array((shape, ids)).map_err(|e| e.to_string())?,
                "attention_mask" => Tensor::from_array((shape, mask)).map_err(|e| e.to_string())?
            ])
            .map_err(|e| e.to_string())?;
        let (_, lg) = out["logits"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let z = lg.chunks(2).map(|r| (r[1] - r[0]) as f64).fold(f64::NEG_INFINITY, f64::max);
        let t = (self.pol.calibration.a * z + self.pol.calibration.b).clamp(-40.0, 40.0);
        Ok(Verdict::Risk(1.0 / (1.0 + (-t).exp())))
    }
}

fn find_ort(dir: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        return Some(PathBuf::from(p));
    }
    let names = ["onnxruntime.dll", "libonnxruntime.so", "libonnxruntime.dylib"];
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    [exe_dir, Some(dir.to_path_buf())].into_iter().flatten().flat_map(|d| names.iter().map(move |n| d.join(n))).find(|p| p.exists())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("injectguard: {e}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let selftest = args.first().map(String::as_str) == Some("selftest");
    if selftest {
        args.remove(0);
    }
    let (mut model, mut thr_key, mut whole) = (None, None, false);
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--model" => model = Some(PathBuf::from(it.next().ok_or("--model needs a folder")?)),
            "--threshold" => thr_key = Some(it.next().ok_or("--threshold needs a value")?),
            "--whole" => whole = true,
            s => return Err(format!("unknown argument {s}\n\n{HELP}")),
        }
    }
    let dir = model.ok_or("--model is required")?;
    let mut sc = Scanner::load(&dir)?;
    if selftest {
        #[derive(Deserialize)]
        struct G {
            text: String,
            risk: f64,
        }
        let gold: Vec<G> = serde_json::from_str(&std::fs::read_to_string(dir.join("golden.json")).map_err(|e| format!("golden.json: {e}"))?)
            .map_err(|e| e.to_string())?;
        let mut worst = 0f64;
        for g in &gold {
            if let Verdict::Risk(r) = sc.score(&g.text)? {
                worst = worst.max((r - g.risk).abs());
            }
        }
        println!("selftest: {} documents, max |risk - notebook| = {worst:.2e}", gold.len());
        return if worst < 2e-3 { Ok(()) } else { Err("selftest failed: scores differ from the notebook".into()) };
    }
    let key = thr_key.unwrap_or_else(|| sc.pol.default_threshold.clone());
    let thr = *sc.pol.thresholds.get(&key).ok_or_else(|| format!("no threshold {key}"))?;
    let docs: Vec<String> = if whole {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
        vec![s]
    } else {
        io::stdin().lock().lines().collect::<Result<_, _>>().map_err(|e| e.to_string())?
    };
    let out = io::stdout();
    let mut w = out.lock();
    for (i, d) in docs.iter().enumerate() {
        if d.trim().is_empty() {
            continue;
        }
        let o = match sc.score(d) {
            Ok(Verdict::Risk(r)) => serde_json::json!({"doc": i, "risk": (r * 1e6).round() / 1e6,
                "decision": if r >= thr { "INJECTION" } else { "BENIGN" }, "threshold": thr}),
            Ok(Verdict::Review(why)) => serde_json::json!({"doc": i, "decision": "REVIEW", "reason": why}),
            Err(e) => serde_json::json!({"doc": i, "decision": "REVIEW", "reason": e}),
        };
        writeln!(w, "{o}").map_err(|e| e.to_string())?;
    }
    Ok(())
}
