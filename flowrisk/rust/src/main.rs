use flowrisk::zeek::{json_line, Record, TsvReader};
use flowrisk::Scorer;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;

const HELP: &str = "flowrisk 2.0 - score Zeek conn.log flows for analyst review (offline, triage only)

USAGE:
  flowrisk --model DIR [--alpha 0.01|local] [--json] [--only-flagged] [FILE|-]
  flowrisk calibrate --model DIR --fpr 0.01 [--json] NORMAL_CONN_LOG

  calibrate        read a conn.log of your own normal traffic and save a local threshold
                   (model DIR/policy.json gains thresholds[\"local\"]); then score with --alpha local.
                   Do this on every new network: thresholds from training rarely transfer.

  --model DIR      folder with model.json and policy.json (FlowRisk v2 zeek profile)
  --alpha A        false-alarm budget chosen at training time: 0.005, 0.01 (default) or 0.05
  --json           input is Zeek JSON lines (default: Zeek TSV with #fields header)
  --only-flagged   print only flows above the review threshold
  FILE             conn.log path, or - for stdin (default)

Output: one JSON object per flow: uid, orig_h, resp_h, resp_p, risk, review_suggested.
Scores are research scores, not certainties. Nothing is blocked automatically.";

fn main() {
    if let Err(e) = run() {
        eprintln!("flowrisk: {e}");
        std::process::exit(2);
    }
}

fn read_records(input: &str, json: bool, mut f: impl FnMut(Record)) -> Result<(u64, u64), String> {
    let reader: Box<dyn BufRead> = if input == "-" {
        Box::new(io::BufReader::new(io::stdin()))
    } else {
        Box::new(io::BufReader::new(std::fs::File::open(input).map_err(|e| format!("{input}: {e}"))?))
    };
    let mut tsv = TsvReader::default();
    let (mut n, mut bad) = (0u64, 0u64);
    for (i, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        match if json { json_line(&line) } else { tsv.line(&line) } {
            Ok(Some(r)) => {
                n += 1;
                f(r)
            }
            Ok(None) => {}
            Err(e) => {
                bad += 1;
                if bad <= 20 {
                    eprintln!("line {}: skipped ({e})", i + 1);
                }
            }
        }
    }
    Ok((n, bad))
}

fn calibrate(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut model, mut fpr, mut json, mut input) = (None, 0.01f64, false, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(args.next().ok_or("--model needs a folder")?)),
            "--fpr" => fpr = args.next().ok_or("--fpr needs a value")?.parse().map_err(|_| "bad --fpr")?,
            "--json" => json = true,
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown option {s}")),
            s => input = Some(s.to_string()),
        }
    }
    if !(0.0001..=0.2).contains(&fpr) {
        return Err("--fpr must be between 0.0001 and 0.2".into());
    }
    let dir = model.ok_or("--model is required")?;
    let scorer = Scorer::load(&dir)?;
    let mut s: Vec<f64> = Vec::new();
    let (n, bad) = read_records(&input.ok_or("give a conn.log of normal traffic")?, json, |r| s.push(scorer.risk(&r.flow)))?;
    if n < 1000 {
        return Err(format!("only {n} flows; use at least 1000 (ideally a full day) of normal traffic"));
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // Same rule as at_fpr() in training: at most `fpr` of these normal flows score above the threshold.
    let k = (fpr * n as f64).floor() as usize;
    let t = s[(s.len() - k - 1).min(s.len() - 1)];
    let path = dir.join("policy.json");
    let mut pol: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    pol["thresholds"]["local"] = serde_json::json!(t);
    pol["local_calibration"] = serde_json::json!({"flows": n, "malformed": bad, "target_fpr": fpr});
    std::fs::write(&path, serde_json::to_string_pretty(&pol).unwrap()).map_err(|e| e.to_string())?;
    eprintln!("local threshold {t:.6} from {n} normal flows (target {:.2}% false alarms); saved to {}", fpr * 100.0, path.display());
    eprintln!("score with: flowrisk --model {} --alpha local <conn.log>", dir.display());
    Ok(())
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("calibrate") {
        args.next();
        return calibrate(args);
    }
    let (mut model, mut alpha, mut json, mut only, mut input) = (None, None, false, false, "-".to_string());
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--model" => model = Some(PathBuf::from(args.next().ok_or("--model needs a folder")?)),
            "--alpha" => alpha = Some(args.next().ok_or("--alpha needs a value")?),
            "--json" => json = true,
            "--only-flagged" => only = true,
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown option {s}\n\n{HELP}")),
            s => input = s.to_string(),
        }
    }
    let scorer = Scorer::load(&model.ok_or("--model is required")?)?;
    let thr = scorer.threshold(alpha.as_deref())?;
    let out = io::stdout();
    let mut w = BufWriter::new(out.lock());
    let mut flagged = 0u64;
    let mut werr: Option<String> = None;
    let (n, bad) = read_records(&input, json, |r| {
        let risk = scorer.risk(&r.flow);
        let review = risk > thr;
        if review {
            flagged += 1;
        }
        if (review || !only) && werr.is_none() {
            let o = serde_json::json!({"uid": r.uid, "orig_h": r.orig_h, "resp_h": r.resp_h, "resp_p": r.resp_p,
                "risk": (risk * 1e6).round() / 1e6, "review_suggested": review, "threshold": thr});
            if let Err(e) = writeln!(w, "{o}") {
                werr = Some(e.to_string());
            }
        }
    })?;
    if let Some(e) = werr {
        return Err(e);
    }
    w.flush().map_err(|e| e.to_string())?;
    eprintln!("scored {n} flows, {flagged} suggested for review, {bad} malformed lines skipped");
    Ok(())
}
