/// One connection, in Zeek conn.log terms. Missing values are treated as 0 / "-" like the training code.
#[derive(Debug, Clone, Default)]
pub struct Flow {
    pub duration: f64,
    pub src_bytes: f64,
    pub dst_bytes: f64,
    pub src_pkts: f64,
    pub dst_pkts: f64,
    pub proto: String,
    pub service: String,
    pub conn_state: String,
}

pub const PROTOS: [&str; 4] = ["tcp", "udp", "icmp", "other"];
pub const SERVICES: [&str; 14] = [
    "-", "dns", "http", "ssl", "ftp", "ftp-data", "smtp", "pop3", "ssh", "dhcp", "snmp", "irc", "radius", "other",
];
pub const STATES: [&str; 5] = ["closed", "established", "attempt", "reset", "other"];
pub const N_FEATURES: usize = 13 + PROTOS.len() + SERVICES.len() + STATES.len();

pub fn norm_proto(v: &str) -> &'static str {
    match v.trim().to_ascii_lowercase().as_str() {
        "tcp" => "tcp",
        "udp" => "udp",
        "icmp" => "icmp",
        _ => "other",
    }
}

pub fn norm_service(v: &str) -> &'static str {
    let v = v.trim().to_ascii_lowercase();
    let first = v.split(',').next().unwrap_or("").to_string();
    let first = match first.as_str() {
        "" | "(empty)" => "-".to_string(),
        "ssl/tls" | "tls" => "ssl".to_string(),
        "dns/udp" => "dns".to_string(),
        other => other.to_string(),
    };
    SERVICES[..13].iter().find(|s| **s == first).copied().unwrap_or("other")
}

/// Accepts raw Zeek conn_state (SF, S0, REJ...), Argus state (FIN, INT...) or the coarse class itself.
pub fn norm_state(v: &str) -> &'static str {
    match v.trim().to_ascii_lowercase().as_str() {
        "sf" | "fin" | "clo" | "closed" => "closed",
        "s1" | "s2" | "s3" | "con" | "acc" | "established" => "established",
        "s0" | "sh" | "shr" | "int" | "req" | "attempt" => "attempt",
        "rej" | "rsto" | "rstr" | "rstos0" | "rstrh" | "rst" | "reset" => "reset",
        _ => "other",
    }
}

fn l1p(x: f64) -> f64 {
    x.ln_1p()
}

/// Same order and formulas as zfeatures() in flowrisk_v2.py. Values pass through f32 like numpy did.
pub fn feature_vector(f: &Flow) -> Vec<f64> {
    let d = f.duration.max(0.0);
    let sb = f.src_bytes.max(0.0);
    let db = f.dst_bytes.max(0.0);
    let sp = f.src_pkts.max(0.0);
    let dp = f.dst_pkts.max(0.0);
    let mut v: Vec<f64> = vec![
        l1p(d),
        l1p(sb),
        l1p(db),
        l1p(sp),
        l1p(dp),
        l1p(sb / sp.max(1.0)),
        l1p(db / dp.max(1.0)),
        l1p(db) - l1p(sb),
        l1p(dp) - l1p(sp),
        l1p((sp + dp) / d.max(1e-3)),
        l1p((sb + db) / d.max(1e-3)),
        if dp == 0.0 { 1.0 } else { 0.0 },
        if d == 0.0 { 1.0 } else { 0.0 },
    ];
    let p = norm_proto(&f.proto);
    let s = norm_service(&f.service);
    let c = norm_state(&f.conn_state);
    v.extend(PROTOS.iter().map(|k| if *k == p { 1.0 } else { 0.0 }));
    v.extend(SERVICES.iter().map(|k| if *k == s { 1.0 } else { 0.0 }));
    v.extend(STATES.iter().map(|k| if *k == c { 1.0 } else { 0.0 }));
    v.into_iter().map(|x| x as f32 as f64).collect()
}
