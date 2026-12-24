use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

use crate::features::{feature_vector, Flow, N_FEATURES};

#[derive(Debug, Clone)]
enum Node {
    Leaf(f64),
    Split { feature: usize, threshold: f64, left: Box<Node>, right: Box<Node> },
}

fn parse_node(v: &Value) -> Result<Node, String> {
    if let Some(leaf) = v.get("leaf_value") {
        return leaf.as_f64().map(Node::Leaf).ok_or_else(|| "bad leaf".to_string());
    }
    let dt = v.get("decision_type").and_then(Value::as_str).unwrap_or("");
    if dt != "<=" {
        return Err(format!("unsupported decision_type {dt}"));
    }
    let feature = v.get("split_feature").and_then(Value::as_u64).ok_or("missing split_feature")? as usize;
    let threshold = v.get("threshold").and_then(Value::as_f64).ok_or("missing threshold")?;
    if feature >= N_FEATURES {
        return Err(format!("feature index {feature} out of range"));
    }
    Ok(Node::Split {
        feature,
        threshold,
        left: Box::new(parse_node(v.get("left_child").ok_or("missing left_child")?)?),
        right: Box::new(parse_node(v.get("right_child").ok_or("missing right_child")?)?),
    })
}

/// Binary LightGBM model exported by export_lgb() in flowrisk_v2.py.
pub struct Model {
    trees: Vec<Node>,
}

impl Model {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if v.get("num_class").and_then(Value::as_u64) != Some(1) {
            return Err("expected a binary model".into());
        }
        let names = v.get("feature_names").and_then(Value::as_array).map(|a| a.len()).unwrap_or(0);
        if names != N_FEATURES {
            return Err(format!("model has {names} features, scorer expects {N_FEATURES}"));
        }
        let trees = v
            .get("trees")
            .and_then(Value::as_array)
            .ok_or("missing trees")?
            .iter()
            .map(parse_node)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Model { trees })
    }

    pub fn raw_score(&self, x: &[f64]) -> f64 {
        self.trees
            .iter()
            .map(|t| {
                let mut n = t;
                loop {
                    match n {
                        Node::Leaf(v) => break *v,
                        Node::Split { feature, threshold, left, right } => {
                            n = if x[*feature] <= *threshold { left } else { right };
                        }
                    }
                }
            })
            .sum()
    }
}

#[derive(Debug, Deserialize, Clone)]
pub struct Policy {
    pub platt_a: f64,
    pub platt_b: f64,
    pub thresholds: BTreeMap<String, f64>,
    pub default_alpha: String,
}

pub struct Scorer {
    pub model: Model,
    pub policy: Policy,
}

impl Scorer {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let m = std::fs::read_to_string(dir.join("model.json")).map_err(|e| format!("model.json: {e}"))?;
        let p = std::fs::read_to_string(dir.join("policy.json")).map_err(|e| format!("policy.json: {e}"))?;
        let policy: Policy = serde_json::from_str(&p).map_err(|e| format!("policy.json: {e}"))?;
        if policy.platt_a <= 0.0 {
            return Err("policy calibration is inverted".into());
        }
        Ok(Scorer { model: Model::from_json(&m)?, policy })
    }

    pub fn threshold(&self, alpha: Option<&str>) -> Result<f64, String> {
        let key = alpha.unwrap_or(&self.policy.default_alpha);
        self.policy
            .thresholds
            .get(key)
            .copied()
            .ok_or_else(|| format!("no threshold for alpha {key}; have {:?}", self.policy.thresholds.keys().collect::<Vec<_>>()))
    }

    /// Calibrated risk in [0,1]. Research score, not a probability for any particular network.
    pub fn risk(&self, f: &Flow) -> f64 {
        let z = self.model.raw_score(&feature_vector(f));
        let t = (self.policy.platt_a * z + self.policy.platt_b).clamp(-40.0, 40.0);
        1.0 / (1.0 + (-t).exp())
    }
}
