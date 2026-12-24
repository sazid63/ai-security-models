//! FlowRisk v2 scorer. Mirrors `zfeatures` and the LightGBM JSON evaluator in flowrisk_v2.py.
//! Reads only local files, makes no network calls, never takes action on traffic.
pub mod features;
pub mod model;
pub mod zeek;

pub use features::{Flow, feature_vector};
pub use model::{Model, Policy, Scorer};
