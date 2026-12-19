//! TP-001 benchmark harness (control-rs side).
//!
//! `tp001 list` prints `case n` lines; `tp001 run CASE N OUT [--time]` runs
//! the case once, writes the result JSON to OUT and, with `--time`, times it
//! with criterion (median and IQR over >= 10 samples after warm-up).
//! `tools/bench_all.py` drives this binary with a per-case time limit.

mod cases;
mod data;

use std::time::{Duration, Instant};

use criterion::{Criterion, SamplingMode};
use serde_json::{Value, json};

/// Purpose: Time one prepared case with criterion and return per-call median and IQR in seconds.
/// Rationale: Flat sampling with 10 samples keeps slow cases to about 10 calls; the statistics are computed from criterion's raw sample.json so the output matches the Python side.
/// Constraints: Single-threaded (faer built without rayon); the probe time sizes the measurement window.
/// Reference: Req: TP-BENCH-005, plans/20261219_124159_port-python-control-to-rust.md
fn time_case(case: &str, n: usize, run: &cases::Prepared, probe: f64) -> Value {
    let target = data::root().join("target/criterion");
    let measure = Duration::from_secs_f64((probe * 12.0).max(1.0));
    let mut c = Criterion::default()
        .output_directory(&target)
        .sample_size(10)
        .warm_up_time(Duration::from_secs_f64(probe.clamp(0.2, 1.0)))
        .measurement_time(measure)
        .without_plots();
    {
        let mut g = c.benchmark_group(case);
        g.sampling_mode(SamplingMode::Flat);
        g.bench_function(n.to_string(), |b| b.iter(|| run(false)));
        g.finish();
    }
    let sample = std::fs::read_to_string(target.join(case).join(n.to_string()).join("new/sample.json"))
        .expect("criterion wrote sample.json");
    let s: Value = serde_json::from_str(&sample).expect("sample.json");
    let iters = s["iters"].as_array().expect("iters");
    let times = s["times"].as_array().expect("times");
    let mut per: Vec<f64> = iters
        .iter()
        .zip(times)
        .map(|(i, t)| t.as_f64().unwrap() * 1e-9 / i.as_f64().unwrap())
        .collect();
    per.sort_by(f64::total_cmp);
    let q = |p: f64| {
        let x = p * (per.len() - 1) as f64;
        let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
        per[lo] + (per[hi] - per[lo]) * (x - lo as f64)
    };
    json!({"median_s": q(0.5), "iqr_s": q(0.75) - q(0.25), "samples": per.len()})
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--bench").collect();
    match args.first().map(String::as_str) {
        Some("run") if args.len() >= 4 => {
            let (case, n, out) = (&args[1], args[2].parse::<usize>().expect("N"), &args[3]);
            let mut rec = json!({"case": case, "n": n});
            let run = cases::prepare(case, n).unwrap_or_else(|| panic!("unknown case {case}"));
            let t0 = Instant::now();
            match run(true) {
                Ok(r) => {
                    let probe = t0.elapsed().as_secs_f64();
                    rec["probe_s"] = json!(probe);
                    rec["result"] = data::to_json(&r);
                    rec["status"] = json!("ok");
                    if args.iter().any(|a| a == "--time") && probe <= 60.0 {
                        rec["timing"] = time_case(case, n, &run, probe);
                    }
                }
                Err(e) => {
                    rec["status"] = json!("rust-error");
                    rec["error"] = json!(e.to_string());
                }
            }
            std::fs::write(out, rec.to_string()).expect("write result");
        }
        Some("list") => {
            for case in CASES {
                for n in cases::sizes(case) {
                    println!("{case} {n}");
                }
            }
        }
        _ => eprintln!("usage: tp001 list | tp001 run CASE N OUT [--time]"),
    }
}

const CASES: [&str; 32] = [
    "lyap", "dlyap", "care", "dare", "lqr", "dlqr", "place", "ctrb", "obsv", "gram", "poles",
    "zeros", "ss2tf", "tf2ss", "c2d", "minreal", "hankel_singular_values", "balanced_reduction",
    "frequency_response", "step_response", "forced_response", "system_norm_h2",
    "system_norm_hinf", "stability_margins", "feedback", "series",
    "asv_scipy_fallback_gen_cont_lyap", "asv_scipy_fallback_gen_disc_lyap",
    "asv_scipy_fallback_disc_sylvester", "asv_flatsys_point_to_point_poly",
    "asv_flatsys_point_to_point_bezier", "asv_flatsys_point_to_point_bspline",
];
