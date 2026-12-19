//! Port of python-control/control/tests/sysnorm_test.py
//! (fixture cases in tests/fixtures/sysnorm.json).
//! Requirements: SRS-SYSNORM-001, SRS-SYSNORM-002.

mod common;

use common::*;
use control_rs::lti::System;
use control_rs::sysnorm::{SystemNormOptions, norm, system_norm};
use serde_json::Value;

fn sys_of(v: &Value) -> System {
    if v.get("A").is_some() {
        System::Ss(fx_ss(v))
    } else {
        System::Tf(fx_tf(v))
    }
}

fn p_of(v: &Value) -> f64 {
    match v {
        Value::String(_) => f64::INFINITY,
        v => num(v),
    }
}

fn run(method: Option<&str>) {
    let f = fixture("sysnorm");
    let opts = SystemNormOptions {
        print_warning: false,
        method: method.map(|s| s.to_string()),
        ..Default::default()
    };
    for (name, c) in f.as_object().unwrap() {
        let (i, e) = (&c["inputs"], &c["expected"]);
        let sys = sys_of(&i["sys"]);
        let p = p_of(&i["p"]);
        let got = system_norm(&sys, p, &opts).unwrap();
        let want = num(&e["norm"]);
        if want.is_infinite() {
            assert!(got.is_infinite(), "{name}: {got}");
        } else if p.is_infinite() {
            // MATLAB reference values (4-5 digits) and a bisection to tol 1e-6.
            assert_close(got, want, 1e-5, 1e-12, name);
        } else {
            assert_close(got, want, 1e-9, 1e-12, name);
        }
    }
}

#[test]
fn norms_slycot() {
    run(None);
}

#[test]
fn norms_scipy() {
    run(Some("scipy"));
}

#[test]
fn norm_alias_and_errors() {
    let f = fixture("sysnorm");
    let (i, e) = case(&f, "system_norm_first_order_2");
    let sys = sys_of(&i["sys"]);
    let o = SystemNormOptions::default();
    assert_close(norm(&sys, 2.0, &o).unwrap(), num(&e["norm"]), 1e-9, 1e-12, "alias");
    assert!(system_norm(&sys, 1.0, &o).is_err());
    let bad = SystemNormOptions {
        method: Some("foo".into()),
        ..Default::default()
    };
    assert!(system_norm(&sys, 2.0, &bad).is_err());
}
