//! Port of control/tests/descfcn_test.py plus fixtures.

mod common;
use common::*;
use control_rs::descfcn::*;
use control_rs::linalg::{c64, linspace};
use control_rs::{Lti, System};

fn check(name: &str, f: &dyn DescribingFunctionNonlinearity, opts: &DescribingFunctionOptions, tol: f64) {
    let fx = fixture("descfcn");
    let (i, e) = case(&fx, name);
    let got = describing_function(f, &vec_f(&i["A"]), opts).unwrap();
    assert_cvec_close(&got, &vec_c(&e["N"]), tol, tol, name);
}

#[test]
fn fixture_analytic() {
    let o = DescribingFunctionOptions::default();
    check("describing_function_saturation", &saturation_nonlinearity(1.0, None), &o, 1e-12);
    check("describing_function_saturation_lb_ub", &saturation_nonlinearity(2.0, Some(-1.0)), &o, 1e-12);
    check("describing_function_relay_hysteresis", &relay_hysteresis_nonlinearity(1.0, 0.5), &o, 1e-12);
    check("describing_function_friction_backlash", &friction_backlash_nonlinearity(0.5), &o, 1e-12);
}

#[test]
fn fixture_numerical() {
    let o = DescribingFunctionOptions { try_method: false, ..Default::default() };
    check("describing_function_numerical_saturation", &saturation_nonlinearity(1.0, None), &o, 1e-9);
    check("describing_function_numerical_saturation_lb_ub", &saturation_nonlinearity(2.0, Some(-1.0)), &o, 1e-9);
    check("describing_function_numerical_relay_hysteresis", &relay_hysteresis_nonlinearity(1.0, 0.5), &o, 1e-9);
    check("describing_function_numerical_friction_backlash", &friction_backlash_nonlinearity(0.5), &o, 1e-9);
}

#[test]
fn test_saturation_call_and_static() {
    let fx = fixture("descfcn");
    let (i, e) = case(&fx, "saturation_call");
    let s = saturation_nonlinearity(1.0, None);
    let y: Vec<f64> = vec_f(&i["x"]).iter().map(|x| s.call(*x)).collect();
    assert_vec_close(&y, &vec_f(&e["y"]), 0.0, 0.0, "sat");
    assert!(s.isstatic());
    assert!(!relay_hysteresis_nonlinearity(1.0, 0.5).isstatic());
}

#[test]
fn test_describing_function_methods() {
    let cases: [(Box<dyn DescribingFunctionNonlinearity>, f64, f64); 3] = [
        (Box::new(saturation_nonlinearity(1.0, None)), 0.0, 10.0),
        (Box::new(friction_backlash_nonlinearity(2.0)), 1.0, 10.0),
        (Box::new(relay_hysteresis_nonlinearity(1.0, 1.0)), 3.0, 10.0),
    ];
    for (f, amin, amax) in cases {
        let a = linspace(amin, amax, 100);
        let anal: Vec<c64> = a.iter().map(|x| f.describing_function(*x).unwrap()).collect();
        let num = describing_function(f.as_ref(), &a, &DescribingFunctionOptions { zero_check: false, try_method: false, ..Default::default() }).unwrap();
        assert_cvec_close(&num, &anal, 0.0, 0.15, "decimal=1");
        assert!(describing_function(f.as_ref(), &[-1.0], &Default::default()).is_err());
    }
    // a plain function drops through to the numerical computation
    let sat = FnNonlinearity(|x: f64| x.clamp(-1.0, 1.0));
    let a = linspace(0.0, 10.0, 100);
    let n = describing_function(&sat, &a, &Default::default()).unwrap();
    let anal: Vec<c64> = a.iter().map(|x| saturation_nonlinearity(1.0, None).describing_function(*x).unwrap()).collect();
    assert_cvec_close(&n, &anal, 0.0, 1.5e-3, "decimal=3");
}

#[test]
fn fixture_describing_function_response() {
    let fx = fixture("descfcn");
    let (i, e) = case(&fx, "describing_function_response");
    let h: System = fx_tf(&i["H"]).into();
    let f = saturation_nonlinearity(1.0, None);
    let r = describing_function_response(&h, &f, &vec_f(&i["amp"]), &Default::default()).unwrap();
    let ex = e["intersections"].as_array().unwrap();
    assert_eq!(r.intersections.len(), ex.len());
    for ((a, w), x) in r.intersections.iter().zip(ex) {
        // BFGS refinement tolerance differs from scipy: compare to 1e-5
        assert_close(*a, num(&x[0]), 1e-5, 1e-5, "amp");
        assert_close(*w, num(&x[1]), 1e-5, 1e-5, "omega");
        let hv = h.eval_at(c64::new(0.0, *w)).unwrap()[(0, 0)];
        let nv = -1.0 / f.describing_function(*a).unwrap();
        assert_cvec_close(&[hv], &[nv], 0.0, 1e-5, "balance");
    }
    // no intersection for the smaller gain
    let small: System = control_rs::tf_siso(&[1.0], &[1.0, 2.0, 2.0, 1.0], &Default::default()).unwrap().into();
    let r = describing_function_response(&small, &f, &linspace(1.0, 4.0, 10), &Default::default()).unwrap();
    assert!(r.intersections.is_empty());
    let r = describing_function_response(&h, &f, &linspace(1.0, 4.0, 10), &Default::default()).unwrap();
    describing_function_plot(&r, &Default::default()).unwrap();
}

#[test]
fn test_describing_function_exceptions() {
    // asymmetric saturation (python warns; values are the same)
    let sat = saturation_nonlinearity(2.0, Some(-1.0));
    assert_eq!(sat.call(-3.0), -1.0);
    assert_eq!(sat.call(3.0), 2.0);
    let off = DescribingFunctionOptions { zero_check: false, ..Default::default() };
    assert!(describing_function(&sat, &[0.0], &off).is_ok());
    let f = FnNonlinearity(|x: f64| x + 0.5);
    let r = describing_function(&f, &[0.0], &Default::default());
    assert!(matches!(&r, Err(control_rs::Error::Value(m)) if m.contains("must evaluate to zero")), "{r:?}");
    let r = describing_function(&sat, &[-1.0], &Default::default());
    assert!(matches!(&r, Err(control_rs::Error::Value(m)) if m.contains("cannot evaluate")), "{r:?}");
}
