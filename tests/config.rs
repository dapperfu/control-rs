//! Port of python-control/control/tests/config_test.py.
//! Requirements: SRS-CONFIG-001..006.

use control_rs::config::*;
use serde_json::json;
use std::sync::{Mutex, MutexGuard};

/// The defaults table is global; serialise the tests that mutate it.
static LOCK: Mutex<()> = Mutex::new(());
fn lock() -> MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn test_set_get_reset() {
    let _g = lock();
    reset_defaults();
    assert_eq!(get_bool("freqplot.dB"), Some(false));
    set_defaults("freqplot", &[("dB", json!(true))]).unwrap();
    assert_eq!(get_bool("freqplot.dB"), Some(true));
    assert!(set_defaults("freqplot", &[("unknown_key", json!(1))]).is_err());
    assert!(set_defaults("nomodule", &[("dB", json!(1))]).is_err());
    reset_defaults();
    assert_eq!(get_bool("freqplot.dB"), Some(false));
    assert_eq!(get_str("xferfcn.display_format").as_deref(), Some("poly"));
    assert!(defaults().len() > 50);
}

#[test]
fn test_matlab_and_fbs() {
    let _g = lock();
    reset_defaults();
    use_matlab_defaults();
    assert_eq!(get_bool("freqplot.dB"), Some(true));
    assert_eq!(get_bool("freqplot.grid"), Some(true));
    use_fbs_defaults();
    assert_eq!(get_bool("freqplot.dB"), Some(false));
    assert_eq!(get_str("freqplot.magnitude_label").as_deref(), Some("Gain"));
    reset_defaults();
}

#[test]
fn test_legacy_defaults() {
    let _g = lock();
    assert_eq!(use_legacy_defaults("0.8.3").unwrap(), (0, 8, 3));
    assert_eq!(use_legacy_defaults("0.9.0").unwrap(), (0, 9, 0));
    assert_eq!(use_legacy_defaults("REL-0.1").unwrap(), (0, 1, 0));
    assert!(use_legacy_defaults("bad").is_err());
    reset_defaults();
}

#[test]
fn test_register_defaults() {
    let _g = lock();
    register_defaults(&[("mymodule.param", json!(3.0))]);
    assert_eq!(get_f64("mymodule.param"), Some(3.0));
    set_defaults("mymodule", &[("param", json!(4.0))]).unwrap();
    assert_eq!(get_f64("mymodule.param"), Some(4.0));
}

/// TestConfig.test_set_defaults
#[test]
fn test_set_defaults() {
    let _g = lock();
    set_defaults("freqplot", &[("dB", json!(1)), ("deg", json!(2)), ("Hz", json!(null))]).unwrap();
    assert_eq!(get("freqplot.dB"), Some(json!(1)));
    assert_eq!(get("freqplot.deg"), Some(json!(2)));
    assert_eq!(get("freqplot.Hz"), Some(json!(null)));
    reset_defaults();
}

/// TestConfig.test_reset_defaults
#[test]
fn test_reset_defaults() {
    let _g = lock();
    use_matlab_defaults();
    reset_defaults();
    assert_eq!(get_bool("freqplot.dB"), Some(false));
    assert_eq!(get_bool("freqplot.deg"), Some(true));
    assert_eq!(get_bool("freqplot.Hz"), Some(false));
    assert_eq!(get_f64("freqplot.number_of_samples"), Some(1000.0));
    assert_eq!(get_f64("freqplot.feature_periphery_decades"), Some(1.0));
}

/// TestConfig.test_legacy_defaults (version parsing part; the numpy
/// matrix warnings are python-only)
#[test]
fn test_legacy_defaults_versions() {
    let _g = lock();
    use_legacy_defaults("0.8.4").unwrap();
    assert_eq!(get_bool("forced_response.return_x"), Some(true));
    reset_defaults();
    for ver in ["REL-0.1", "control-0.3a", "0.6c", "0.8.2", "0.1"] {
        assert!(use_legacy_defaults(ver).is_ok(), "{ver}");
    }
    assert!(matches!(use_legacy_defaults("a.b.c"), Err(control_rs::Error::Value(_))));
    assert!(matches!(use_legacy_defaults("1.x.3"), Err(control_rs::Error::Value(_))));
    reset_defaults();
}

/// TestConfig.test_change_default_dt (dt = 0 and None)
#[test]
fn test_change_default_dt() {
    let _g = lock();
    use control_rs::iosys::{InputOutputSystem, IoOptions, Timebase};
    use control_rs::linalg::mat;
    for (v, want) in [(json!(0), Timebase::Continuous), (json!(null), Timebase::Unspecified)] {
        set_defaults("control", &[("default_dt", v)]).unwrap();
        let s = control_rs::statesp::ss(
            mat(&[&[1.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), mat(&[&[0.0]]).unwrap(), mat(&[&[1.0]]).unwrap(),
            &IoOptions::default(),
        )
        .unwrap();
        assert_eq!(s.dt(), want);
        let nl = control_rs::nlsys::nlsys(
            Some(control_rs::nlsys::sysfn(|_t, x, u, _p| vec![u[0] * x[0] * x[0]])),
            Some(control_rs::nlsys::sysfn(|_t, x, _u, _p| x.to_vec())),
            Default::default(),
            &IoOptions { inputs: Some(1.into()), outputs: Some(1.into()), states: Some(1.into()), ..Default::default() },
        )
        .unwrap();
        assert_eq!(nl.dt(), want);
    }
    reset_defaults();
}

/// TestConfig.test_change_default_dt_static: static gains keep dt = None.
#[test]
fn test_change_default_dt_static() {
    let _g = lock();
    use control_rs::iosys::{InputOutputSystem, IoOptions, Timebase};
    set_defaults("control", &[("default_dt", json!(0))]).unwrap();
    let t = control_rs::xferfcn::tf(vec![vec![vec![1.0]]], vec![vec![vec![1.0]]], &IoOptions::default()).unwrap();
    assert_eq!(t.dt(), Timebase::Unspecified);
    let s = control_rs::statesp::ss(
        control_rs::linalg::Mat::zeros(0, 0),
        control_rs::linalg::Mat::zeros(0, 1),
        control_rs::linalg::Mat::zeros(1, 0),
        control_rs::linalg::mat(&[&[1.0]]).unwrap(),
        &IoOptions::default(),
    )
    .unwrap();
    assert_eq!(s.dt(), Timebase::Unspecified);
    reset_defaults();
}

/// TestConfig.test_system_indexing: indexed-system name prefix/suffix.
#[test]
fn test_system_indexing() {
    let _g = lock();
    use control_rs::iosys::{InputOutputSystem, IoOptions, Timebase};
    reset_defaults();
    let p = |v: &[f64]| v.to_vec();
    let sys = control_rs::xferfcn::tf(
        vec![vec![p(&[1.0]), p(&[2.0]), p(&[3.0])], vec![p(&[3.0]), p(&[4.0]), p(&[5.0])]],
        vec![vec![p(&[1.0, 2.0]), p(&[1.0, 3.0]), p(&[1.0, 4.0])], vec![p(&[1.0, 4.0]), p(&[1.0, 5.0]), p(&[1.0, 6.0])]],
        &IoOptions::dt(Timebase::Discrete(0.5)),
    )
    .unwrap();
    let s1 = sys.subsystem(&[1], &[1, 2]).unwrap();
    assert_eq!(s1.name(), format!("{}$indexed", sys.name()));
    set_defaults("iosys", &[("indexed_system_name_prefix", json!("PRE")), ("indexed_system_name_suffix", json!("POST"))]).unwrap();
    let s2 = sys.subsystem(&[1], &[1, 2]).unwrap();
    assert_eq!(s2.name(), format!("PRE{}POST", sys.name()));
    reset_defaults();
}
