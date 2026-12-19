//! Port of python-control/control/tests/config_test.py.
//! Requirements: SRS-CONFIG-001..006.

use control_rs::config::*;
use serde_json::json;

#[test]
fn test_set_get_reset() {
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
    assert_eq!(use_legacy_defaults("0.8.3").unwrap(), (0, 8, 3));
    assert_eq!(use_legacy_defaults("0.9.0").unwrap(), (0, 9, 0));
    assert_eq!(use_legacy_defaults("REL-0.1").unwrap(), (0, 1, 0));
    assert!(use_legacy_defaults("bad").is_err());
    reset_defaults();
}

#[test]
fn test_register_defaults() {
    register_defaults(&[("mymodule.param", json!(3.0))]);
    assert_eq!(get_f64("mymodule.param"), Some(3.0));
    set_defaults("mymodule", &[("param", json!(4.0))]).unwrap();
    assert_eq!(get_f64("mymodule.param"), Some(4.0));
}
