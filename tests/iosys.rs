//! Port of python-control/control/tests/iosys_test.py and namedio_test.py
//! (naming, signal lookup and timebase parts).
//! Requirements: SRS-IOSYS-001..008.

use control_rs::iosys::*;
use control_rs::*;

fn sys() -> StateSpace {
    StateSpace::new(
        control_rs::linalg::mat(&[&[-1.0, 0.0], &[0.0, -2.0]]).unwrap(),
        control_rs::linalg::mat(&[&[1.0], &[1.0]]).unwrap(),
        control_rs::linalg::mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        control_rs::linalg::mat(&[&[0.0], &[0.0]]).unwrap(),
    )
    .unwrap()
}

#[test]
fn test_labels_and_lookup() {
    let mut s = sys();
    assert_eq!(s.input_labels(), &["u[0]".to_string()]);
    assert_eq!(s.output_labels(), &["y[0]".to_string(), "y[1]".to_string()]);
    assert!(s.name().starts_with("sys["));
    s.set_outputs(SignalSpec::from(["a", "b"]), "y").unwrap();
    assert_eq!(s.find_output("b"), Some(1));
    assert_eq!(s.find_output("c"), None);
    assert_eq!(s.find_outputs(&["b", "a"]), Some(vec![1, 0]));
    assert!(s.set_outputs(SignalSpec::from(["a"]), "y").is_err());
    let labels = generic_labels("x", 3);
    assert_eq!(find_signals(&["x[1:3]"], &labels), Some(vec![1, 2]));
    assert_eq!(find_signals(&["x"], &labels), Some(vec![0, 1, 2]));
    assert_eq!(
        process_signal_list(&SignalSpec::Count(2), "u"),
        vec!["u[0]", "u[1]"]
    );
}

#[test]
fn test_timebase_functions() {
    let c = sys();
    let d = sys().with_dt(Timebase::Discrete(0.1));
    assert_eq!(timebase(Some(&c), true), Some(Timebase::Continuous));
    assert_eq!(timebase(Some(&d), true), Some(Timebase::Discrete(0.1)));
    assert!(isctime(Some(&c), None, false).unwrap());
    assert!(isdtime(Some(&d), false, None).unwrap());
    assert_eq!(
        common_timebase(Timebase::Discrete(0.1), Timebase::DiscreteUnspecified).unwrap(),
        Timebase::Discrete(0.1)
    );
    assert!(common_timebase(Timebase::Discrete(0.1), Timebase::Discrete(0.2)).is_err());
    assert_eq!(Timebase::from(true), Timebase::DiscreteUnspecified);
    assert_eq!(Timebase::from(0.0), Timebase::Continuous);
    assert!(issiso(Some(&c), false).is_ok_and(|v| !v));
    assert!(issiso(None, true).is_err());
}

#[test]
fn test_repr_and_named_signal() {
    let s = sys().with_name("P").unwrap();
    let r = iosys_repr(&s, Some("info")).unwrap();
    assert_eq!(r, "<StateSpace P: ['u[0]'] -> ['y[0]', 'y[1]']>");
    assert!(iosys_repr(&s, Some("bogus")).is_err());
    let ns = NamedSignal::new(
        vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        Some(vec!["a".into(), "b".into()]),
    )
    .unwrap();
    assert_eq!(ns.get("b").unwrap(), &[3.0, 4.0]);
    assert!(ns.get("c").is_err());
}

#[test]
fn test_extended_names() {
    let s = sys().with_name("G").unwrap();
    let t = ss2tf(&s, &IoOptions::default()).unwrap();
    assert_eq!(t.name(), "G$converted");
    let named = ss2tf(&s, &IoOptions::named("H")).unwrap();
    assert_eq!(named.name(), "H");
}
