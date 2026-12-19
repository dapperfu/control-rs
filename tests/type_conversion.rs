//! Port of python-control/control/tests/type_conversion_test.py.
//!
//! python decides the result class of `op(left, right)` at run time. In Rust
//! the operator impls fix the result type at compile time, so the LTI/LTI
//! promotion table is checked through the `System` enum (`bdalg::parallel`
//! is `+`, `bdalg::series` is `*`), and LTI/scalar combinations through the
//! typed operators. NonlinearIOSystem cells are not portable (no operator
//! overloading between `System` and nonlinear systems) and are omitted.
//! Requirements: SRS-BDALG-001, SRS-BDALG-002, SRS-BDALG-003, SRS-BDALG-004.

use control_rs::linalg::{c64, mat};
use control_rs::*;

fn ss1() -> StateSpace {
    let m = |v: f64| mat(&[&[v]]).unwrap();
    StateSpace::new(m(-1.), m(1.), m(1.), m(0.)).unwrap()
}
fn tf1() -> TransferFunction {
    TransferFunction::siso(vec![1.], vec![0.5, 1.], Timebase::Continuous).unwrap()
}
fn tfx() -> TransferFunction {
    TransferFunction::siso(vec![1., 1.], vec![1.], Timebase::Continuous).unwrap()
}
fn frd1() -> FrequencyResponseData {
    let r = [(10., 0.), (9., 1.), (8., 2.), (7., 3.)];
    FrequencyResponseData::siso(r.iter().map(|&(a, b)| c64::new(a, b)).collect(), vec![1., 2., 3., 4.])
        .unwrap()
}

fn sys(name: &str) -> System {
    match name {
        "ss" => System::Ss(ss1()),
        "tf" => System::Tf(tf1()),
        "tfx" => System::Tf(tfx()),
        _ => System::Frd(frd1()),
    }
}

fn kind(s: &System) -> &'static str {
    match s {
        System::Ss(_) => "ss",
        System::Tf(_) => "tf",
        System::Frd(_) => "frd",
    }
}

fn apply(op: &str, l: &System, r: &System) -> Result<System> {
    let o = IoOptions::default();
    match op {
        "add" => parallel(&[l.clone(), r.clone()], &o),
        "sub" => parallel(&[l.clone(), negate(r, &o)?], &o),
        _ => series(&[r.clone(), l.clone()], &o),
    }
}

fn check_labels(s: &System) {
    let io = s.as_lti();
    assert_eq!(io.input_labels().len(), io.ninputs());
    assert_eq!(io.output_labels().len(), io.noutputs());
}

#[test]
fn test_binary_op_type_conversions() {
    // LTI rows/columns of the python table ('E' = error)
    let types = ["ss", "tf", "tfx", "frd"];
    let table = [
        ["ss", "ss", "E", "frd"],
        ["tf", "tf", "tf", "frd"],
        ["tf", "tf", "tf", "frd"],
        ["frd", "frd", "frd", "frd"],
    ];
    for op in ["add", "sub", "mul"] {
        for (i, lt) in types.iter().enumerate() {
            for (j, rt) in types.iter().enumerate() {
                let r = apply(op, &sys(lt), &sys(rt));
                match table[i][j] {
                    "E" => assert!(
                        matches!(r, Err(Error::Value(_)) | Err(Error::Type(_))),
                        "{op} {lt} {rt}"
                    ),
                    ex => {
                        let r = r.unwrap_or_else(|e| panic!("{op} {lt} {rt}: {e:?}"));
                        assert_eq!(kind(&r), ex, "{op} {lt} {rt}");
                        check_labels(&r);
                    }
                }
            }
        }
    }
}

#[test]
fn test_operator_type_conversion() {
    // scalar ('flt') and 1x1 array ('arr') operands keep the LTI type
    let (s, t) = (ss1(), tf1());
    let _: StateSpace = (&s + 3.0).unwrap();
    let _: StateSpace = (&s - 3.0).unwrap();
    let _: StateSpace = (&s * 3.0).unwrap();
    let _: StateSpace = (&s / 3.0).unwrap();
    let _: StateSpace = (3.0 + &s).unwrap();
    let _: StateSpace = (3.0 - &s).unwrap();
    let _: StateSpace = (3.0 * &s).unwrap();
    let _: TransferFunction = (&t + 3.0).unwrap();
    let _: TransferFunction = (&t - 3.0).unwrap();
    let _: TransferFunction = (&t * 3.0).unwrap();
    let _: TransferFunction = (&t / 3.0).unwrap();
    let _: TransferFunction = (3.0 + &t).unwrap();
    let _: TransferFunction = (3.0 - &t).unwrap();
    let _: TransferFunction = (3.0 * &t).unwrap();
    let _: TransferFunction = (3.0 / &t).unwrap();
    let f = frd1();
    let _: FrequencyResponseData = f.add_scalar(3.0).unwrap();
    let _: FrequencyResponseData = f.mul_scalar(3.0).unwrap();
    let _: FrequencyResponseData = f.div_scalar(3.0).unwrap();
    // truediv: ss / tf -> tf, tf / ss -> tf, tf / tf -> tf, frd / lti -> frd
    let _: TransferFunction = TransferFunction::div(&TransferFunction::from_ss(&s).unwrap(), &t).unwrap();
    let _: TransferFunction = TransferFunction::div(&t, &TransferFunction::from_ss(&s).unwrap()).unwrap();
    let _: FrequencyResponseData = f.div(&f).unwrap();
    // mixed typed operators: left operand type wins
    let _: StateSpace = (&s + &t).unwrap();
    let _: TransferFunction = (&t + &s).unwrap();
    let _: StateSpace = (&s * &t).unwrap();
    let _: TransferFunction = (&t * &s).unwrap();
    for op in ["add", "sub", "mul"] {
        for (l, r, ex) in [("ss", "frd", "frd"), ("tf", "frd", "frd"), ("frd", "ss", "frd")] {
            assert_eq!(kind(&apply(op, &sys(l), &sys(r)).unwrap()), ex);
        }
    }
}

#[test]
fn test_bdalg_type_conversions() {
    // ss / arr / flt rows of the python table (ios omitted): result is ss
    let o = IoOptions::default();
    let gain = Block::Gain(mat(&[&[2.0]]).unwrap());
    let s = || Block::Sys(System::Ss(ss1()));
    for (l, r) in [(s(), s()), (s(), gain.clone()), (gain.clone(), s())] {
        let fb = feedback(&l, &r, -1.0, &o).unwrap();
        assert_eq!(kind(&fb), "ss");
        check_labels(&fb);
    }
    let g = System::Ss(StateSpace::static_gain(mat(&[&[2.0]]).unwrap(), None).unwrap());
    for (l, r) in [(sys("ss"), sys("ss")), (sys("ss"), g.clone()), (g.clone(), sys("ss"))] {
        let a = series(&[r.clone(), l.clone()], &o).unwrap();
        let b = parallel(&[l, r], &o).unwrap();
        assert_eq!((kind(&a), kind(&b)), ("ss", "ss"));
        check_labels(&a);
        check_labels(&b);
    }
}
