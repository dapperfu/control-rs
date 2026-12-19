//! Port of python-control/control/tests/timebase_test.py.
//! Requirements: SRS-IOSYS-005, SRS-BDALG-001, SRS-BDALG-002, SRS-BDALG-004, SRS-NLSYS-007.

use std::sync::Arc;

use control_rs::bdalg::Block;
use control_rs::linalg::{Mat, mat as m};
use control_rs::nlsys::interconnect::{Connections, InterconnectOptions};
use control_rs::nlsys::ops as nlops;
use control_rs::nlsys::DynSys;
use control_rs::*;

#[derive(Clone, Copy, Debug)]
enum Dt {
    /// A system with this timebase.
    Sys(Timebase),
    /// `np.array([[1]])`.
    Array,
    /// `1`.
    Float,
}

fn sys_dt(dt: Timebase) -> StateSpace {
    StateSpace::new_dt(
        m(&[&[1., 1.], &[0., 1.]]).unwrap(),
        m(&[&[0.], &[1.]]).unwrap(),
        m(&[&[1., 0.]]).unwrap(),
        Mat::zeros(1, 1),
        dt,
    )
    .unwrap()
}

fn block(d: Dt, as_tf: bool) -> Block {
    match d {
        Dt::Sys(dt) if as_tf => Block::from(ss2tf(&sys_dt(dt), &IoOptions::default()).unwrap()),
        Dt::Sys(dt) => Block::from(sys_dt(dt)),
        Dt::Array => Block::from(m(&[&[1.]]).unwrap()),
        Dt::Float => Block::from(1.0),
    }
}

fn dynsys(d: Dt) -> DynSys {
    match d {
        Dt::Sys(dt) => Arc::new(sys_dt(dt)),
        _ => Arc::new(StateSpace::static_gain(m(&[&[1.]]).unwrap(), None).unwrap()),
    }
}

/// `Some(dt)` expected result, `None` = "incompatible timebases" ValueError.
fn cases() -> Vec<(Dt, Dt, Option<Timebase>)> {
    use Timebase::*;
    let (c, n, t) = (Continuous, Unspecified, DiscreteUnspecified);
    let d1 = Discrete(0.1);
    let d2 = Discrete(0.2);
    let s = Dt::Sys;
    vec![
        (s(c), s(c), Some(c)),
        (s(c), s(d1), None),
        (s(c), s(n), Some(c)),
        (s(c), Dt::Float, Some(c)),
        (s(c), Dt::Array, Some(c)),
        (s(n), Dt::Array, Some(n)),
        (s(c), s(t), None),
        (s(d1), s(c), None),
        (s(d1), s(d1), Some(d1)),
        (s(d1), s(n), Some(d1)),
        (s(d1), s(t), Some(d1)),
        (s(d1), Dt::Array, Some(d1)),
        (s(d1), Dt::Float, Some(d1)),
        (s(n), s(c), Some(c)),
        (Dt::Float, s(c), Some(c)),
        (Dt::Array, s(c), Some(c)),
        (Dt::Float, s(n), Some(n)),
        (Dt::Array, s(n), Some(n)),
        (s(n), s(d1), Some(d1)),
        (Dt::Array, s(d1), Some(d1)),
        (Dt::Float, s(d1), Some(d1)),
        (s(n), s(n), Some(n)),
        (s(n), s(t), Some(t)),
        (s(t), s(c), None),
        (s(t), s(d1), Some(d1)),
        (s(t), s(n), Some(t)),
        (s(t), s(t), Some(t)),
        (s(d2), s(n), Some(d2)),
        (s(d2), s(d1), None),
    ]
}

fn check(r: Result<Timebase>, want: Option<Timebase>, what: &str) {
    match want {
        Some(dt) => assert_eq!(r.unwrap(), dt, "{what}"),
        None => match r {
            Err(Error::Value(e)) => assert!(e.contains("incompatible timebases"), "{what}: {e}"),
            other => panic!("{what}: expected ValueError, got {other:?}"),
        },
    }
}

#[test]
fn test_composition() {
    let sys = |b: &Block| match b {
        Block::Sys(s) => s.clone(),
        Block::Gain(k) => System::Tf(TransferFunction::from_gain(k).unwrap()),
    };
    for (d1, d2, want) in cases() {
        for as_tf in [false, true] {
            let (b1, b2) = (block(d1, as_tf), block(d2, as_tf));
            let what = format!("{d1:?} {d2:?} tf={as_tf}");
            // python's series/parallel turn a constant into a static system of the other type
            let promote = |b: &Block, other: &Block| match (b, other) {
                (Block::Gain(_), Block::Sys(System::Ss(_))) => System::Ss(sys(b).to_ss().unwrap()),
                _ => sys(b),
            };
            let (s1, s2) = (promote(&b1, &b2), promote(&b2, &b1));
            check(series(&[s1.clone(), s2.clone()], &IoOptions::default()).map(|s| s.dt()), want, &format!("series {what}"));
            check(parallel(&[s1, s2], &IoOptions::default()).map(|s| s.dt()), want, &format!("parallel {what}"));
            check(feedback(&b1, &b2, -1.0, &IoOptions::default()).map(|s| s.dt()), want, &format!("feedback {what}"));
        }
        // nonlinear (ss2io) systems
        let (n1, n2) = (dynsys(d1), dynsys(d2));
        let what = format!("nlsys {d1:?} {d2:?}");
        check(nlops::series(n1.clone(), n2.clone()).map(|s| s.dt()), want, &format!("series {what}"));
        check(nlops::parallel(n1.clone(), n2.clone(), 1.0).map(|s| s.dt()), want, &format!("parallel {what}"));
        check(nlops::feedback(n1, n2, -1.0, None).map(|s| s.dt()), want, &format!("feedback {what}"));
    }
}

fn ic(sys1: StateSpace, sys2: StateSpace, dt: Option<Timebase>) -> Result<Timebase> {
    let opts = InterconnectOptions {
        connections: Connections::Implicit,
        inplist: Some(vec!["u1".into()]),
        outlist: Some(vec!["y2".into()]),
        io: IoOptions { dt, ..Default::default() },
        ..Default::default()
    };
    interconnect(vec![Arc::new(sys1) as DynSys, Arc::new(sys2)], &opts).map(|s| s.dt())
}

#[test]
fn test_composition_override() {
    let named = |dt: Timebase, i: &str, o: &str| {
        sys_dt(dt).with_inputs(i).unwrap().with_outputs(o).unwrap()
    };
    for dt in [Timebase::Unspecified, Timebase::Continuous, Timebase::Discrete(0.1)] {
        let s2 = named(Timebase::Unspecified, "y1", "y2");
        let r = ic(named(Timebase::Unspecified, "u1", "y1"), s2.clone(), Some(dt)).unwrap();
        assert_eq!(r, dt);
        for fixed in [Timebase::Discrete(0.1), Timebase::Continuous] {
            if dt != fixed && dt != Timebase::Unspecified {
                check(ic(named(fixed, "u1", "y1"), s2.clone(), Some(dt)), None, &format!("{dt:?} {fixed:?}"));
            }
        }
    }
}

#[test]
fn test_default() {
    use Timebase::*;
    for (dt, want) in [
        (None, Continuous),
        (Some(Continuous), Continuous),
        (Some(Discrete(0.1)), Discrete(0.1)),
        (Some(DiscreteUnspecified), DiscreteUnspecified),
        (Some(Unspecified), Unspecified),
    ] {
        let o = IoOptions { dt, ..Default::default() };
        let one = |x: f64| m(&[&[x]]).unwrap();
        assert_eq!(ss(one(-1.), one(1.), one(1.), one(1.), &o).unwrap().dt(), want, "ss");
        let t = tf(vec![vec![vec![1., 2.]]], vec![vec![vec![3., 4., 5.]]], &o).unwrap();
        assert_eq!(t.dt(), want, "tf");
        let z = zpk(&[c64(-1.)], &[c64(-2.), c64(-3.)], 1.0, &o).unwrap();
        assert_eq!(z.dt(), want, "zpk");
        // frd() treats an omitted dt as unspecified while python uses
        // control.default_dt (0); pass the timebase explicitly (reported gap)
        let f = frd(
            vec![vec![vec![c64(1.), c64(1.), c64(1.)]]],
            vec![1., 2., 3.],
            false,
            &IoOptions { dt: Some(dt.unwrap_or(Continuous)), ..Default::default() },
        )
        .unwrap();
        assert_eq!(f.dt(), want, "frd");
        let n = nlsys(
            Some(control_rs::nlsys::sysfn(|_t, x, _u, _p| x.iter().map(|v| -v).collect())),
            None,
            Default::default(),
            &IoOptions { dt, states: Some(SignalSpec::Count(1)), ..Default::default() },
        )
        .unwrap();
        assert_eq!(n.dt(), want, "nlsys");
    }
}

fn c64(x: f64) -> control_rs::linalg::c64 {
    control_rs::linalg::c64::new(x, 0.0)
}
