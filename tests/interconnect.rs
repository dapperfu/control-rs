//! Port of python-control/control/tests/interconnect_test.py and the
//! interconnect cases of iosys_test.py.
//! Requirements: SRS-NLSYS-007, SRS-STATESP-008.

mod common;

use std::sync::Arc;

use common::*;
use control_rs::iosys::{InputOutputSystem, IoOptions, SignalSpec};
use control_rs::linalg::{Mat, mat};
use control_rs::nlsys::*;
use control_rs::nlsys::NlDynamics;
use control_rs::statesp::{ss, summing_junction};

fn m(rows: &[&[f64]]) -> Mat<f64> {
    mat(rows).unwrap()
}

#[allow(clippy::too_many_arguments)]
fn named(a: f64, b: f64, c: &[&[f64]], d: &[&[f64]], i: &[&str], o: &[&str], n: &str) -> DynSys {
    Arc::new(
        ss(m(&[&[a]]), m(&[&[b]]), m(c), m(d), &IoOptions::default())
            .unwrap()
            .with_inputs(SignalSpec::from(i))
            .unwrap()
            .with_outputs(SignalSpec::from(o))
            .unwrap()
            .with_name(n)
            .unwrap(),
    )
}

fn io(i: &[&str], o: &[&str]) -> IoOptions {
    IoOptions { inputs: Some(SignalSpec::from(i)), outputs: Some(SignalSpec::from(o)), ..Default::default() }
}

/// test_summing_junction (all parametrized cases).
#[test]
fn test_summing_junction() {
    type Case<'a> = (SignalSpec, &'a str, Option<usize>, Vec<Vec<f64>>);
    let cases: Vec<Case> = vec![
        (SignalSpec::Count(1), "y", None, vec![vec![1.0]]),
        (SignalSpec::from("u"), "y", None, vec![vec![1.0]]),
        (SignalSpec::Count(2), "y", None, vec![vec![1.0, 1.0]]),
        (SignalSpec::from(["r", "-y"]), "e", None, vec![vec![1.0, -1.0]]),
        (SignalSpec::Count(5), "y", None, vec![vec![1.0; 5]]),
        (SignalSpec::from("u"), "y", Some(1), vec![vec![1.0]]),
        (SignalSpec::from("u"), "y", Some(2), vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        (
            SignalSpec::from(["r", "-y"]),
            "e",
            Some(2),
            vec![vec![1.0, 0.0, -1.0, 0.0], vec![0.0, 1.0, 0.0, -1.0]],
        ),
    ];
    for (inputs, out, dim, d) in cases {
        let s = summing_junction(inputs, Some(out), dim, None, None).unwrap();
        assert_eq!(s.a.nrows(), 0);
        assert_eq!(s.b.shape(), (0, d[0].len()));
        assert_eq!(s.c.shape(), (d.len(), 0));
        for (r, row) in d.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                assert_eq!(s.d[(r, c)], *v);
            }
        }
    }
}

fn gsk() -> Vec<DynSys> {
    vec![
        named(-1.0, 1.0, &[&[1.0]], &[&[0.0]], &["u"], &["y"], "g"),
        Arc::new(summing_junction(SignalSpec::from(["r", "-y", "-n"]), Some("e"), None, None, Some("s")).unwrap()),
        named(0.0, 10.0, &[&[2.0]], &[&[0.0]], &["e"], &["u"], "k"),
    ]
}

fn ic_ign(sys: Vec<DynSys>, ii: &[&str], io_: &[&str]) -> control_rs::Result<InterconnectedSystem> {
    interconnect(
        sys,
        &InterconnectOptions {
            io: io(&["r"], &["y"]),
            ignore_inputs: ii.iter().map(|s| s.to_string()).collect(),
            ignore_outputs: io_.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        },
    )
}

#[test]
fn test_interconnect_unused_input() {
    let w = ic_ign(gsk(), &[], &[]).unwrap().warnings;
    assert!(w.iter().any(|w| w.starts_with("Unused input(s) in InterconnectedSystem")), "{w:?}");
    assert!(ic_ign(gsk(), &["n"], &[]).unwrap().warnings.is_empty());
    assert!(ic_ign(gsk(), &["s.n"], &[]).unwrap().warnings.is_empty());
    let off = interconnect(gsk(), &InterconnectOptions { connections: Connections::Disabled, ..Default::default() }).unwrap();
    assert!(off.warnings.is_empty());
    for ign in [&["u", "n"][..], &["k.e", "n"][..]] {
        let w = ic_ign(gsk(), ign, &[]).unwrap().warnings;
        assert!(w.iter().any(|w| w.starts_with("Input(s) specified as ignored is (are) used:")), "{w:?}");
    }
    assert!(matches!(ic_ign(gsk(), &["v"], &[]), Err(control_rs::Error::Value(_))));
}

fn gsk_out() -> Vec<DynSys> {
    vec![
        named(-1.0, 1.0, &[&[1.0], &[-1.0]], &[&[0.0], &[1.0]], &["u"], &["y", "dy"], "g"),
        Arc::new(summing_junction(SignalSpec::from(["r", "-y"]), Some("e"), None, None, Some("s")).unwrap()),
        named(0.0, 10.0, &[&[2.0]], &[&[0.0]], &["e"], &["u"], "k"),
    ]
}

#[test]
fn test_interconnect_unused_output() {
    let w = ic_ign(gsk_out(), &[], &[]).unwrap().warnings;
    assert!(w.iter().any(|w| w.starts_with("Unused output(s) in InterconnectedSystem:")), "{w:?}");
    assert!(ic_ign(gsk_out(), &[], &["dy"]).unwrap().warnings.is_empty());
    assert!(ic_ign(gsk_out(), &[], &["g.dy"]).unwrap().warnings.is_empty());
    for ign in [&["dy", "u"][..], &["dy", "k.u"][..]] {
        let w = ic_ign(gsk_out(), &[], ign).unwrap().warnings;
        assert!(w.iter().any(|w| w.starts_with("Output(s) specified as ignored is (are) used:")), "{w:?}");
    }
    assert!(matches!(ic_ign(gsk_out(), &[], &["v"]), Err(control_rs::Error::Value(_))));
}

#[test]
fn test_interconnect_add_unused() {
    let sys = || -> Vec<DynSys> {
        vec![
            Arc::new(
                ss(m(&[&[-1.0]]), m(&[&[1.0, -1.0]]), m(&[&[-1.0], &[1.0]]), m(&[&[0.0, 0.0], &[0.0, 0.0]]), &io(&["u1", "u2"], &["y1", "y2"]))
                    .unwrap()
                    .with_name("g")
                    .unwrap(),
            ),
            Arc::new(summing_junction(SignalSpec::from(["r", "-y1"]), Some("e"), None, None, Some("s")).unwrap()),
            named(0.0, 10.0, &[&[2.0]], &[&[0.0]], &["e"], &["u1"], "k"),
        ]
    };
    let run = |i: &[&str], o: &[&str], add: bool, ii: &[&str], io_: &[&str]| {
        interconnect(
            sys(),
            &InterconnectOptions {
                io: io(i, o),
                add_unused: add,
                ignore_inputs: ii.iter().map(|s| s.to_string()).collect(),
                ignore_outputs: io_.iter().map(|s| s.to_string()).collect(),
                ..Default::default()
            },
        )
        .unwrap()
    };
    let g1 = run(&["r", "u2"], &["y1", "y2"], false, &[], &[]);
    let g2 = run(&["r"], &["y1"], true, &[], &[]);
    assert_eq!(g2.input_labels(), g1.input_labels());
    assert_eq!(g2.output_labels(), g1.output_labels());
    let g3 = run(&["r"], &["y1"], true, &["u2"], &[]);
    assert_eq!(g3.input_labels(), &g1.input_labels()[0..1]);
    assert_eq!(g3.output_labels(), g1.output_labels());
    let g4 = run(&["r"], &["y1"], true, &[], &["y2"]);
    assert_eq!(g4.input_labels(), g1.input_labels());
    assert_eq!(g4.output_labels(), &g1.output_labels()[0..1]);
}

/// test_interconnect_series / test_linear_interconnect: series of two
/// first-order systems gives the cascaded state-space model.
#[test]
fn test_interconnect_series() {
    let p = named(-1.0, 1.0, &[&[1.0]], &[&[0.0]], &["u"], &["v"], "p");
    let q = named(-2.0, 1.0, &[&[1.0]], &[&[0.0]], &["v"], &["y"], "q");
    let ic = interconnect(vec![p, q], &InterconnectOptions { io: io(&["u"], &["y"]), ..Default::default() }).unwrap();
    let lic = ic.to_linear_ic().unwrap().unwrap();
    assert_mat_close(&lic.ss.a, &m(&[&[-1.0, 0.0], &[1.0, -2.0]]), RTOL, ATOL, "A");
    assert_mat_close(&lic.ss.b, &m(&[&[1.0], &[0.0]]), RTOL, ATOL, "B");
    assert_mat_close(&lic.ss.c, &m(&[&[0.0, 1.0]]), RTOL, ATOL, "C");
}

/// test_interconnect_feedback: unity negative feedback around 1/(s+1).
#[test]
fn test_interconnect_feedback() {
    let p = named(-1.0, 1.0, &[&[1.0]], &[&[0.0]], &["e"], &["y"], "p");
    let s: DynSys = Arc::new(summing_junction(SignalSpec::from(["r", "-y"]), Some("e"), None, None, Some("sum")).unwrap());
    let ic = interconnect(vec![p, s], &InterconnectOptions { io: io(&["r"], &["y"]), ..Default::default() }).unwrap();
    let lic = ic.to_linear_ic().unwrap().unwrap();
    assert_close(lic.ss.a[(0, 0)], -2.0, RTOL, ATOL, "A");
    assert_close(lic.ss.b[(0, 0)], 1.0, RTOL, ATOL, "B");
}

/// test_string_inputoutput: single-string inputs/outputs equal one-element lists.
#[test]
fn test_string_inputoutput() {
    let p1 = named(-1.0, 1.0, &[&[1.0]], &[&[0.0]], &["u1"], &["y1"], "p1");
    let p2 = named(-1.0, 1.0, &[&[1.0]], &[&[0.0]], &["y1"], &["y2"], "p2");
    let a = interconnect(vec![p1.clone(), p2.clone()], &InterconnectOptions {
        io: IoOptions { inputs: Some("u1".into()), outputs: Some("y2".into()), ..Default::default() },
        ..Default::default()
    })
    .unwrap();
    assert_eq!(a.input_labels(), ["u1"]);
    assert_eq!(a.output_labels(), ["y2"]);
}

fn sl(v: &[&str]) -> SpecList {
    SpecList::Many(v.iter().map(|s| Spec::from(*s)).collect())
}

/// iosys_test.py::test_linear_interconnection. The trailing isinstance
/// checks on operator result types are enforced by Rust's static types.
#[test]
fn test_linear_interconnection() {
    use control_rs::statesp::{RssOptions, rss};
    let names = |n: &str| IoOptions {
        inputs: Some(SignalSpec::from(["u[0]", "u[1]"])),
        outputs: Some(SignalSpec::from(["y[0]", "y[1]"])),
        name: Some(n.into()),
        ..Default::default()
    };
    let ss1 = rss(2, 2, 2, &RssOptions { strictly_proper: true, seed: Some(1), ..Default::default() }).unwrap();
    let ss2 = rss(2, 2, 2, &RssOptions { seed: Some(2), ..Default::default() }).unwrap();
    let io1: DynSys = Arc::new(ss(ss1.a.clone(), ss1.b.clone(), ss1.c.clone(), ss1.d.clone(), &names("sys1")).unwrap());
    let io2: DynSys = Arc::new(ss(ss2.a.clone(), ss2.b.clone(), ss2.c.clone(), ss2.d.clone(), &names("sys2")).unwrap());
    let s2 = ss2.clone();
    let mv = move |m: &Mat<f64>, v: &[f64]| (0..m.nrows()).map(|i| (0..v.len()).map(|j| m[(i, j)] * v[j]).sum::<f64>()).collect::<Vec<_>>();
    let (a, b, c, d) = (s2.a.clone(), s2.b.clone(), s2.c.clone(), s2.d.clone());
    let nl2: DynSys = Arc::new(
        nlsys(
            Some(sysfn(move |_t, x, u, _p| mv(&a, x).iter().zip(mv(&b, u)).map(|(p, q)| p + q).collect())),
            Some(sysfn(move |_t, x, u, _p| mv(&c, x).iter().zip(mv(&d, u)).map(|(p, q)| p + q).collect())),
            Params::new(),
            &IoOptions { states: Some(2.into()), ..names("sys2") },
        )
        .unwrap(),
    );
    let opts = InterconnectOptions {
        connections: Connections::Explicit(vec![
            vec!["sys1.u[1]".into(), "sys2.y[0]".into()],
            vec!["sys2.u[0]".into(), "sys1.y[1]".into()],
        ]),
        inplist: Some(vec![sl(&["sys1.u[0]", "sys1.u[1]"]), sl(&["sys2.u[1]"])]),
        outlist: Some(vec![sl(&["sys1.y[0]", "-sys2.y[0]"]), sl(&["sys2.y[1]"]), sl(&["sys2.u[1]"])]),
        ..Default::default()
    };
    let nl_connect = interconnect(vec![io1.clone(), nl2], &opts).unwrap();
    assert!(nl_connect.to_linear_ic().is_none());
    let ss_connect = nl_connect.linearize_at(&[0.0; 4], &[0.0; 2], 0.0, None, 1e-6).unwrap();
    let io_connect = interconnect(vec![io1, io2], &opts).unwrap().to_linear_ic().unwrap().unwrap().ss;
    // finite-difference linearisation of the nonlinear copy
    assert_mat_close(&io_connect.a, &ss_connect.a, 1e-6, 1e-6, "A");
    assert_mat_close(&io_connect.b, &ss_connect.b, 1e-6, 1e-6, "B");
    assert_mat_close(&io_connect.c, &ss_connect.c, 1e-6, 1e-6, "C");
    assert_mat_close(&io_connect.d, &ss_connect.d, 1e-6, 1e-6, "D");
}

/// iosys_test.py::test_interconnect_name
#[test]
fn test_interconnect_name() {
    let mk = || vec![
        named(-1.0, 1.0, &[&[1.0]], &[&[0.0]], &["u"], &["y"], "g"),
        named(0.0, 10.0, &[&[2.0]], &[&[0.0]], &["e"], &["z"], "k"),
    ];
    let h = interconnect(mk(), &InterconnectOptions { io: io(&["u", "e"], &["y", "z"]), ..Default::default() }).unwrap();
    assert!(h.name().starts_with("sys[") && h.name().ends_with(']'), "{}", h.name());
    let h = interconnect(mk(), &InterconnectOptions {
        io: IoOptions { name: Some("ic_system".into()), ..io(&["u", "e"], &["y", "z"]) },
        ..Default::default()
    })
    .unwrap();
    assert_eq!(h.name(), "ic_system");
}
