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

/// test_interconnect_exceptions: the docstring example (tf blocks are
/// converted to state space as python does internally). The TypeError
/// cases (unknown keywords, missing summing_junction inputs) are compile
/// errors with typed Options structs and a required `inputs` argument.
#[test]
fn test_interconnect_exceptions() {
    use control_rs::statesp::tf2ss;
    use control_rs::xferfcn::tf_siso;
    let p = tf2ss(&tf_siso(&[1.0], &[1.0, 0.0], &io(&["u"], &["y"])).unwrap(), &IoOptions::default()).unwrap();
    let c = tf2ss(&tf_siso(&[10.0], &[1.0, 1.0], &io(&["e"], &["u"])).unwrap(), &IoOptions::default()).unwrap();
    let sum = summing_junction(SignalSpec::from(["r", "-y"]), Some("e"), None, None, None).unwrap();
    let t = interconnect(vec![Arc::new(p), Arc::new(c), Arc::new(sum)], &InterconnectOptions { io: io(&["r"], &["y"]), ..Default::default() }).unwrap();
    assert_eq!((t.ninputs(), t.noutputs(), t.nstates()), (1, 1, 2));
}

/// test_interconnect_zero_input_one_output
#[test]
fn test_interconnect_zero_input_one_output() {
    use control_rs::iosys::Timebase;
    let plant = ss(m(&[&[1.0, 1.0], &[0.0, -2.0]]), m(&[&[0.0], &[1.0]]), m(&[&[1.0, 0.0]]), m(&[&[0.0]]), &IoOptions { name: Some("plant".into()), ..io(&["u"], &["y"]) })
        .unwrap()
        .with_dt(Timebase::DiscreteUnspecified);
    let ctrl = ss(m(&[&[2.25, 1.0], &[-5.0, -0.5]]), m(&[&[-1.25], &[4.5]]), m(&[&[-0.5, 1.5]]), m(&[&[0.0]]), &IoOptions { name: Some("controller".into()), ..io(&["y"], &["u"]) })
        .unwrap()
        .with_dt(Timebase::DiscreteUnspecified);
    let sys = interconnect(vec![Arc::new(plant), Arc::new(ctrl)], &InterconnectOptions { outlist: Some(vec!["y".into()]), ..Default::default() }).unwrap();
    assert_eq!(sys.ninputs(), 0);
    assert_eq!(sys.noutputs(), 1);
    assert_eq!(sys.to_linear_ic().unwrap().unwrap().ss.d.shape(), (1, 0));
}

fn tsig(s: &str, idx: &[usize], g: Option<f64>) -> Spec {
    Spec::Tuple(SysSpec::Name(s.into()), Some(SigSpec::Indices(idx.to_vec())), g)
}

/// test_interconnect_partial_feedback (all parametrized cases)
#[test]
fn test_interconnect_partial_feedback() {
    use control_rs::statesp::{RssOptions, rss};
    let names4 = |p: &str| SignalSpec::from([format!("{p}[0]"), format!("{p}[1]"), format!("{p}[2]"), format!("{p}[3]")].to_vec());
    let mk = |pin: SignalSpec, pout: SignalSpec| -> (DynSys, DynSys) {
        let p = rss(6, 4, 4, &RssOptions { strictly_proper: true, seed: Some(11), io: IoOptions { inputs: Some(pin), outputs: Some(pout), name: Some("P".into()), ..Default::default() } }).unwrap();
        let c = rss(4, 2, 2, &RssOptions { seed: Some(12), io: IoOptions::named("C"), ..Default::default() }).unwrap();
        (Arc::new(c), Arc::new(p))
    };
    let partial = |c: DynSys, p: DynSys| {
        let t = |s: usize, i: usize| -> Spec { (s, i).into() };
        interconnect(vec![c, p], &InterconnectOptions {
            connections: Connections::Explicit(vec![
                vec![t(1, 2), t(0, 0)],
                vec![t(1, 3), t(0, 1)],
                vec![t(0, 0), (1usize, 2usize, -1.0).into()],
                vec![t(0, 1), (1usize, 3usize, -1.0).into()],
            ]),
            inplist: Some([t(0, 0), t(0, 1), t(1, 0), t(1, 1)].map(SpecList::One).to_vec()),
            outlist: Some([t(1, 0), t(1, 1), t(1, 2), t(1, 3), t(0, 0), t(0, 1)].map(SpecList::One).to_vec()),
            ..Default::default()
        })
        .unwrap()
        .to_linear_ic()
        .unwrap()
        .unwrap()
        .ss
    };
    let s = |v: &str| Spec::from(v);
    type Case = (bool, Vec<Vec<Spec>>, Vec<SpecList>, Vec<SpecList>);
    let idx_conn = || vec![vec![tsig("P", &[2, 3], None), tsig("C", &[0, 1], None)], vec![tsig("C", &[0, 1], None), tsig("P", &[2, 3], Some(-1.0))]];
    let base_conn = || vec![vec![s("P.u"), s("C.y")], vec![s("C.u"), s("-P.y")]];
    let cases: Vec<Case> = vec![
        (true, idx_conn(), vec![tsig("C", &[0, 1], None).into(), tsig("P", &[0, 1], None).into()], vec![tsig("P", &[0, 1, 2, 3], None).into(), tsig("C", &[0, 1], None).into()]),
        (true, idx_conn(), vec![s("C").into(), tsig("P", &[0, 1], None).into()], vec![s("P").into(), s("C").into()]),
        (
            false,
            vec![vec![s("P.u[2:4]"), s("C.y[:]")], vec![s("C.u"), s("-P.y[2:]")]],
            vec![s("C").into(), s("P.u[:2]").into()],
            vec![s("P.y[:]").into(), s("P.u[2:]").into()],
        ),
        (true, base_conn(), vec![s("C.u").into(), s("P.w").into()], vec![s("P.z").into(), s("P.y").into(), s("C.y").into()]),
        (true, base_conn(), vec![s("C.u").into(), s("P.w").into()], vec![s("P.z").into(), s("P.y").into(), s("P.u").into()]),
    ];
    for (k, (named_io, conns, inp, out)) in cases.into_iter().enumerate() {
        let (pin, pout) = if named_io {
            (SignalSpec::from(["w[0]", "w[1]", "u[0]", "u[1]"]), SignalSpec::from(["z[0]", "z[1]", "y[0]", "y[1]"]))
        } else {
            (names4("u"), names4("y"))
        };
        let (c, p) = mk(pin, pout);
        let want = partial(c.clone(), p.clone());
        let got = interconnect(vec![c, p], &InterconnectOptions {
            connections: Connections::Explicit(conns),
            inplist: Some(inp),
            outlist: Some(out),
            ..Default::default()
        })
        .unwrap_or_else(|e| panic!("case {k}: {e}"))
        .to_linear_ic()
        .unwrap()
        .unwrap()
        .ss;
        assert_mat_close(&got.a, &want.a, RTOL, ATOL, "A");
        assert_mat_close(&got.b, &want.b, RTOL, ATOL, "B");
        assert_mat_close(&got.c, &want.c, RTOL, ATOL, "C");
        assert_mat_close(&got.d, &want.d, RTOL, ATOL, "D");
    }
}

/// test_interconnect_rewrite: base names in inputs/outputs expand to all
/// matching signals.
#[test]
fn test_interconnect_rewrite() {
    use control_rs::statesp::{RssOptions, rss};
    let sys = rss(2, 5, 6, &RssOptions {
        strictly_proper: true,
        io: IoOptions {
            name: Some("sys".into()),
            inputs: Some(SignalSpec::from(["u[0]", "u[1]", "v[0]", "v[1]", "w[0]", "w[1]"])),
            outputs: Some(SignalSpec::from(["y[0]", "y[1]", "z[0]", "z[1]", "z[2]"])),
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let ic = interconnect(vec![Arc::new(sys)], &InterconnectOptions {
        connections: Connections::Explicit(vec![vec!["sys.v".into(), "sys.y".into()]]),
        io: io(&["u", "w"], &["y", "z"]),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(ic.input_labels(), ["u[0]", "u[1]", "w[0]", "w[1]"]);
}

/// test_parallel_interconnect
#[test]
fn test_parallel_interconnect() {
    use control_rs::statesp::{RssOptions, rss};
    let s1 = rss(2, 1, 1, &RssOptions { io: IoOptions::named("S1"), ..Default::default() }).unwrap();
    let s2 = rss(2, 1, 1, &RssOptions { io: IoOptions::named("S2"), ..Default::default() }).unwrap();
    let bd = s1.add(&s2).unwrap();
    let ic = interconnect(vec![Arc::new(s1), Arc::new(s2)], &InterconnectOptions {
        inplist: Some(vec![sl(&["S1.u[0]", "S2.u[0]"])]),
        outlist: Some(vec![sl(&["S1.y[0]", "S2.y[0]"])]),
        ..Default::default()
    })
    .unwrap()
    .to_linear_ic()
    .unwrap()
    .unwrap()
    .ss;
    assert_mat_close(&ic.a, &bd.a, RTOL, ATOL, "A");
    assert_mat_close(&ic.b, &bd.b, RTOL, ATOL, "B");
    assert_mat_close(&ic.c, &bd.c, RTOL, ATOL, "C");
    assert_mat_close(&ic.d, &bd.d, RTOL, ATOL, "D");
}
