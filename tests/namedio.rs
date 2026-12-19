//! Port of python-control/control/tests/namedio_test.py.
//! Requirements: SRS-IOSYS-001, SRS-IOSYS-002, SRS-IOSYS-008, SRS-STATESP-008, SRS-STATESP-009, SRS-NLSYS-007.

use std::sync::Arc;

use control_rs::linalg::{Mat, c64, mat as m};
use control_rs::nlsys::DynSys;
use control_rs::nlsys::interconnect::{Connections, InterconnectOptions, Spec};
use control_rs::*;

fn names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}{i}")).collect()
}

fn rss_named(states: SignalSpec, outputs: SignalSpec, inputs: SignalSpec, name: Option<&str>, sp: bool, seed: u64) -> StateSpace {
    let n = |s: &SignalSpec| match s {
        SignalSpec::Count(k) => *k,
        SignalSpec::Names(v) => v.len(),
    };
    rss(
        n(&states),
        n(&outputs),
        n(&inputs),
        &RssOptions {
            strictly_proper: sp,
            seed: Some(seed),
            io: IoOptions {
                name: name.map(String::from),
                inputs: Some(inputs),
                outputs: Some(outputs),
                states: Some(states),
                dt: None,
            },
        },
    )
    .unwrap()
}

#[test]
fn test_named_ss() {
    let s = rss(2, 2, 2, &RssOptions { seed: Some(1), ..Default::default() }).unwrap();
    assert_eq!(s.input_labels(), &["u[0]", "u[1]"]);
    assert_eq!(s.output_labels(), &["y[0]", "y[1]"]);
    assert_eq!(s.state_labels(), &["x[0]", "x[1]"]);
    // generic names come from a process-wide counter (python resets it)
    let g = ss(s.a.clone(), s.b.clone(), s.c.clone(), s.d.clone(), &IoOptions::default()).unwrap();
    assert!(g.name().starts_with("sys["));
    let k = &g.name()[4..g.name().len() - 1];
    assert!(k.parse::<usize>().is_ok());
    assert_eq!(
        iosys_repr(&g, Some("info")).unwrap(),
        format!("<StateSpace {}: ['u[0]', 'u[1]'] -> ['y[0]', 'y[1]']>", g.name())
    );
    let o = IoOptions {
        name: Some("system".into()),
        inputs: Some(SignalSpec::from(["u1", "u2"])),
        outputs: Some(SignalSpec::from(["y1", "y2"])),
        states: Some(SignalSpec::from(["x1", "x2"])),
        dt: None,
    };
    let s2 = ss(s.a.clone(), s.b.clone(), s.c.clone(), s.d.clone(), &o).unwrap();
    assert_eq!(s2.name(), "system");
    assert_eq!(s2.input_labels(), &["u1", "u2"]);
    assert_eq!(s2.output_labels(), &["y1", "y2"]);
    assert_eq!(s2.state_labels(), &["x1", "x2"]);
    assert_eq!(iosys_repr(&s2, Some("info")).unwrap(), "<StateSpace system: ['u1', 'u2'] -> ['y1', 'y2']>");
    let r = rss_named(
        SignalSpec::from(["x1", "x2", "x3"]),
        SignalSpec::from(["y1", "y2"]),
        SignalSpec::from("u1"),
        Some("random"),
        false,
        2,
    );
    assert_eq!(r.name(), "random");
    assert_eq!(r.input_labels(), &["u1"]);
    assert_eq!(r.output_labels(), &["y1", "y2"]);
    assert_eq!(r.state_labels(), &["x1", "x2", "x3"]);
    assert_eq!(iosys_repr(&r, Some("info")).unwrap(), "<StateSpace random: ['u1'] -> ['y1', 'y2']>");
}

type Keyworded<'a> = &'a dyn Fn(&IoOptions) -> Box<dyn InputOutputSystem>;
type Convert<'a> = Option<&'a dyn Fn(&IoOptions) -> (StateSpace, TransferFunction)>;

/// Check generic labels, renaming, keyword naming and conversions of one system.
fn io_naming(sys_g: &mut dyn InputOutputSystem, keyworded: Keyworded, convert: Convert) {
    let (m_, p_, n_) = (sys_g.ninputs(), sys_g.noutputs(), sys_g.nstates());
    assert!(sys_g.name().starts_with("sys["));
    assert_eq!(sys_g.input_labels().to_vec(), control_rs::iosys::generic_labels("u", m_));
    assert_eq!(sys_g.output_labels().to_vec(), control_rs::iosys::generic_labels("y", p_));
    assert_eq!(sys_g.state_labels().to_vec(), control_rs::iosys::generic_labels("x", n_));
    let (il, ol, sl) = (names("u", m_), names("y", p_), names("x", n_));
    sys_g.set_inputs(SignalSpec::Names(il.clone()), "u").unwrap();
    assert_eq!(sys_g.input_labels(), &il[..]);
    sys_g.set_outputs(SignalSpec::Names(ol.clone()), "y").unwrap();
    assert_eq!(sys_g.output_labels(), &ol[..]);
    sys_g.set_states(SignalSpec::Names(sl.clone()), "x").unwrap();
    assert_eq!(sys_g.state_labels(), &sl[..]);
    sys_g.set_name("sys").unwrap();
    let o = IoOptions {
        name: Some("mysys".into()),
        inputs: Some(SignalSpec::Names(il.clone())),
        outputs: Some(SignalSpec::Names(ol.clone())),
        states: if n_ > 0 { Some(SignalSpec::Names(sl.clone())) } else { None },
        dt: None,
    };
    let k = keyworded(&o);
    assert_eq!(k.name(), "mysys");
    assert_eq!(k.input_labels(), &il[..]);
    assert_eq!(k.output_labels(), &ol[..]);
    assert_eq!(k.state_labels(), &sl[..]);
    if let Some(conv) = convert {
        // ss(sys_r) / tf(sys_r) keep the labels
        let (s, t) = conv(&IoOptions::default());
        for x in [&s as &dyn InputOutputSystem, &t] {
            assert_eq!(x.input_labels(), &il[..]);
            assert_eq!(x.output_labels(), &ol[..]);
        }
        let o = IoOptions {
            name: Some("new".into()),
            inputs: Some(SignalSpec::Names(il.clone())),
            outputs: Some(SignalSpec::Names(ol.clone())),
            ..Default::default()
        };
        let (s, t) = conv(&o);
        for x in [&s as &dyn InputOutputSystem, &t] {
            assert_eq!(x.name(), "new");
            assert_eq!(x.input_labels(), &il[..]);
        }
    }
}

#[test]
fn test_io_naming() {
    // rss / drss
    for (n, p, mm, disc) in [(4, 1, 1, false), (3, 2, 1, false), (4, 1, 1, true), (3, 2, 1, true)] {
        let f = move |o: &IoOptions| {
            let ro = RssOptions { seed: Some(3), io: o.clone(), ..Default::default() };
            if disc { drss(n, p, mm, &ro).unwrap() } else { rss(n, p, mm, &ro).unwrap() }
        };
        let mut g = f(&IoOptions::default());
        let r = g.clone();
        let conv = move |o: &IoOptions| {
            let mut r2 = r.clone();
            r2.set_inputs(SignalSpec::Names(names("u", mm)), "u").unwrap();
            r2.set_outputs(SignalSpec::Names(names("y", p)), "y").unwrap();
            (
                ss_from(&System::Ss(r2.clone()), o).unwrap(),
                control_rs::xferfcn::tf_from(&System::Ss(r2), o).unwrap(),
            )
        };
        io_naming(&mut g, &move |o| Box::new(f(o)), Some(&conv));
    }
    // FRD
    let fr = |o: &IoOptions| {
        frd(vec![vec![vec![c64::new(1., 0.), c64::new(2., 0.), c64::new(3., 0.)]]], vec![1., 2., 3.], false, o).unwrap()
    };
    io_naming(&mut fr(&IoOptions::default()), &move |o| Box::new(fr(o)), None);
    // NonlinearIOSystem
    let nl = |o: &IoOptions| {
        let mut o = o.clone();
        o.inputs.get_or_insert(SignalSpec::Count(2));
        o.outputs.get_or_insert(SignalSpec::Count(2));
        o.states.get_or_insert(SignalSpec::Count(2));
        nlsys(Some(control_rs::nlsys::sysfn(|_t, x, _u, _p| x.iter().map(|v| -v).collect())), None, Default::default(), &o)
            .unwrap()
    };
    io_naming(&mut nl(&IoOptions::default()), &move |o| Box::new(nl(o)), None);
    // ss / StateSpace (dynamic and static)
    for (a, b, c, d) in [
        (m(&[&[1., 2.], &[3., 4.]]).unwrap(), m(&[&[0.], &[1.]]).unwrap(), m(&[&[1., 0.]]).unwrap(), Mat::zeros(1, 1)),
        (Mat::zeros(0, 0), Mat::zeros(0, 0), Mat::zeros(0, 0), m(&[&[3.]]).unwrap()),
    ] {
        let mk = move |o: &IoOptions| ss(a.clone(), b.clone(), c.clone(), d.clone(), o).unwrap();
        let g = mk(&IoOptions::default());
        let conv = move |o: &IoOptions| {
            let mut r2 = g.clone();
            r2.set_inputs(SignalSpec::Names(names("u", 1)), "u").unwrap();
            r2.set_outputs(SignalSpec::Names(names("y", 1)), "y").unwrap();
            (
                ss_from(&System::Ss(r2.clone()), o).unwrap(),
                control_rs::xferfcn::tf_from(&System::Ss(r2), o).unwrap(),
            )
        };
        io_naming(&mut mk(&IoOptions::default()), &move |o| Box::new(mk(o)), Some(&conv));
    }
    // tf / TransferFunction (dynamic and static)
    for (num, den) in [(vec![1., 2.], vec![3., 4., 5.]), (vec![2.], vec![3.])] {
        let mk = move |o: &IoOptions| tf(vec![vec![num.clone()]], vec![vec![den.clone()]], o).unwrap();
        let g = mk(&IoOptions::default());
        assert!(g.name().starts_with("sys["));
        let conv = move |o: &IoOptions| {
            let mut r2 = g.clone();
            r2.set_inputs(SignalSpec::Names(names("u", 1)), "u").unwrap();
            r2.set_outputs(SignalSpec::Names(names("y", 1)), "y").unwrap();
            r2.set_name("sys").unwrap();
            let s = ss_from(&System::Tf(r2.clone()), o).unwrap();
            if o.name.is_none() {
                assert_ne!(s.name(), r2.name());
            }
            (s, control_rs::xferfcn::tf_from(&System::Tf(r2), o).unwrap())
        };
        io_naming(&mut mk(&IoOptions::default()), &move |o| Box::new(mk(o)), Some(&conv));
    }
}

#[test]
fn test_init_namedif() {
    let s = rss(2, 1, 1, &RssOptions { seed: Some(4), ..Default::default() }).unwrap();
    let o = IoOptions {
        name: Some("new".into()),
        inputs: Some("u".into()),
        outputs: Some("y".into()),
        ..Default::default()
    };
    let n = ss_from(&System::Ss(s), &o).unwrap();
    assert_eq!(n.name(), "new");
    assert_eq!(n.input_labels(), &["u"]);
    assert_eq!(n.output_labels(), &["y"]);
}

#[test]
fn test_convert_to_statespace() {
    let named = IoOptions { name: Some("sys".into()), inputs: Some("u".into()), outputs: Some("y".into()), dt: None, states: None };
    let r = rss(2, 1, 1, &RssOptions { seed: Some(5), ..Default::default() }).unwrap();
    let t = control_rs::xferfcn::tf_from(&System::Ss(r), &named).unwrap();
    let ts = tf(
        vec![vec![vec![1.]]],
        vec![vec![vec![2.]]],
        &IoOptions { name: Some("sys_static".into()), ..named.clone() },
    )
    .unwrap();
    for (sys, nm) in [(&t, "sys$converted"), (&ts, "sys_static$converted")] {
        let n = ss_from(&System::Tf(sys.clone()), &IoOptions::default()).unwrap();
        assert_eq!(n.name(), nm);
        assert_eq!(n.input_labels(), &["u"]);
        assert_eq!(n.output_labels(), &["y"]);
        let n = ss_from(&System::Tf(sys.clone()), &IoOptions { name: Some("new".into()), ..named.clone() }).unwrap();
        assert_eq!(n.name(), "new");
        assert_eq!(n.input_labels(), &["u"]);
        assert_eq!(n.output_labels(), &["y"]);
    }
    let n = ss_from(&System::Tf(t), &IoOptions { states: Some(SignalSpec::from(["x1", "x2"])), ..named }).unwrap();
    assert_eq!(n.state_labels(), &["x1", "x2"]);
    assert_eq!(n.input_labels(), &["u"]);
}

#[test]
fn test_find_signals() {
    let s = rss_named(
        SignalSpec::from(["x[1]", "x[2]", "x[3]", "x[4]", "x4", "x5"]),
        SignalSpec::from(["y[0]", "y[1]", "y[2]", "z[0]", "z1"]),
        SignalSpec::from(["u[0]", "u[1]", "u[2]", "v[0]", "v[1]"]),
        Some("sys"),
        false,
        6,
    );
    let st = |v: &[&str]| s.find_states(v);
    assert_eq!(st(&["x[1]"]), Some(vec![0]));
    assert_eq!(st(&["x"]), Some(vec![0, 1, 2, 3]));
    assert_eq!(st(&["x4"]), Some(vec![4]));
    assert_eq!(st(&["x4", "x5"]), Some(vec![4, 5]));
    assert_eq!(st(&["x", "x5"]), Some(vec![0, 1, 2, 3, 5]));
    assert_eq!(st(&["x[2:]"]), Some(vec![1, 2, 3]));
    let i = |v: &[&str]| s.find_inputs(v);
    assert_eq!(i(&["u[1]"]), Some(vec![1]));
    assert_eq!(i(&["u"]), Some(vec![0, 1, 2]));
    assert_eq!(i(&["v"]), Some(vec![3, 4]));
    assert_eq!(i(&["u", "v"]), Some(vec![0, 1, 2, 3, 4]));
    assert_eq!(i(&["u[1:]", "v"]), Some(vec![1, 2, 3, 4]));
    assert_eq!(i(&["u", "v[:1]"]), Some(vec![0, 1, 2, 3]));
    let o = |v: &[&str]| s.find_outputs(v);
    assert_eq!(o(&["y[1]"]), Some(vec![1]));
    assert_eq!(o(&["y"]), Some(vec![0, 1, 2]));
    assert_eq!(o(&["z"]), Some(vec![3]));
    assert_eq!(o(&["y", "z"]), Some(vec![0, 1, 2, 3]));
    assert_eq!(o(&["y[1:]", "z"]), Some(vec![1, 2, 3]));
    assert_eq!(o(&["y", "z[:1]"]), Some(vec![0, 1, 2, 3]));
}

#[test]
fn test_invalid_signal_names() {
    let r = rss(4, 1, 1, &RssOptions { io: IoOptions { inputs: Some("input.signal".into()), ..Default::default() }, ..Default::default() });
    match r {
        Err(Error::Value(e)) => assert!(e.contains("invalid signal name"), "{e}"),
        other => panic!("{other:?}"),
    }
    let r = rss(4, 1, 1, &RssOptions { io: IoOptions::named("system.subsys"), ..Default::default() });
    match r {
        Err(Error::Value(e)) => assert!(e.contains("invalid system name"), "{e}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn test_negative_system_spec() {
    let s1 = rss_named(SignalSpec::Count(2), SignalSpec::Count(1), SignalSpec::Count(1), Some("sys1"), true, 8);
    let s2 = rss_named(SignalSpec::Count(2), SignalSpec::Count(1), SignalSpec::Count(1), Some("sys2"), true, 9);
    let list = || vec![Arc::new(s1.clone()) as DynSys, Arc::new(s2.clone())];
    let negsig = interconnect(
        list(),
        &InterconnectOptions {
            inplist: Some(vec![Spec::from(("sys1", "u[0]")).into()]),
            outlist: Some(vec![Spec::from(("sys2", "y[0]")).into()]),
            connections: Connections::Explicit(vec![
                vec![("sys2", "u[0]").into(), ("sys1", "y[0]").into()],
                vec![("sys1", "u[0]").into(), ("sys2", "-y[0]").into()],
            ]),
            ..Default::default()
        },
    )
    .unwrap();
    let negsys = interconnect(
        list(),
        &InterconnectOptions {
            inplist: Some(vec!["sys1".into()]),
            outlist: Some(vec!["sys2".into()]),
            connections: Connections::Explicit(vec![
                vec!["sys2".into(), "sys1".into()],
                vec!["sys1".into(), "-sys2".into()],
            ]),
            ..Default::default()
        },
    )
    .unwrap();
    let a = negsig.to_linear_ic().unwrap().unwrap();
    let b = negsys.to_linear_ic().unwrap().unwrap();
    for (x, y) in [(&a.ss.a, &b.ss.a), (&a.ss.b, &b.ss.b), (&a.ss.c, &b.ss.c), (&a.ss.d, &b.ss.d)] {
        assert_eq!(x, y);
    }
}
