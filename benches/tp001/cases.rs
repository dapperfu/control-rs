//! TP-001 benchmark cases: the same inputs and outputs as `tools/bench_python.py`.

use std::hint::black_box;
use std::sync::Arc;

use control_rs::flatsys::{
    BSplineFamily, BasisFamily, BezierFamily, Flat, FlatSystem, FlatTrajectoryOptions, PolyFamily,
    point_to_point,
};
use control_rs::linalg::{eigvals, linspace, logspace};
use control_rs::mateqn::{MateqnOptions, RiccatiOptions};
use control_rs::statefbk::LqrOptions;
use control_rs::timeresp::{ArrayArg, ForcedResponseOptions, StepResponseOptions};
use control_rs::{
    Block, FrequencyResponseOptions, IoOptions, Lti, Mat, Result, SampleSystemOptions, StateSpace,
    InputOutputSystem, System, c2d, c64, care, ctrb, dare, dlqr, dlyap, feedback, frequency_response,
    gram, hankel_singular_values, lqr, lyap, obsv, place, series, ss2tf, stability_margins,
    system_norm, tf2ss,
};
use control_rs::{balanced_reduction, minreal};
use control_rs::SignalSpec;
use control_rs::sysnorm::SystemNormOptions;

use crate::data::{Out, cmat, cset, flat, load_derived, load_ss, load_tf, mat};

/// A prepared case: `run(true)` returns the encoded result, `run(false)` only computes it.
pub type Prepared = Box<dyn Fn(bool) -> Result<Out>>;

const EVAL_W: [f64; 3] = [0.1, 1.0, 10.0];
const SIZES: [usize; 10] = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
const ASV_SIZES: [usize; 5] = [10, 50, 100, 200, 400];
const FLAT_SIZES: [usize; 3] = [8, 10, 12];

/// Purpose: The benchmark set of TP-BENCH-003 plus the ported python-control asv benchmarks.
/// Rationale: One table of names keeps the Rust and Python harnesses in step; `tools/bench_all.py` iterates `bench_python.py list`.
/// Reference: Req: TP-BENCH-001, TP-BENCH-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/benchmarks/scipy_fallback_bench.py, MatrixEquationTiming
/// Reference: python-control/benchmarks/flatsys_bench.py, time_point_to_point
pub fn sizes(case: &str) -> &'static [usize] {
    if case.starts_with("asv_scipy_fallback") {
        &ASV_SIZES
    } else if case.starts_with("asv_flatsys") {
        &FLAT_SIZES
    } else {
        &SIZES
    }
}

fn eye(n: usize) -> Mat<f64> {
    Mat::identity(n, n)
}

fn eye_q(s: &StateSpace) -> Mat<f64> {
    eye(s.nstates()) + &s.b * s.b.transpose()
}

fn ssmats(s: &StateSpace) -> Out {
    vec![
        ("A".into(), flat(&s.a)),
        ("B".into(), flat(&s.b)),
        ("C".into(), flat(&s.c)),
        ("D".into(), flat(&s.d)),
    ]
}

/// Realization-independent fingerprint: poles and G(j w) at EVAL_W.
fn evals(s: &StateSpace) -> Result<Out> {
    let mut out = vec![("set:poles".to_string(), cset(&s.poles()?))];
    for (i, &w) in EVAL_W.iter().enumerate() {
        let (re, im) = cmat(&s.eval_at(c64::new(0.0, w))?);
        out.push((format!("g{i}_re"), re));
        out.push((format!("g{i}_im"), im));
    }
    Ok(out)
}

fn as_ss(sys: System) -> Result<StateSpace> {
    sys.to_ss()
}

fn ss_case<T: 'static>(
    prefix: &str,
    n: usize,
    run: impl Fn(&StateSpace) -> Result<T> + 'static,
    enc: impl Fn(&StateSpace, T) -> Result<Out> + 'static,
) -> Prepared {
    let s = load_ss(prefix, n);
    Box::new(move |encode| {
        let r = run(&s)?;
        if encode { enc(&s, r) } else { black_box(r); Ok(vec![]) }
    })
}

fn x_out(name: &str) -> impl Fn(&StateSpace, Mat<f64>) -> Result<Out> {
    let name = name.to_string();
    move |_, x| Ok(vec![(name.clone(), flat(&x))])
}

/// Purpose: Build the prepared closure for one (case, n), loading inputs outside the timed region.
/// Rationale: Mirrors `CASES` in tools/bench_python.py entry by entry so the results are comparable.
/// Reference: Req: TP-BENCH-002, TP-BENCH-003, plans/20261219_124159_port-python-control-to-rust.md
pub fn prepare(case: &str, n: usize) -> Option<Prepared> {
    let t1000 = linspace(0.0, 10.0, 1000);
    let ric = RiccatiOptions::default();
    let mo = MateqnOptions::default();
    Some(match case {
        "lyap" => ss_case("ss", n, move |s| lyap(s.a.as_ref(), eye_q(s).as_ref(), None, None, &MateqnOptions::default()), x_out("X")),
        "dlyap" => ss_case("dss", n, move |s| dlyap(s.a.as_ref(), eye_q(s).as_ref(), None, None, &MateqnOptions::default()), x_out("X")),
        "care" => ss_case("ss", n, move |s| care(s.a.as_ref(), s.b.as_ref(), eye(s.nstates()).as_ref(), Some(eye(s.ninputs()).as_ref()), None, None, &ric).map(|r| r.0), x_out("X")),
        "dare" => ss_case("dss", n, move |s| dare(s.a.as_ref(), s.b.as_ref(), eye(s.nstates()).as_ref(), eye(s.ninputs()).as_ref(), None, None, &RiccatiOptions::default()).map(|r| r.0), x_out("X")),
        "lqr" => ss_case("ss", n, |s| lqr(s.a.as_ref(), s.b.as_ref(), eye(s.nstates()).as_ref(), eye(s.ninputs()).as_ref(), None, &LqrOptions::default()).map(|r| r.0), x_out("K")),
        "dlqr" => ss_case("dss", n, |s| dlqr(s.a.as_ref(), s.b.as_ref(), eye(s.nstates()).as_ref(), eye(s.ninputs()).as_ref(), None, &LqrOptions::default()).map(|r| r.0), x_out("K")),
        "place" => ss_case("ss", n, |s| {
            let p: Vec<c64> = linspace(1.0, 2.0, s.nstates()).iter().map(|&x| c64::new(-x, 0.0)).collect();
            place(s.a.as_ref(), s.b.as_ref(), &p)
        }, |s, k| Ok(vec![("set:cl_poles".into(), cset(&eigvals((&s.a - &s.b * &k).as_ref())?))])),
        "ctrb" => ss_case("ss", n, |s| ctrb(s.a.as_ref(), s.b.as_ref(), None), x_out("Wc")),
        "obsv" => ss_case("ss", n, |s| obsv(s.a.as_ref(), s.c.as_ref(), None), x_out("Wo")),
        "gram" => ss_case("ss", n, |s| gram(s, "c"), x_out("Wc")),
        "poles" => ss_case("ss", n, |s| s.poles(), |_, v| Ok(vec![("set:poles".into(), cset(&v))])),
        "zeros" => ss_case("ss", n, |s| s.zeros(), |_, v| Ok(vec![("set:zeros".into(), cset(&v))])),
        "ss2tf" => ss_case("ss", n, |s| ss2tf(s, &IoOptions::default()), |_, t| {
            // Coefficients and G(j w) at EVAL_W; bench_all passes either group
            // (CASE_ALT): TB04AD's rank decisions at rounding level can pick
            // different, equally valid minimal row degrees on each side.
            // Reference: plans/20261219_234622_use-rlicot-sb10-and-tb04ad.md
            let f = |p: &Vec<Vec<Vec<f64>>>| p.iter().flatten().flatten().copied().collect();
            let mut out: Out = vec![("num".into(), f(&t.num)), ("den".into(), f(&t.den))];
            let x: Vec<c64> = EVAL_W.iter().map(|&w| c64::new(0.0, w)).collect();
            for (i, g) in t.horner(&x).iter().enumerate() {
                let (re, im) = cmat(g);
                out.push((format!("g{i}_re"), re));
                out.push((format!("g{i}_im"), im));
            }
            Ok(out)
        }),
        "tf2ss" => {
            let t = load_tf(n);
            Box::new(move |encode| {
                let r = tf2ss(&t, &IoOptions::default())?;
                if encode { evals(&r) } else { black_box(r); Ok(vec![]) }
            })
        }
        "c2d" => ss_case("ss", n, |s| c2d(&System::Ss(s.clone()), 0.1, &SampleSystemOptions::default()).and_then(as_ss), |_, r| Ok(ssmats(&r))),
        "minreal" => ss_case("ss", n, |s| minreal(&System::Ss(s.clone()), None, false).and_then(as_ss), |_, r| evals(&r)),
        "hankel_singular_values" => ss_case("ss", n, hankel_singular_values, |_, v| Ok(vec![("hsv".into(), v)])),
        "balanced_reduction" => ss_case("ss", n, |s| balanced_reduction(s, &[(s.nstates() / 2).max(1)], "truncate", None), |_, r| evals(&r[0])),
        "frequency_response" => ss_case("ss", n, |s| {
            let opts = FrequencyResponseOptions { omega: Some(logspace(-2.0, 2.0, 1000)), ..Default::default() };
            frequency_response(s, &opts)
        }, |_, r| {
            let it = || r.fresp.iter().flatten().flatten();
            Ok(vec![("fresp_re".into(), it().map(|z| z.re).collect()), ("fresp_im".into(), it().map(|z| z.im).collect())])
        }),
        "step_response" => ss_case("ss", n, move |s| control_rs::timeresp::step_response(&System::Ss(s.clone()), Some(&t1000), &StepResponseOptions::default()), |_, r| Ok(vec![("y".into(), r.y.data)])),
        "forced_response" => {
            let t = t1000.clone();
            ss_case("ss", n, move |s| {
                let u: Vec<Vec<f64>> = (0..s.ninputs()).map(|_| t.iter().map(|x| x.sin()).collect()).collect();
                let opts = ForcedResponseOptions { inputs: ArrayArg::Vec2(u), ..Default::default() };
                control_rs::timeresp::forced_response(&System::Ss(s.clone()), Some(&t), &opts)
            }, |_, r| Ok(vec![("y".into(), r.y.data)]))
        }
        "system_norm_h2" => ss_case("ss", n, |s| system_norm(&System::Ss(s.clone()), 2.0, &quiet_norm()), |_, v| Ok(vec![("norm".into(), vec![v])])),
        "system_norm_hinf" => ss_case("ss", n, |s| system_norm(&System::Ss(s.clone()), f64::INFINITY, &quiet_norm()), |_, v| Ok(vec![("norm".into(), vec![v])])),
        "stability_margins" => ss_case("ss", n, |s| {
            let siso = s.subsystem(&[0], &[0])?;
            stability_margins(&siso, &Default::default())
        }, |_, m| Ok(vec![("margins".into(), vec![m.gm, m.pm, m.sm, m.wpc, m.wgc, m.wms])])),
        "feedback" => ss_case("ss", n, |s| {
            let b = Block::Sys(System::Ss(s.clone()));
            feedback(&b, &b, -1.0, &IoOptions::default()).and_then(as_ss)
        }, |_, r| Ok(ssmats(&r))),
        "series" => ss_case("ss", n, |s| {
            let sys = System::Ss(s.clone());
            series(&[sys.clone(), sys], &IoOptions::default()).and_then(as_ss)
        }, |_, r| Ok(ssmats(&r))),
        c if c.starts_with("asv_scipy_fallback_") => asv_matrix_equation(&c["asv_scipy_fallback_".len()..], n, mo)?,
        c if c.starts_with("asv_flatsys_point_to_point_") => asv_point_to_point(&c["asv_flatsys_point_to_point_".len()..], n)?,
        _ => return None,
    })
}

fn quiet_norm() -> SystemNormOptions {
    SystemNormOptions { print_warning: false, ..Default::default() }
}

/// Purpose: Port of python-control/benchmarks/scipy_fallback_bench.py `MatrixEquationTiming`.
/// Rationale: The problems are generated once by numpy (`bench_python.py gen`) so both sides solve the same equations.
/// Reference: Req: TP-BENCH-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/benchmarks/scipy_fallback_bench.py, MatrixEquationTiming
fn asv_matrix_equation(routine: &str, n: usize, mo: MateqnOptions) -> Option<Prepared> {
    let d = load_derived(&format!("asv_{routine}_n{n}.json"));
    let (a, q) = (mat(&d["A"]), mat(&d["Q"]));
    let other = mat(d.get("E").or(d.get("C"))?);
    let routine = routine.to_string();
    Some(Box::new(move |encode| {
        let x = match routine.as_str() {
            "gen_cont_lyap" => lyap(a.as_ref(), q.as_ref(), None, Some(other.as_ref()), &mo)?,
            "gen_disc_lyap" => dlyap(a.as_ref(), q.as_ref(), None, Some(other.as_ref()), &mo)?,
            _ => dlyap(a.as_ref(), q.as_ref(), Some(other.as_ref()), None, &mo)?,
        };
        Ok(if encode { vec![("X".into(), flat(&x))] } else { black_box(x); vec![] })
    }))
}

/// Kinematic car of python-control/benchmarks/flatsys_bench.py as a flat system.
fn vehicle() -> Result<FlatSystem> {
    let get = |p: &control_rs::nlsys::Params, k: &str, d: f64| p.get(k).copied().unwrap_or(d);
    let update = Arc::new(move |_t: f64, x: &[f64], u: &[f64], p: &control_rs::nlsys::Params| {
        let (l, phimax) = (get(p, "wheelbase", 3.0), get(p, "maxsteer", 0.5));
        let phi = u[1].clamp(-phimax, phimax);
        vec![x[2].cos() * u[0], x[2].sin() * u[0], (u[0] / l) * phi.tan()]
    });
    let output = Arc::new(|_t: f64, x: &[f64], _u: &[f64], _p: &control_rs::nlsys::Params| x.to_vec());
    let forward = Arc::new(move |x: &[f64], u: &[f64], p: &control_rs::nlsys::Params| {
        let b = get(p, "wheelbase", 3.0);
        let thdot = (u[0] / b) * u[1].tan();
        vec![
            vec![x[0], u[0] * x[2].cos(), -u[0] * thdot * x[2].sin()],
            vec![x[1], u[0] * x[2].sin(), u[0] * thdot * x[2].cos()],
        ]
    });
    let reverse = Arc::new(move |z: &[Vec<f64>], p: &control_rs::nlsys::Params| {
        let b = get(p, "wheelbase", 3.0);
        let th = z[1][1].atan2(z[0][1]);
        let v = z[0][1] * th.cos() + z[1][1] * th.sin();
        let thdot_v = z[1][2] * th.cos() - z[0][2] * th.sin();
        (vec![z[0][0], z[1][0], th], vec![v, thdot_v.atan2(v * v / b)])
    });
    let names = |v: &[&str]| Some(SignalSpec::Names(v.iter().map(|s| s.to_string()).collect()));
    let opts = IoOptions {
        inputs: names(&["v", "delta"]),
        outputs: names(&["x", "y", "theta"]),
        states: names(&["x", "y", "theta"]),
        ..Default::default()
    };
    FlatSystem::new(forward, reverse, Some(update), Some(output), Default::default(), &opts)
}

/// Purpose: Port of python-control/benchmarks/flatsys_bench.py `time_point_to_point`.
/// Rationale: Without a cost the trajectory is a least-squares fit, so both implementations compute the same coefficients.
/// Reference: Req: TP-BENCH-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/benchmarks/flatsys_bench.py, time_point_to_point
fn asv_point_to_point(basis_name: &str, size: usize) -> Option<Prepared> {
    let tf = 10.0;
    let basis: Arc<dyn BasisFamily> = match basis_name {
        "poly" => Arc::new(PolyFamily::new(size, tf)),
        "bezier" => Arc::new(BezierFamily::new(size, tf)),
        _ => Arc::new(BSplineFamily::new(&[0.0, tf / 2.0, tf], &[size], None, None).ok()?),
    };
    let sys: Arc<dyn Flat> = Arc::new(vehicle().ok()?);
    let opts = FlatTrajectoryOptions { basis: Some(basis), ..Default::default() };
    Some(Box::new(move |encode| {
        let traj = point_to_point(sys.clone(), &[tf], &[0., -2., 0.], &[10., 0.], &[100., 2., 0.], &[10., 0.], &opts)?;
        if !encode {
            black_box(traj);
            return Ok(vec![]);
        }
        let (x, u) = traj.eval(&linspace(0.0, tf, 10))?;
        Ok(vec![("x".into(), x.concat()), ("u".into(), u.concat())])
    }))
}
