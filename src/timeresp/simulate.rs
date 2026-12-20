//! Linear system simulation: forced, step, initial and impulse responses.

use faer::Mat;

use super::data::{NdArray, TimeResponseData, TimeResponseDataOptions, TimeResponseList};
use super::timevec::{default_time_vector, default_time_vector_list};
use crate::config;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::expm;
use crate::lti::System;
use crate::statesp::StateSpace;

/// Purpose: Scalar-or-array argument (`inputs`, `initial_state`), as accepted by python's `_check_convert_array`.
/// Rationale: Python broadcasts scalars to the required shape; the enum keeps both forms.
/// Reference: Req: SRS-TIMERESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, _check_convert_array
#[derive(Debug, Clone, PartialEq)]
pub enum ArrayArg {
    /// Scalar broadcast to the required shape.
    Scalar(f64),
    /// 1-D array.
    Vec1(Vec<f64>),
    /// 2-D array (rows).
    Vec2(Vec<Vec<f64>>),
}

impl Default for ArrayArg {
    fn default() -> Self {
        ArrayArg::Scalar(0.0)
    }
}

impl From<f64> for ArrayArg {
    fn from(v: f64) -> Self {
        ArrayArg::Scalar(v)
    }
}
impl From<Vec<f64>> for ArrayArg {
    fn from(v: Vec<f64>) -> Self {
        ArrayArg::Vec1(v)
    }
}
impl From<&[f64]> for ArrayArg {
    fn from(v: &[f64]) -> Self {
        ArrayArg::Vec1(v.to_vec())
    }
}
impl From<Vec<Vec<f64>>> for ArrayArg {
    fn from(v: Vec<Vec<f64>>) -> Self {
        ArrayArg::Vec2(v)
    }
}

impl ArrayArg {
    fn is_zero_scalar(&self) -> bool {
        matches!(self, ArrayArg::Scalar(v) if *v == 0.0)
    }
    fn shape(&self) -> Vec<usize> {
        match self {
            ArrayArg::Scalar(_) => vec![],
            ArrayArg::Vec1(v) => vec![v.len()],
            ArrayArg::Vec2(v) => vec![v.len(), v.first().map_or(0, |r| r.len())],
        }
    }
    fn transposed(&self) -> ArrayArg {
        match self {
            ArrayArg::Vec2(v) => {
                let nc = v.first().map_or(0, |r| r.len());
                ArrayArg::Vec2((0..nc).map(|j| v.iter().map(|r| r[j]).collect()).collect())
            }
            o => o.clone(),
        }
    }
}

fn fmt_shape(s: &[Option<usize>]) -> String {
    let parts: Vec<String> = s.iter().map(|d| d.map_or("'any'".to_string(), |n| n.to_string())).collect();
    if parts.len() == 1 { format!("({},)", parts[0]) } else { format!("({})", parts.join(", ")) }
}

/// Check `arg` against legal shapes and return it as rows (1-D results are a single row).
fn check_convert(arg: &ArrayArg, legal: &[Vec<Option<usize>>], msg: &str) -> Result<Vec<Vec<f64>>> {
    if let ArrayArg::Scalar(v) = arg {
        let s = &legal[0];
        let dims: Vec<usize> = s.iter().map(|d| d.unwrap_or(1)).collect();
        return Ok(match dims.len() {
            1 => vec![vec![*v; dims[0]]],
            _ => vec![vec![*v; dims[1]]; dims[0]],
        });
    }
    let shape = arg.shape();
    let ok = legal.iter().any(|l| l.len() == shape.len() && l.iter().zip(&shape).all(|(a, b)| a.is_none_or(|x| x == *b)));
    if !ok {
        let legal_str: Vec<String> = legal.iter().map(|l| fmt_shape(l)).collect();
        let act = if shape.len() == 1 { format!("({},)", shape[0]) } else { format!("({}, {})", shape[0], shape[1]) };
        return Err(Error::Value(format!(
            "{msg}Wrong shape (rows, columns): {act}. Expected: {}.",
            legal_str.join(" or ")
        )));
    }
    Ok(match arg {
        ArrayArg::Vec1(v) => vec![v.clone()],
        ArrayArg::Vec2(v) => v.clone(),
        ArrayArg::Scalar(_) => unreachable!(),
    })
}

/// Purpose: Keyword arguments of [`forced_response`].
/// Rationale: Defaults equal the python signature (`inputs=0`, `initial_state=0`, `return_states=None` → config).
/// Reference: Req: SRS-TIMERESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, forced_response
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ForcedResponseOptions {
    /// Input array (`inputs`, `U`).
    pub inputs: ArrayArg,
    /// Initial state (`initial_state`, `X0`).
    pub initial_state: ArrayArg,
    /// MATLAB-style transposed arrays.
    pub transpose: bool,
    /// Parameters (ignored for linear systems, stored in the result).
    pub params: Option<Vec<(String, f64)>>,
    /// Interpolate discrete-time inputs to the sampling grid.
    pub interpolate: bool,
    /// Return states on tuple unpacking (None = `forced_response.return_x`).
    pub return_states: Option<bool>,
    /// Squeeze processing (None = `control.squeeze_time_response`).
    pub squeeze: Option<bool>,
}

fn default_squeeze(s: Option<bool>) -> Option<bool> {
    s.or_else(|| config::get_bool("control.squeeze_time_response"))
}

fn sys_ss(sys: &System) -> Result<StateSpace> {
    match sys {
        System::Frd(_) => Err(Error::Type("Parameter `sys`: must be a `StateSpace` or `TransferFunction`)".into())),
        s => s.to_ss(),
    }
}

#[cfg(test)]
fn matvec(m: &Mat<f64>, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m.nrows()];
    matvec_into(m, v, &mut out);
    out
}

/// Purpose: `out = M v` into a caller-owned buffer, so the simulation loops allocate nothing per time step.
/// Rationale: Column-major axpy over four columns at a time with fused multiply-add, vectorized by `pulp` for the instruction set found at runtime (AVX-512, AVX2+FMA, NEON or scalar). Branch-free: zero inputs are not skipped, so the inner loop has no data-dependent test.
/// Constraints: Summation order and FMA rounding differ from the scalar oracle; agreement is to rounding (`oracle::matvec_matches_scalar_oracle`).
/// Reference: Req: SRS-TIMERESP-008, plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md
fn matvec_into(m: &Mat<f64>, v: &[f64], out: &mut [f64]) {
    pulp::Arch::new().dispatch(MatVec { m, v, out });
}

struct MatVec<'a> {
    m: &'a Mat<f64>,
    v: &'a [f64],
    out: &'a mut [f64],
}

impl pulp::WithSimd for MatVec<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) {
        let MatVec { m, v, out } = self;
        out.fill(0.0);
        let ncols = v.len().min(m.ncols());
        let mut j = 0;
        while j + 4 <= ncols {
            let (c0, c1, c2, c3) = (m.col_as_slice(j), m.col_as_slice(j + 1), m.col_as_slice(j + 2), m.col_as_slice(j + 3));
            let (s0, s1, s2, s3) = (v[j], v[j + 1], v[j + 2], v[j + 3]);
            let (w0, w1, w2, w3) = (simd.splat_f64s(s0), simd.splat_f64s(s1), simd.splat_f64s(s2), simd.splat_f64s(s3));
            let (oh, ot) = S::as_mut_simd_f64s(out);
            let (h0, t0) = S::as_simd_f64s(c0);
            let (h1, t1) = S::as_simd_f64s(c1);
            let (h2, t2) = S::as_simd_f64s(c2);
            let (h3, t3) = S::as_simd_f64s(c3);
            for (k, o) in oh.iter_mut().enumerate() {
                let mut acc = simd.mul_add_f64s(h0[k], w0, *o);
                acc = simd.mul_add_f64s(h1[k], w1, acc);
                acc = simd.mul_add_f64s(h2[k], w2, acc);
                *o = simd.mul_add_f64s(h3[k], w3, acc);
            }
            for (k, o) in ot.iter_mut().enumerate() {
                *o += t0[k] * s0 + t1[k] * s1 + t2[k] * s2 + t3[k] * s3;
            }
            j += 4;
        }
        while j < ncols {
            let (c, s) = (m.col_as_slice(j), v[j]);
            let w = simd.splat_f64s(s);
            let (oh, ot) = S::as_mut_simd_f64s(out);
            let (h, t) = S::as_simd_f64s(c);
            for (o, &x) in oh.iter_mut().zip(h) {
                *o = simd.mul_add_f64s(x, w, *o);
            }
            for (o, &x) in ot.iter_mut().zip(t) {
                *o += x * s;
            }
            j += 1;
        }
    }
}

/// Purpose: Time-major samples (`v[k * rows + i]`) to one row per signal, the layout `TimeResponseData` takes.
/// Rationale: The simulation keeps each time step contiguous and transposes once at the end instead of gathering and scattering every step.
/// Reference: Req: SRS-TIMERESP-008, plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md
fn time_major_to_rows(v: &[f64], rows: usize, n: usize) -> Vec<Vec<f64>> {
    (0..rows).map(|i| (0..n).map(|k| v[k * rows + i]).collect()).collect()
}

/// Purpose: One row per signal to time-major samples (`out[k * rows + i]`).
/// Reference: Req: SRS-TIMERESP-008, plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md
fn rows_to_time_major(r: &[Vec<f64>], n: usize) -> Vec<f64> {
    (0..n).flat_map(|k| r.iter().map(move |row| row[k])).collect()
}

/// Purpose: Reuse the matrix-exponential discretization across the per-input traces of one step/impulse response.
/// Rationale: Every trace uses the same `A`, `B` and time step, so the `expm` (the `O(n^3)` cost) is computed once instead of once per input.
/// Reference: Req: SRS-TIMERESP-001, plans/20261219_124159_port-python-control-to-rust.md
#[derive(Default)]
struct DiscCache {
    zoh: std::cell::RefCell<Option<(f64, Mat<f64>)>>,
    foh: std::cell::RefCell<Option<(f64, Mat<f64>, Mat<f64>, Mat<f64>)>>,
}

fn allclose_scalar(v: &[f64], x: f64) -> bool {
    v.iter().all(|a| (a - x).abs() <= 1e-8 + 1e-5 * x.abs())
}

fn isclose(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 + 1e-5 * b.abs()
}

/// Linear interpolation of rows `u` (sampled at `t`) at times `tq` (scipy interp1d / linear spline).
fn interp_rows(t: &[f64], u: &[Vec<f64>], tq: &[f64]) -> Vec<Vec<f64>> {
    u.iter()
        .map(|row| {
            tq.iter()
                .map(|&x| {
                    let n = t.len();
                    if n == 1 {
                        return row[0];
                    }
                    let mut k = t.partition_point(|&ti| ti <= x).clamp(1, n - 1);
                    if x < t[0] {
                        k = 1;
                    }
                    let (t0, t1) = (t[k - 1], t[k]);
                    let w = if t1 == t0 { 0.0 } else { (x - t0) / (t1 - t0) };
                    row[k - 1] + w * (row[k] - row[k - 1])
                })
                .collect()
        })
        .collect()
}

/// Purpose: Compute the output of a linear system given the input.
/// Rationale: Continuous time uses the exact zero-order/first-order-hold matrix exponential update (linear interpolation of inputs); discrete time reproduces `scipy.signal.dlsim`.
/// Constraints: Nonlinear systems are simulated by `nlsys::input_output_response`; `sys` here must be state space or transfer function.
/// Reference: Req: SRS-TIMERESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, forced_response
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
pub fn forced_response(sys: &System, timepts: Option<&[f64]>, opts: &ForcedResponseOptions) -> Result<TimeResponseData> {
    forced_response_cached(sys, timepts, opts, &DiscCache::default())
}

fn forced_response_cached(
    sys: &System,
    timepts: Option<&[f64]>,
    opts: &ForcedResponseOptions,
    cache: &DiscCache,
) -> Result<TimeResponseData> {
    let return_x = opts
        .return_states
        .unwrap_or_else(|| config::get_bool("forced_response.return_x").unwrap_or(false));
    let ss = sys_ss(sys)?;
    let (a, b, c, d) = (&ss.a, &ss.b, &ss.c, &ss.d);
    let (ns, ni, no) = (a.nrows(), b.ncols(), c.nrows());
    let mut u_arg = if opts.transpose { opts.inputs.transposed() } else { opts.inputs.clone() };
    let isdt = matches!(ss.dt(), Timebase::Discrete(_) | Timebase::DiscreteUnspecified);

    let t: Vec<f64> = if isdt {
        match timepts {
            None => {
                if u_arg.is_zero_scalar() || matches!(u_arg, ArrayArg::Scalar(_)) {
                    return Err(Error::Value("Parameters `T` and `U` can't both be zero for discrete-time simulation".into()));
                }
                let sh = u_arg.shape();
                let n_steps = if sh.len() == 1 { sh[0] } else { sh[1] };
                let dt = match ss.dt() {
                    Timebase::Discrete(d) => d,
                    _ => 1.0,
                };
                (0..n_steps).map(|k| k as f64 * dt).collect()
            }
            Some(t) => {
                if let ArrayArg::Scalar(v) = u_arg {
                    u_arg = ArrayArg::Vec2(vec![vec![v; t.len()]; ni]);
                }
                t.to_vec()
            }
        }
    } else {
        timepts
            .ok_or_else(|| Error::Value("Parameter `T` is mandatory for continuous time systems.".into()))?
            .to_vec()
    };
    let n_steps = t.len();
    if n_steps == 0 {
        return Err(Error::Value("Parameter `T`: time vector must not be empty".into()));
    }
    let dt = if n_steps > 1 { (t[n_steps - 1] - t[0]) / (n_steps - 1) as f64 } else { 0.0 };
    let diffs: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    if !allclose_scalar(&diffs, dt) {
        return Err(Error::Value("Parameter `T`: time values must be equally spaced.".into()));
    }

    let x0 = check_convert(&opts.initial_state, &[vec![Some(ns)], vec![Some(ns), Some(1)]], "Parameter `X0`: ")?;
    let x0: Vec<f64> = if x0.len() == 1 { x0[0].clone() } else { x0.iter().map(|r| r[0]).collect() };
    let legal = if ni == 1 {
        vec![vec![Some(n_steps)], vec![Some(1), Some(n_steps)]]
    } else {
        vec![vec![Some(ni), Some(n_steps)]]
    };
    let u_all_zero = match &u_arg {
        ArrayArg::Scalar(v) => *v == 0.0,
        ArrayArg::Vec1(v) => v.iter().all(|x| *x == 0.0),
        ArrayArg::Vec2(v) => v.iter().flatten().all(|x| *x == 0.0),
    };
    let u = check_convert(&u_arg, &legal, "Parameter `U`: ")?;

    // Time-major working storage: step k of the state is xt[k * ns..(k + 1) * ns].
    let ut = rows_to_time_major(&u, n_steps);
    let mut tout = t.clone();
    let mut u_store = u.clone();
    let (xout, yout);

    if !isdt {
        let mut xt = vec![0.0; n_steps * ns];
        xt[..ns].copy_from_slice(&x0);
        if n_steps > 1 {
            if u_all_zero {
                let mut zc = cache.zoh.borrow_mut();
                if zc.as_ref().is_none_or(|z| z.0 != dt) {
                    *zc = Some((dt, expm((a * faer::Scale(dt)).as_ref())?));
                }
                let ead = &zc.as_ref().expect("cached").1;
                for k in 1..n_steps {
                    let (prev, cur) = xt.split_at_mut(k * ns);
                    matvec_into(ead, &prev[(k - 1) * ns..], &mut cur[..ns]);
                }
            } else {
                let mut fc = cache.foh.borrow_mut();
                if fc.as_ref().is_none_or(|f| f.0 != dt) {
                let (ad, bd0, bd1) = foh_matrices(a, b, dt)?;
                *fc = Some((dt, ad, bd0, bd1));
                }
                let (_, ad, bd0, bd1) = fc.as_ref().expect("cached");
                let (mut a2, mut a3) = (vec![0.0; ns], vec![0.0; ns]);
                for k in 1..n_steps {
                    let (prev, cur) = xt.split_at_mut(k * ns);
                    let cur = &mut cur[..ns];
                    matvec_into(ad, &prev[(k - 1) * ns..], cur);
                    matvec_into(bd0, &ut[(k - 1) * ni..k * ni], &mut a2);
                    matvec_into(bd1, &ut[k * ni..(k + 1) * ni], &mut a3);
                    for i in 0..ns {
                        cur[i] = cur[i] + a2[i] + a3[i];
                    }
                }
            }
        }
        let mut yt = vec![0.0; n_steps * no];
        let mut yd = vec![0.0; no];
        for k in 0..n_steps {
            let y = &mut yt[k * no..(k + 1) * no];
            matvec_into(c, &xt[k * ns..(k + 1) * ns], y);
            if !u_all_zero {
                matvec_into(d, &ut[k * ni..(k + 1) * ni], &mut yd);
            }
            for i in 0..no {
                y[i] += yd[i];
            }
        }
        xout = time_major_to_rows(&xt, ns, n_steps);
        yout = time_major_to_rows(&yt, no, n_steps);
    } else {
        let mut spt: Vec<f64> = t.iter().map(|v| v - t[0]).collect();
        let sys_dt = match ss.dt() {
            Timebase::Discrete(sdt) => {
                if dt < sdt && !isclose(dt, sdt) {
                    return Err(Error::Value("Time steps `T` must match sampling time".into()));
                }
                let r = dt % sdt;
                if !(isclose(r, 0.0) || isclose(r, sdt)) {
                    return Err(Error::Value("Time steps `T` must be multiples of sampling time".into()));
                }
                let last = spt[n_steps - 1];
                let scipy_out = (last / sdt).floor() as usize + 1;
                if scipy_out < n_steps {
                    spt[n_steps - 1] = last * (n_steps as f64 / (last / sdt + 1.0));
                }
                sdt
            }
            _ => dt,
        };
        // scipy.signal.dlsim
        let stoptime = spt[n_steps - 1];
        let out_samples = if sys_dt > 0.0 { (stoptime / sys_dt).floor() as usize + 1 } else { n_steps };
        let ts = crate::linalg::linspace(0.0, stoptime, out_samples);
        let u_dt = interp_rows(&spt, &u, &ts);
        let ud = rows_to_time_major(&u_dt, out_samples);
        let mut xt = vec![0.0; out_samples * ns];
        let mut yt = vec![0.0; out_samples * no];
        xt[..ns].copy_from_slice(&x0);
        let (mut yd, mut bu) = (vec![0.0; no], vec![0.0; ns]);
        for k in 0..out_samples {
            let uk = &ud[k * ni..(k + 1) * ni];
            let (head, tail) = xt.split_at_mut((k + 1) * ns);
            let xk = &head[k * ns..];
            let y = &mut yt[k * no..(k + 1) * no];
            matvec_into(c, xk, y);
            matvec_into(d, uk, &mut yd);
            for i in 0..no {
                y[i] += yd[i];
            }
            if k + 1 < out_samples {
                let xn = &mut tail[..ns];
                matvec_into(a, xk, xn);
                matvec_into(b, uk, &mut bu);
                for i in 0..ns {
                    xn[i] += bu[i];
                }
            }
        }
        let xs = time_major_to_rows(&xt, ns, out_samples);
        let ys = time_major_to_rows(&yt, no, out_samples);
        if !opts.interpolate {
            let inc = ((dt / sys_dt).round() as usize).max(1);
            let pick = |v: &Vec<f64>| -> Vec<f64> { v.iter().step_by(inc).copied().take(n_steps).collect() };
            xout = xs.iter().map(pick).collect();
            yout = ys.iter().map(pick).collect();
            if yout.first().is_some_and(|r| r.len() != n_steps) || xout.first().is_some_and(|r| r.len() != n_steps) {
                return Err(Error::Value("discrete-time simulation produced the wrong number of samples".into()));
            }
        } else {
            tout = ts.iter().map(|v| v + t[0]).collect();
            u_store = interp_rows(&t, &u, &tout);
            xout = xs;
            yout = ys;
        }
    }

    let issiso = ss.issiso();
    TimeResponseData::new(
        tout,
        NdArray::from_2d(&yout)?,
        TimeResponseDataOptions {
            states: Some(NdArray::from_2d(&xout).map(|mut a| {
                if ns == 0 {
                    a.shape = vec![0, n_out(&u_store, n_steps)];
                }
                a
            })?),
            inputs: Some(NdArray::from_2d(&u_store)?),
            params: opts.params.clone(),
            issiso: Some(issiso),
            output_labels: Some(ss.output_labels().to_vec()),
            input_labels: Some(ss.input_labels().to_vec()),
            state_labels: Some(ss.state_labels().to_vec()),
            sysname: Some(ss.name().to_string()),
            plot_inputs: true,
            title: Some(format!("Forced response for {}", ss.name())),
            trace_types: Some(vec!["forced".into()]),
            transpose: opts.transpose,
            return_x,
            squeeze: default_squeeze(opts.squeeze),
            ..Default::default()
        },
    )
}

fn n_out(u: &[Vec<f64>], n: usize) -> usize {
    u.first().map_or(n, |r| r.len())
}

/// Forced response of each system in a list (python `forced_response([sys1, sys2], ...)`).
pub fn forced_response_list(systems: &[System], timepts: Option<&[f64]>, opts: &ForcedResponseOptions) -> Result<TimeResponseList> {
    Ok(TimeResponseList(systems.iter().map(|s| forced_response(s, timepts, opts)).collect::<Result<_>>()?))
}

/// Purpose: Keyword arguments of [`step_response`] and [`impulse_response`].
/// Rationale: Defaults equal the python signature.
/// Reference: Req: SRS-TIMERESP-002, SRS-TIMERESP-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, step_response
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StepResponseOptions {
    /// Initial state (`initial_state`, `X0`); ignored by impulse responses.
    pub initial_state: ArrayArg,
    /// Only simulate this input.
    pub input_indices: Option<usize>,
    /// Only return this output.
    pub output_indices: Option<usize>,
    /// Number of time points when the time vector is computed.
    pub timepts_num: Option<usize>,
    /// MATLAB-style transposed arrays.
    pub transpose: bool,
    /// Return states on tuple unpacking.
    pub return_states: bool,
    /// Squeeze processing.
    pub squeeze: Option<bool>,
    /// Parameters (stored in the result).
    pub params: Option<Vec<(String, f64)>>,
}

fn resolve_time(sys: &System, timepts: Option<&[f64]>, n: Option<usize>, is_step: bool) -> Result<Vec<f64>> {
    match timepts {
        None => default_time_vector(sys, n, None, is_step),
        Some(t) if t.len() == 1 => default_time_vector(sys, n, Some(t[0]), is_step),
        Some(t) => Ok(t.to_vec()),
    }
}

fn select_rows(rows: &[Vec<f64>], idx: Option<usize>) -> Result<Vec<Vec<f64>>> {
    match idx {
        None => Ok(rows.to_vec()),
        Some(i) => rows
            .get(i)
            .map(|r| vec![r.clone()])
            .ok_or_else(|| Error::Index(format!("index {i} is out of bounds"))),
    }
}

fn check_index(i: Option<usize>, n: usize, what: &str) -> Result<()> {
    if let Some(i) = i {
        if i >= n {
            return Err(Error::Index(format!("{what} index {i} is out of bounds for size {n}")));
        }
    }
    Ok(())
}

/// Purpose: First-order-hold discretization `(Ad, Bd0, Bd1)` of `(A, B)` over one step `dt`, from one block matrix exponential.
/// Reference: Req: SRS-TIMERESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: G. F. Franklin, J. D. Powell, M. Workman, Digital Control of Dynamic Systems, 3rd ed., Sec. 6.3.2
fn foh_matrices(a: &Mat<f64>, b: &Mat<f64>, dt: f64) -> Result<(Mat<f64>, Mat<f64>, Mat<f64>)> {
    let (ns, ni) = (a.nrows(), b.ncols());
    let m = ns + 2 * ni;
    let mut mm = Mat::<f64>::zeros(m, m);
    for i in 0..ns {
        for j in 0..ns {
            mm[(i, j)] = a[(i, j)] * dt;
        }
        for j in 0..ni {
            mm[(i, ns + j)] = b[(i, j)] * dt;
        }
    }
    for j in 0..ni {
        mm[(ns + j, ns + ni + j)] = 1.0;
    }
    let em = expm(mm.as_ref())?;
    let ad = Mat::from_fn(ns, ns, |i, j| em[(i, j)]);
    let bd1 = Mat::from_fn(ns, ni, |i, j| em[(i, ns + ni + j)]);
    let bd0 = Mat::from_fn(ns, ni, |i, j| em[(i, ns + j)] - bd1[(i, j)]);
    Ok((ad, bd0, bd1))
}

/// Purpose: Continuous-time step or impulse traces for all selected inputs at once, one `ns x traces` matrix product per time step.
/// Rationale: Every trace shares the discretized `A`, so stacking the trace states as columns turns `traces` matrix-vector products into one GEMM. Returns `None` when the time vector is not equally spaced, so the caller's per-trace path raises python's error.
/// Constraints: Same discretization as `forced_response` (FOH for a step input, the exact exponential for an impulse absorbed in `x0`); results agree to rounding, not bit-exactly.
/// Reference: Req: SRS-TIMERESP-008, plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md
#[allow(clippy::type_complexity)]
fn batched_ctime_traces(
    ss: &StateSpace,
    t: &[f64],
    kind: &str,
    traces: &[usize],
    initial_state: &ArrayArg,
    cache: &DiscCache,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, Par};
    let (a, b, c, d) = (&ss.a, &ss.b, &ss.c, &ss.d);
    let (ns, no, tn, nt) = (a.nrows(), c.nrows(), traces.len(), t.len());
    if nt < 2 {
        return Ok(None);
    }
    let dt = (t[nt - 1] - t[0]) / (nt - 1) as f64;
    let diffs: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    if !allclose_scalar(&diffs, dt) {
        return Ok(None);
    }
    let step = kind == "step";
    let mut xp = Mat::<f64>::zeros(ns, tn);
    if step {
        let x0 = check_convert(initial_state, &[vec![Some(ns)], vec![Some(ns), Some(1)]], "Parameter `X0`: ")?;
        let x0: Vec<f64> = if x0.len() == 1 { x0[0].clone() } else { x0.iter().map(|r| r[0]).collect() };
        for col in 0..tn {
            xp.col_as_slice_mut(col).copy_from_slice(&x0);
        }
    } else {
        for (col, &i) in traces.iter().enumerate() {
            for r in 0..ns {
                xp[(r, col)] = b[(r, i)];
            }
        }
    }
    // Discretize once (shared with the per-trace path through the cache).
    let (ad, g0, g1);
    if step {
        let mut fc = cache.foh.borrow_mut();
        if fc.as_ref().is_none_or(|f| f.0 != dt) {
            let (ad, bd0, bd1) = foh_matrices(a, b, dt)?;
            *fc = Some((dt, ad, bd0, bd1));
        }
        let (_, fad, bd0, bd1) = fc.as_ref().expect("cached");
        ad = fad.clone();
        g0 = Mat::from_fn(ns, tn, |r, col| bd0[(r, traces[col])]);
        g1 = Mat::from_fn(ns, tn, |r, col| bd1[(r, traces[col])]);
    } else {
        let mut zc = cache.zoh.borrow_mut();
        if zc.as_ref().is_none_or(|z| z.0 != dt) {
            *zc = Some((dt, expm((a * faer::Scale(dt)).as_ref())?));
        }
        ad = zc.as_ref().expect("cached").1.clone();
        g0 = Mat::zeros(ns, tn);
        g1 = Mat::zeros(ns, tn);
    }
    let dcols = Mat::from_fn(no, tn, |o, col| if step { d[(o, traces[col])] } else { 0.0 });
    // Outputs, time-major: xs[(k * tn + col) * ns + r], ys[(k * tn + col) * no + o].
    let mut xs = vec![0.0; nt * tn * ns];
    let mut ys = vec![0.0; nt * tn * no];
    let mut xc = Mat::<f64>::zeros(ns, tn);
    let mut y = Mat::<f64>::zeros(no, tn);
    for k in 0..nt {
        if k > 0 {
            matmul(xc.as_mut(), Accum::Replace, ad.as_ref(), xp.as_ref(), 1.0, Par::Seq);
            for col in 0..tn {
                let (x, a2, a3) = (xc.col_as_slice_mut(col), g0.col_as_slice(col), g1.col_as_slice(col));
                for r in 0..ns {
                    x[r] = x[r] + a2[r] + a3[r];
                }
            }
            std::mem::swap(&mut xp, &mut xc);
        }
        matmul(y.as_mut(), Accum::Replace, c.as_ref(), xp.as_ref(), 1.0, Par::Seq);
        for col in 0..tn {
            let base = k * tn + col;
            xs[base * ns..(base + 1) * ns].copy_from_slice(xp.col_as_slice(col));
            let (yo, dc) = (&mut ys[base * no..(base + 1) * no], dcols.col_as_slice(col));
            for (o, v) in yo.iter_mut().enumerate() {
                *v = y[(o, col)] + dc[o];
            }
        }
    }
    Ok(Some((xs, ys)))
}

/// Shared multi-trace driver for step and impulse responses.
fn multi_trace_response(
    sys: &System,
    t: Vec<f64>,
    opts: &StepResponseOptions,
    kind: &str,
) -> Result<TimeResponseData> {
    let ss = sys_ss(sys)?;
    let (ns, ni, no) = (ss.nstates(), ss.ninputs(), ss.noutputs());
    check_index(opts.input_indices, ni, "input")?;
    check_index(opts.output_indices, no, "output")?;
    let nin = if opts.input_indices.is_some() { 1 } else { ni };
    let nout = if opts.output_indices.is_some() { 1 } else { no };
    let nt = t.len();
    let mut yout = vec![vec![vec![0.0; nt]; nin]; nout];
    let mut xout = vec![vec![vec![0.0; nt]; nin]; ns];
    let mut uout = vec![vec![vec![0.0; nt]; nin]; nin];
    let mut trace_labels = vec![];
    let mut trace_types = vec![];
    let mut tout = t.clone();
    let ssys = System::Ss(ss.clone());
    let ctime = !matches!(ss.dt(), Timebase::Discrete(_) | Timebase::DiscreteUnspecified);
    let cache = DiscCache::default();
    let traces: Vec<usize> = (0..ni).filter(|&i| opts.input_indices.is_none_or(|k| k == i)).collect();
    let batched = if ctime && !traces.is_empty() {
        batched_ctime_traces(&ss, &t, kind, &traces, &opts.initial_state, &cache)?
    } else {
        None
    };
    if let Some((xs, ys)) = &batched {
        let tn = traces.len();
        for col in 0..tn {
            for k in 0..nt {
                let base = k * tn + col;
                for s in 0..ns {
                    xout[s][col][k] = xs[base * ns + s];
                }
                match opts.output_indices {
                    None => {
                        for o in 0..no {
                            yout[o][col][k] = ys[base * no + o];
                        }
                    }
                    Some(o) => yout[0][col][k] = ys[base * no + o],
                }
            }
        }
    }
    for i in 0..ni {
        if opts.input_indices.is_some_and(|k| k != i) {
            continue;
        }
        trace_labels.push(format!("From {}", ss.input_labels()[i]));
        trace_types.push(kind.to_string());
        let mut u = vec![vec![0.0; nt]; ni];
        let x0 = if kind == "step" {
            u[i] = vec![1.0; nt];
            opts.initial_state.clone()
        } else if ctime {
            ArrayArg::Vec1((0..ns).map(|r| ss.b[(r, i)]).collect())
        } else {
            let sdt = match ss.dt() {
                Timebase::Discrete(d) => d,
                _ => 1.0,
            };
            if nt > 0 {
                u[i][0] = 1.0 / sdt;
            }
            ArrayArg::Scalar(0.0)
        };
        let inp = if opts.input_indices.is_none() { i } else { 0 };
        if batched.is_some() {
            let us = if opts.input_indices.is_none() { u.clone() } else { vec![u[i].clone()] };
            for (k, row) in us.into_iter().enumerate() {
                uout[k][inp] = row;
            }
            continue;
        }
        let r = forced_response_cached(
            &ssys,
            Some(&t),
            &ForcedResponseOptions {
                inputs: ArrayArg::Vec2(u.clone()),
                initial_state: x0,
                squeeze: Some(true),
                params: opts.params.clone(),
                ..Default::default()
            },
            &cache,
        )?;
        tout = r.t.clone();
        let y = select_rows(&r.y.to_vec2()?, opts.output_indices)?;
        for (o, row) in y.into_iter().enumerate() {
            yout[o][inp] = row;
        }
        if let Some(x) = &r.x {
            if ns > 0 {
                for (s, row) in x.to_vec2()?.into_iter().enumerate() {
                    xout[s][inp] = row;
                }
            }
        }
        let us = if opts.input_indices.is_none() { u.clone() } else { vec![u[i].clone()] };
        for (k, row) in us.into_iter().enumerate() {
            uout[k][inp] = row;
        }
    }
    let issiso = ss.issiso() || (opts.input_indices.is_some() && opts.output_indices.is_some());
    let input_labels = match opts.input_indices {
        None => ss.input_labels().to_vec(),
        Some(i) => vec![ss.input_labels()[i].clone()],
    };
    let output_labels = match opts.output_indices {
        None => ss.output_labels().to_vec(),
        Some(i) => vec![ss.output_labels()[i].clone()],
    };
    let mk3 = |v: &Vec<Vec<Vec<f64>>>, n1: usize| -> Result<NdArray> {
        if v.is_empty() {
            Ok(NdArray { shape: vec![0, n1, nt], data: vec![] })
        } else {
            NdArray::from_3d(v)
        }
    };
    let title = if kind == "step" { "Step response for " } else { "Impulse response for " };
    TimeResponseData::new(
        tout,
        mk3(&yout, nin)?,
        TimeResponseDataOptions {
            states: Some(mk3(&xout, nin)?),
            inputs: Some(mk3(&uout, nin)?),
            issiso: Some(issiso),
            output_labels: Some(output_labels),
            input_labels: Some(input_labels),
            state_labels: Some(ss.state_labels().to_vec()),
            title: Some(format!("{title}{}", ss.name())),
            transpose: opts.transpose,
            return_x: opts.return_states,
            squeeze: default_squeeze(opts.squeeze),
            sysname: Some(ss.name().to_string()),
            params: opts.params.clone(),
            trace_labels: Some(trace_labels),
            trace_types: Some(trace_types),
            plot_inputs: false,
            multi_trace: true,
            ..Default::default()
        },
    )
}

/// Purpose: Compute the step response for a linear system.
/// Rationale: One forced response per input with a unit step on that input, stored as a multi-trace response.
/// Reference: Req: SRS-TIMERESP-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, step_response
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
pub fn step_response(sys: &System, timepts: Option<&[f64]>, opts: &StepResponseOptions) -> Result<TimeResponseData> {
    let t = resolve_time(sys, timepts, opts.timepts_num, true)?;
    multi_trace_response(sys, t, opts, "step")
}

/// Step responses of a list of systems on a common time vector.
pub fn step_response_list(systems: &[System], timepts: Option<&[f64]>, opts: &StepResponseOptions) -> Result<TimeResponseList> {
    let t = match timepts {
        Some(t) if t.len() > 1 => t.to_vec(),
        Some(t) => default_time_vector_list(systems, opts.timepts_num, Some(t[0]), true)?,
        None => default_time_vector_list(systems, opts.timepts_num, None, true)?,
    };
    Ok(TimeResponseList(systems.iter().map(|s| step_response(s, Some(&t), opts)).collect::<Result<_>>()?))
}

/// Purpose: Compute the impulse response for a linear system.
/// Rationale: Continuous time uses `x0 = B[:, i]` (impulse absorbed in the state); discrete time applies `1/dt` at the first sample, as python does.
/// Reference: Req: SRS-TIMERESP-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, impulse_response
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
pub fn impulse_response(sys: &System, timepts: Option<&[f64]>, opts: &StepResponseOptions) -> Result<TimeResponseData> {
    let t = resolve_time(sys, timepts, opts.timepts_num, false)?;
    multi_trace_response(sys, t, opts, "impulse")
}

/// Impulse responses of a list of systems on a common time vector.
pub fn impulse_response_list(systems: &[System], timepts: Option<&[f64]>, opts: &StepResponseOptions) -> Result<TimeResponseList> {
    let t = match timepts {
        Some(t) if t.len() > 1 => t.to_vec(),
        Some(t) => default_time_vector_list(systems, opts.timepts_num, Some(t[0]), false)?,
        None => default_time_vector_list(systems, opts.timepts_num, None, false)?,
    };
    Ok(TimeResponseList(systems.iter().map(|s| impulse_response(s, Some(&t), opts)).collect::<Result<_>>()?))
}

/// Purpose: Compute the initial condition response for a linear system.
/// Rationale: Forced response with zero input; the result has no input signal.
/// Reference: Req: SRS-TIMERESP-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/timeresp.py, initial_response
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
pub fn initial_response(sys: &System, timepts: Option<&[f64]>, opts: &StepResponseOptions) -> Result<TimeResponseData> {
    let t = resolve_time(sys, timepts, opts.timepts_num, false)?;
    let ss = sys_ss(sys)?;
    check_index(opts.output_indices, ss.noutputs(), "output")?;
    let r = forced_response(
        &System::Ss(ss.clone()),
        Some(&t),
        &ForcedResponseOptions {
            inputs: ArrayArg::Scalar(0.0),
            initial_state: opts.initial_state.clone(),
            params: opts.params.clone(),
            ..Default::default()
        },
    )?;
    let y = select_rows(&r.y.to_vec2()?, opts.output_indices)?;
    let output_labels = match opts.output_indices {
        None => ss.output_labels().to_vec(),
        Some(i) => vec![ss.output_labels()[i].clone()],
    };
    TimeResponseData::new(
        r.t.clone(),
        NdArray::from_2d(&y)?,
        TimeResponseDataOptions {
            states: r.x.clone(),
            inputs: None,
            params: opts.params.clone(),
            issiso: Some(ss.issiso() || opts.output_indices.is_some()),
            output_labels: Some(output_labels),
            state_labels: Some(ss.state_labels().to_vec()),
            sysname: Some(ss.name().to_string()),
            title: Some(format!("Initial response for {}", ss.name())),
            trace_types: Some(vec!["initial".into()]),
            transpose: opts.transpose,
            return_x: opts.return_states,
            squeeze: default_squeeze(opts.squeeze),
            ..Default::default()
        },
    )
}

/// Initial responses of a list of systems on a common time vector.
pub fn initial_response_list(systems: &[System], timepts: Option<&[f64]>, opts: &StepResponseOptions) -> Result<TimeResponseList> {
    let t = match timepts {
        Some(t) if t.len() > 1 => t.to_vec(),
        Some(t) => default_time_vector_list(systems, opts.timepts_num, Some(t[0]), false)?,
        None => default_time_vector_list(systems, opts.timepts_num, None, false)?,
    };
    Ok(TimeResponseList(systems.iter().map(|s| initial_response(s, Some(&t), opts)).collect::<Result<_>>()?))
}

/// Purpose: Test-only scalar reference for the simulation state update, kept to cross-check the vectorized `matvec`.
/// Rationale: A verbatim copy of the scalar column-major axpy loop before vectorization; the SIMD kernel may reorder or fuse operations, so agreement is checked to a relative tolerance, not bit-exactly.
/// Reference: Req: SRS-TIMERESP-008, plans/20261219_184813_simd-timeresp-and-hessenberg-eval.md
#[cfg(test)]
mod oracle {
    use faer::Mat;

    pub fn matvec_scalar(m: &Mat<f64>, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; m.nrows()];
        for (j, &vj) in v.iter().enumerate().take(m.ncols()) {
            if vj != 0.0 {
                for (o, &a) in out.iter_mut().zip(m.col_as_slice(j)) {
                    *o += a * vj;
                }
            }
        }
        out
    }

    /// Deterministic values in [-1, 1) with exact zeros every 7th entry, to exercise the sparse-input path.
    fn val(k: usize) -> f64 {
        if k % 7 == 3 {
            0.0
        } else {
            ((k.wrapping_mul(2654435761) % 1000) as f64) / 500.0 - 1.0
        }
    }

    #[test]
    fn matvec_matches_scalar_oracle() {
        for &(r, c) in &[(1, 1), (3, 5), (8, 8), (17, 13), (64, 64), (130, 70)] {
            let m = Mat::from_fn(r, c, |i, j| val(i * 31 + j * 7 + 1));
            let v: Vec<f64> = (0..c).map(|j| val(j + 101)).collect();
            let got = super::matvec(&m, &v);
            let want = matvec_scalar(&m, &v);
            assert_eq!(got.len(), want.len());
            let scale = want.iter().fold(1.0f64, |s, x| s.max(x.abs()));
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-12 * scale, "{r}x{c}: {g} vs {w}");
            }
        }
    }

    /// Batched step/impulse traces against one `forced_response` per input (the per-trace path), MIMO with a nonzero initial state.
    #[test]
    fn batched_traces_match_per_trace_forced_response() {
        use super::*;
        let (ns, ni, no) = (6, 3, 2);
        let a = Mat::from_fn(ns, ns, |i, j| val(i * 13 + j * 5 + 1) - if i == j { 3.0 } else { 0.0 });
        let b = Mat::from_fn(ns, ni, |i, j| val(i * 3 + j + 501));
        let c = Mat::from_fn(no, ns, |i, j| val(i + j * 11 + 901));
        let d = Mat::from_fn(no, ni, |i, j| val(i + j + 1301));
        let ss = StateSpace::new(a, b.clone(), c, d).unwrap();
        let sys = System::Ss(ss);
        let t: Vec<f64> = (0..200).map(|k| k as f64 * 0.05).collect();
        let x0: Vec<f64> = (0..ns).map(|k| val(k + 77)).collect();
        for kind in ["step", "impulse"] {
            let opts = StepResponseOptions { initial_state: ArrayArg::Vec1(x0.clone()), ..Default::default() };
            let r = multi_trace_response(&sys, t.clone(), &opts, kind).unwrap();
            let y = r.y.reshape3(no, ni).unwrap();
            for i in 0..ni {
                let mut u = vec![vec![0.0; t.len()]; ni];
                let init = if kind == "step" {
                    u[i] = vec![1.0; t.len()];
                    ArrayArg::Vec1(x0.clone())
                } else {
                    ArrayArg::Vec1((0..ns).map(|k| b[(k, i)]).collect())
                };
                let f = forced_response(
                    &sys,
                    Some(&t),
                    &ForcedResponseOptions { inputs: ArrayArg::Vec2(u), initial_state: init, ..Default::default() },
                )
                .unwrap();
                let fy = f.y.to_vec2().unwrap();
                for o in 0..no {
                    for k in 0..t.len() {
                        let (g, w) = (y[o][i][k], fy[o][k]);
                        assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0), "{kind} y[{o}][{i}][{k}]: {g} vs {w}");
                    }
                }
            }
        }
    }

}
