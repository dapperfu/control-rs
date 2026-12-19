//! Tools for model simplification (port of `control/modelsimp.py`).

use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase};
use crate::linalg::{Mat, eigvals, matrix_rank, singular_values, solve, svd};
use crate::lti::{Lti, System};
use crate::mateqn::{MateqnOptions, lyap};
use crate::statesp::StateSpace;
use rlicot::a::ab09::{Ab09axJob, OrdSel, Stdom, ab09ax, ab09bx};
use rlicot::t::tb01::{Tb01ldJoba, tb01kd};
use rlicot::types::Dico;

/// Purpose: Hankel singular values of a stable continuous-time system (`hankel_singular_values`).
/// Rationale: Gramians from the Lyapunov equations (python `gram`). python takes `sqrt(eig(Wo Wc))`; the small eigenvalues of that non-symmetric product are ill-conditioned and come out negative or complex at large n (NaN at n=256), so the same values are computed as the singular values of `Ro' Rc` with `W = R R'` from the symmetric eigendecompositions (square-root method), which are non-negative by construction.
/// Reference: Req: SRS-MODELSIMP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, hankel_singular_values
/// Reference: K. Zhou, J. C. Doyle, K. Glover, Robust and Optimal Control, Prentice Hall, 1996, Ch. 7
pub fn hankel_singular_values(sys: &StateSpace) -> Result<Vec<f64>> {
    if sys.isdtime(true) {
        return Err(Error::NotImplemented(
            "Function not implemented in discrete time".into(),
        ));
    }
    if eigvals(sys.a.as_ref())?.iter().any(|e| e.re >= 0.0) {
        return Err(Error::Value("Oops, the system is unstable!".into()));
    }
    let o = MateqnOptions::default();
    let bbt = &sys.b * sys.b.transpose();
    let ctc = sys.c.transpose() * &sys.c;
    let wc = lyap(sys.a.as_ref(), bbt.as_ref(), None, None, &o)?;
    let wo = lyap(sys.a.transpose(), ctc.as_ref(), None, None, &o)?;
    let (rc, ro) = (gramian_factor(&wc)?, gramian_factor(&wo)?);
    let mut hsv = singular_values((ro.transpose() * &rc).as_ref())?;
    hsv.sort_by(|a, b| b.total_cmp(a));
    Ok(hsv)
}

/// Factor `R` with `W = R R'` of a symmetric positive semidefinite Gramian;
/// rounding-level negative eigenvalues are clamped to zero.
fn gramian_factor(w: &Mat<f64>) -> Result<Mat<f64>> {
    let sym = Mat::from_fn(w.nrows(), w.ncols(), |i, j| 0.5 * (w[(i, j)] + w[(j, i)]));
    let e = sym
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| Error::LinAlg(format!("Gramian eigendecomposition: {e:?}")))?;
    let (u, s) = (e.U(), e.S().column_vector());
    Ok(Mat::from_fn(w.nrows(), w.ncols(), |i, j| u[(i, j)] * s[j].max(0.0).sqrt()))
}

/// Purpose: Alias of [`hankel_singular_values`] (`hsvd`).
/// Rationale: python defines `hsvd = hankel_singular_values`.
/// Reference: Req: SRS-MODELSIMP-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, hsvd
pub fn hsvd(sys: &StateSpace) -> Result<Vec<f64>> {
    hankel_singular_values(sys)
}

/// Purpose: A signal selector for [`model_reduction`] (python accepts an index or a signal name).
/// Rationale: An enum replaces python's runtime `int`/`str` dispatch.
/// Reference: Req: SRS-MODELSIMP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, model_reduction
#[derive(Debug, Clone, PartialEq)]
pub enum Sig {
    /// Signal index.
    Idx(usize),
    /// Signal name.
    Name(String),
}
impl From<usize> for Sig {
    fn from(i: usize) -> Self {
        Sig::Idx(i)
    }
}
impl From<&str> for Sig {
    fn from(s: &str) -> Self {
        Sig::Name(s.to_string())
    }
}

/// Purpose: Keyword arguments of `model_reduction` / `modred`.
/// Rationale: Defaults equal python's (`method='matchdc'`, `warn_unstable=True`).
/// Reference: Req: SRS-MODELSIMP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, model_reduction
#[derive(Debug, Clone, PartialEq)]
pub struct ModelReductionOptions {
    /// States to eliminate.
    pub elim_states: Option<Vec<Sig>>,
    /// `'matchdc'` or `'truncate'`.
    pub method: String,
    /// Inputs to eliminate.
    pub elim_inputs: Option<Vec<Sig>>,
    /// Outputs to eliminate.
    pub elim_outputs: Option<Vec<Sig>>,
    /// States to keep.
    pub keep_states: Option<Vec<Sig>>,
    /// Inputs to keep.
    pub keep_inputs: Option<Vec<Sig>>,
    /// Outputs to keep.
    pub keep_outputs: Option<Vec<Sig>>,
    /// Warn (on stderr) when the system is unstable.
    pub warn_unstable: bool,
}

impl Default for ModelReductionOptions {
    fn default() -> Self {
        ModelReductionOptions {
            elim_states: None,
            method: "matchdc".into(),
            elim_inputs: None,
            elim_outputs: None,
            keep_states: None,
            keep_inputs: None,
            keep_outputs: None,
            warn_unstable: true,
        }
    }
}

/// python `_process_elim_or_keep`: sorted `(elim, keep)` index lists.
fn process_elim_or_keep(
    elim: &Option<Vec<Sig>>,
    keep: &Option<Vec<Sig>>,
    labels: &[String],
) -> Result<(Vec<usize>, Vec<usize>)> {
    let expand = |v: &Option<Vec<Sig>>| -> Result<Vec<usize>> {
        let mut out = Vec::new();
        for s in v.iter().flatten() {
            out.push(match s {
                Sig::Idx(i) if *i < labels.len() => *i,
                Sig::Idx(i) => {
                    return Err(Error::Index(format!("index {i} is out of bounds")));
                }
                Sig::Name(n) => labels
                    .iter()
                    .position(|l| l == n)
                    .ok_or_else(|| Error::Value(format!("'{n}' is not in list")))?,
            });
        }
        out.sort_unstable();
        Ok(out)
    };
    let (elim, keep) = (expand(elim)?, expand(keep)?);
    if !elim.is_empty() && !keep.is_empty() {
        return Err(Error::Value(
            "can't provide both 'keep' and 'elim' for same variables".into(),
        ));
    }
    let n = labels.len();
    if !keep.is_empty() {
        let elim = (0..n).filter(|i| !keep.contains(i)).collect();
        Ok((elim, keep))
    } else {
        let keep = (0..n).filter(|i| !elim.contains(i)).collect();
        Ok((elim, keep))
    }
}

fn sel(a: &Mat<f64>, rows: &[usize], cols: &[usize]) -> Mat<f64> {
    Mat::from_fn(rows.len(), cols.len(), |i, j| a[(rows[i], cols[j])])
}

/// Purpose: Model reduction by state elimination (`model_reduction`).
/// Rationale: Partition `A`, `B`, `C` into kept and eliminated states; `matchdc` solves the eliminated states' steady state so the DC gain is preserved, `truncate` drops them, as python.
/// Constraints: python's `UserWarning` for unstable systems is written to stderr.
/// Reference: Req: SRS-MODELSIMP-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, model_reduction
pub fn model_reduction(sys: &StateSpace, opts: &ModelReductionOptions) -> Result<StateSpace> {
    if opts.warn_unstable {
        let ev = eigvals(sys.a.as_ref())?;
        if (sys.isctime(false) && ev.iter().any(|e| e.re >= 0.0))
            || (sys.isdtime(false) && ev.iter().any(|e| e.norm() >= 1.0))
        {
            eprintln!("UserWarning: System is unstable; reduction may be meaningless");
        }
    }
    let (elim_s, keep_s) = process_elim_or_keep(&opts.elim_states, &opts.keep_states, sys.state_labels())?;
    let (_, keep_i) = process_elim_or_keep(&opts.elim_inputs, &opts.keep_inputs, sys.input_labels())?;
    let (_, keep_o) = process_elim_or_keep(&opts.elim_outputs, &opts.keep_outputs, sys.output_labels())?;
    let (m, p) = (sys.ninputs(), sys.noutputs());
    let all_m: Vec<usize> = (0..m).collect();
    let all_p: Vec<usize> = (0..p).collect();
    let a11 = sel(&sys.a, &keep_s, &keep_s);
    let a12 = sel(&sys.a, &keep_s, &elim_s);
    let a21 = sel(&sys.a, &elim_s, &keep_s);
    let a22 = sel(&sys.a, &elim_s, &elim_s);
    let b1 = sel(&sys.b, &keep_s, &all_m);
    let b2 = sel(&sys.b, &elim_s, &all_m);
    let c1 = sel(&sys.c, &all_p, &keep_s);
    let c2 = sel(&sys.c, &all_p, &elim_s);
    let a22_empty = a22.nrows() == 0 || a22.ncols() == 0;
    let (ar, br, cr, dr) = if opts.method == "matchdc" && !a22_empty {
        if sys.isdtime(true) {
            return Err(Error::NotImplemented(
                "'matchdc' not (yet) supported for discrete-time systems".into(),
            ));
        }
        if matrix_rank(a22.as_ref(), None)? != elim_s.len() {
            return Err(Error::Value(
                "Matrix A22 is singular to working precision.".into(),
            ));
        }
        let a22i_a21 = solve(a22.as_ref(), a21.as_ref())?;
        let a22i_b2 = solve(a22.as_ref(), b2.as_ref())?;
        (
            &a11 - &a12 * &a22i_a21,
            &b1 - &a12 * &a22i_b2,
            &c1 - &c2 * &a22i_a21,
            &sys.d - &c2 * &a22i_b2,
        )
    } else if opts.method == "truncate" || a22_empty {
        (a11, b1, c1, sys.d.clone())
    } else {
        return Err(Error::Value("Oops, method is not supported!".into()));
    };
    let nk = keep_s.len();
    let all_k: Vec<usize> = (0..nk).collect();
    let br = sel(&br, &all_k, &keep_i);
    let cr = sel(&cr, &keep_o, &all_k);
    let dr = sel(&dr, &keep_o, &keep_i);
    StateSpace::new(ar, br, cr, dr)
}

/// Purpose: Alias of [`model_reduction`] (`modred`).
/// Rationale: python defines `modred = model_reduction`.
/// Reference: Req: SRS-MODELSIMP-009, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, modred
pub fn modred(sys: &StateSpace, opts: &ModelReductionOptions) -> Result<StateSpace> {
    model_reduction(sys, opts)
}

/// Purpose: Reduce one order with SLICOT AB09MD/AB09ND semantics on the stable part.
/// Rationale: TB01KD separates the unstable part (kept exactly); AB09AX (balanced truncation) or AB09BX (singular perturbation) reduces the stable part, as the Fortran drivers do; with no unstable part this equals AB09AD.
/// Reference: Req: SRS-MODELSIMP-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: SLICOT AB09AD, AB09MD, AB09ND
fn ab09_reduce(sys: &StateSpace, nr: usize, matchdc: bool, alpha: f64) -> Result<StateSpace> {
    let n = sys.nstates();
    let (m, p) = (sys.ninputs(), sys.noutputs());
    let (mut a, mut b, mut c) = (sys.a.clone(), sys.b.clone(), sys.c.clone());
    let mut u = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let nu = tb01kd(
        Dico::Continuous,
        Stdom::Unstable,
        Tb01ldJoba::General,
        alpha,
        a.as_mut(),
        b.as_mut(),
        c.as_mut(),
        u.as_mut(),
        &mut wr,
        &mut wi,
    )?;
    let ns = n - nu;
    let nra = nr.saturating_sub(nu);
    if nra > ns {
        return Err(Error::Value(format!(
            "requested order {nr} exceeds the system order {n}"
        )));
    }
    let mut as_ = Mat::from_fn(ns, ns, |i, j| a[(nu + i, nu + j)]);
    let mut bs = Mat::from_fn(ns, m, |i, j| b[(nu + i, j)]);
    let mut cs = Mat::from_fn(p, ns, |i, j| c[(i, nu + j)]);
    let mut d = sys.d.clone();
    let mut t = Mat::<f64>::zeros(ns, ns);
    let mut ti = Mat::<f64>::zeros(ns, ns);
    let nrs = if matchdc {
        ab09bx(
            Dico::Continuous,
            Ab09axJob::Balanced,
            OrdSel::Fixed,
            nra,
            as_.as_mut(),
            bs.as_mut(),
            cs.as_mut(),
            d.as_mut(),
            t.as_mut(),
            ti.as_mut(),
            0.0,
            0.0,
        )?
        .nr
    } else {
        ab09ax(
            Dico::Continuous,
            Ab09axJob::Balanced,
            OrdSel::Fixed,
            nra,
            as_.as_mut(),
            bs.as_mut(),
            cs.as_mut(),
            t.as_mut(),
            ti.as_mut(),
            0.0,
        )?
        .nr
    };
    let k = nu + nrs;
    let ar = Mat::from_fn(k, k, |i, j| {
        if i < nu && j < nu {
            a[(i, j)]
        } else if i >= nu && j >= nu {
            as_[(i - nu, j - nu)]
        } else {
            0.0
        }
    });
    let br = Mat::from_fn(k, m, |i, j| if i < nu { b[(i, j)] } else { bs[(i - nu, j)] });
    let cr = Mat::from_fn(p, k, |i, j| if j < nu { c[(i, j)] } else { cs[(i, j - nu)] });
    StateSpace::new(ar, br, cr, if matchdc { d } else { sys.d.clone() })
}

/// Purpose: Balanced reduced-order models of a continuous-time system (`balanced_reduction`).
/// Rationale: Square-root balanced truncation (`'truncate'`, SLICOT AB09AD/AB09MD) or singular perturbation approximation (`'matchdc'`, AB09ND) with `job='B'`, `equil='N'`, as python calls through slycot; unstable parts (real part >= `alpha`) are retained.
/// Reference: Req: SRS-MODELSIMP-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, balanced_reduction
/// Reference: A. Varga, Balancing-free square-root algorithm for computing singular perturbation approximations, Proc. 30th IEEE CDC, 1991
///
/// One reduced system is returned per entry of `orders` (python returns a
/// bare system when given a scalar). `alpha` defaults to 0.
pub fn balanced_reduction(
    sys: &StateSpace,
    orders: &[usize],
    method: &str,
    alpha: Option<f64>,
) -> Result<Vec<StateSpace>> {
    let matchdc = match method {
        "truncate" => false,
        "matchdc" => true,
        _ => {
            return Err(Error::Value(
                "supported methods are 'truncate' or 'matchdc'".into(),
            ));
        }
    };
    let alpha = alpha.unwrap_or(0.0);
    orders.iter().map(|&nr| ab09_reduce(sys, nr, matchdc, alpha)).collect()
}

/// Purpose: Alias of [`balanced_reduction`] (`balred`).
/// Rationale: python defines `balred = balanced_reduction`.
/// Reference: Req: SRS-MODELSIMP-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, balred
pub fn balred(
    sys: &StateSpace,
    orders: &[usize],
    method: &str,
    alpha: Option<f64>,
) -> Result<Vec<StateSpace>> {
    balanced_reduction(sys, orders, method, alpha)
}

/// Purpose: Eliminate uncontrollable or unobservable states (`minimal_realization`).
/// Rationale: Delegates to the system's `minreal` (TB01PD for state space, pole-zero cancellation for transfer functions), as python.
/// Reference: Req: SRS-MODELSIMP-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, minimal_realization
///
/// With `verbose` the number of removed states is printed, as python does
/// by default.
pub fn minimal_realization(sys: &System, tol: Option<f64>, verbose: bool) -> Result<System> {
    let sysr = match sys {
        System::Ss(s) => System::Ss(s.minreal(tol.unwrap_or(0.0))?),
        System::Tf(t) => System::Tf(t.minreal(tol)?),
        System::Frd(_) => {
            return Err(Error::Type(
                "minimal realization requires a StateSpace or TransferFunction".into(),
            ));
        }
    };
    if verbose {
        let removed = sys.poles()?.len() as i64 - sysr.poles()?.len() as i64;
        println!("{removed} states have been removed from the model");
    }
    Ok(sysr)
}

/// Purpose: Alias of [`minimal_realization`] (`minreal`).
/// Rationale: python defines `minreal = minimal_realization`.
/// Reference: Req: SRS-MODELSIMP-010, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, minreal
pub fn minreal(sys: &System, tol: Option<f64>, verbose: bool) -> Result<System> {
    minimal_realization(sys, tol, verbose)
}

/// 3-D array `[i][j][k]`.
pub type Array3 = Vec<Vec<Vec<f64>>>;

fn transpose3(y: &Array3) -> Array3 {
    let (a, b, c) = (y.len(), y[0].len(), y[0][0].len());
    (0..c)
        .map(|k| (0..b).map(|j| (0..a).map(|i| y[i][j][k]).collect()).collect())
        .collect()
}

/// python `_block_hankel(Y, m, n)` for `Y` of shape `(q, p, l)`.
fn block_hankel(y: &Array3, off: usize, m: usize, n: usize) -> Mat<f64> {
    let (q, p) = (y.len(), y[0].len());
    Mat::from_fn(q * m, p * n, |row, col| {
        let (r, i) = (row / q, row % q);
        let (c, j) = (col / p, col % p);
        y[i][j][off + r + c]
    })
}

/// Purpose: Eigensystem realization algorithm (`eigensys_realization`).
/// Rationale: SVD of the block Hankel matrix of Markov parameters and the balanced realization of rank `r`, exactly as python.
/// Reference: Req: SRS-MODELSIMP-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, eigensys_realization
/// Reference: J.-N. Juang, R. S. Pappa, An eigensystem realization algorithm for modal parameter identification and model reduction, J. Guidance 8(5), 1985
///
/// `yy[q][p][l]` are impulse response samples (output, input, time); with
/// `transpose` the data are `[l][p][q]`. `m`, `n` default to `2 r`. The
/// input matrix is scaled by the sampling time of `dt` (1 for `True`).
/// Returns the realization and the singular values of the Hankel matrix.
pub fn eigensys_realization(
    yy: &Array3,
    r: usize,
    m: Option<usize>,
    n: Option<usize>,
    dt: Timebase,
    transpose: bool,
) -> Result<(StateSpace, Vec<f64>)> {
    if yy.is_empty() || yy[0].is_empty() || yy[0][0].is_empty() {
        return Err(Error::Value("empty response data".into()));
    }
    let y = if transpose { transpose3(yy) } else { yy.clone() };
    let (q, p, l) = (y.len(), y[0].len(), y[0][0].len());
    let m = m.unwrap_or(2 * r);
    let n = n.unwrap_or(2 * r);
    if m * q < r || n * p < r {
        return Err(Error::Value("Hankel parameters are to small".into()));
    }
    if l < 1 + m + n {
        return Err(Error::Value(
            "not enough data for requested number of parameters".into(),
        ));
    }
    let h = block_hankel(&y, 1, m, n + 1);
    let hf = Mat::from_fn(q * m, p * n, |i, j| h[(i, j)]);
    let hl = Mat::from_fn(q * m, p * n, |i, j| h[(i, j + p)]);
    let (u, s, v) = svd(hf.as_ref())?;
    let ur = Mat::from_fn(q * m, r, |i, j| u[(i, j)]);
    let vr = Mat::from_fn(p * n, r, |i, j| v[(i, j)]);
    let sinv = Mat::from_fn(r, r, |i, j| if i == j { 1.0 / s[i].sqrt() } else { 0.0 });
    let scale = dt.sampling_time().unwrap_or(1.0);
    let ar = &sinv * ur.transpose() * &hl * &vr * &sinv;
    let hf0 = Mat::from_fn(q * m, p, |i, j| hf[(i, j)]);
    let br = (&sinv * ur.transpose() * &hf0) * scale;
    let hfq = Mat::from_fn(q, p * n, |i, j| hf[(i, j)]);
    let cr = &hfq * &vr * &sinv;
    let dr = Mat::from_fn(q, p, |i, j| y[i][j][0]);
    Ok((StateSpace::new_dt(ar, br, cr, dr, dt)?, s))
}

/// Purpose: Alias of [`eigensys_realization`] (`era`).
/// Rationale: python defines `era = eigensys_realization`.
/// Reference: Req: SRS-MODELSIMP-011, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, era
pub fn era(
    yy: &Array3,
    r: usize,
    m: Option<usize>,
    n: Option<usize>,
    dt: Timebase,
    transpose: bool,
) -> Result<(StateSpace, Vec<f64>)> {
    eigensys_realization(yy, r, m, n, dt, transpose)
}

/// Purpose: Keyword arguments of `markov`.
/// Rationale: Defaults equal python's (`m=None`, `transpose=False`, `dt=None` meaning 1, `truncate=False`).
/// Reference: Req: SRS-MODELSIMP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, markov
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MarkovOptions {
    /// Number of Markov parameters (default: data length).
    pub m: Option<usize>,
    /// Data are given time-first (`[time][signal]`) and the result is `[m][p][q]`.
    pub transpose: bool,
    /// Sampling time used to scale the result (default 1).
    pub dt: Option<f64>,
    /// Drop the first `m` samples (python `truncate`).
    pub truncate: bool,
}

/// Purpose: Markov parameters (impulse response samples) from input/output data (`markov`).
/// Rationale: Least-squares solution of the block Toeplitz data equation with numpy's `lstsq` cutoff, as python.
/// Constraints: python's `UserWarning` for insufficient data is written to stderr. The `TimeResponseData` overload is expressed by passing its `outputs` and `inputs`.
/// Reference: Req: SRS-MODELSIMP-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/modelsimp.py, markov
/// Reference: J.-N. Juang, M. Phan, Identification and Control of Mechanical Systems, Cambridge University Press, 2001
///
/// `y` is `q x l` and `u` is `p x l` (or `l x q`, `l x p` with
/// `transpose`). Returns `H[q][p][m]` (`H[m][p][q]` with `transpose`).
pub fn markov(y: &Mat<f64>, u: &Mat<f64>, opts: &MarkovOptions) -> Result<Array3> {
    let (ymat, umat) = if opts.transpose {
        (y.transpose().to_owned(), u.transpose().to_owned())
    } else {
        (y.clone(), u.clone())
    };
    if umat.ncols() != ymat.ncols() {
        return Err(Error::Dimension(
            "Input and output data are of different lengths".into(),
        ));
    }
    let l = umat.ncols();
    let m = opts.m.unwrap_or(l);
    let t = if opts.truncate { m } else { 0 };
    let (q, p) = (ymat.nrows(), umat.nrows());
    if m * p > l.saturating_sub(t) {
        eprintln!("UserWarning: Not enough data for requested number of parameters");
    }
    let rows = l.saturating_sub(t);
    // UU[k, i*p + j] = U[j, k + t - i]
    let uu = Mat::from_fn(rows, p * m, |k, c| {
        let (i, j) = (c / p, c % p);
        let kk = k + t;
        if kk >= i { umat[(j, kk - i)] } else { 0.0 }
    });
    let yy = Mat::from_fn(rows, q, |k, j| ymat[(j, k + t)]);
    let ht = lstsq(&uu, &yy)?;
    let dt = opts.dt.unwrap_or(1.0);
    // H[out][in][time] = HT[time*p + in, out] / dt
    let h: Array3 = (0..q)
        .map(|o| (0..p).map(|i| (0..m).map(|k| ht[(k * p + i, o)] / dt).collect()).collect())
        .collect();
    Ok(if opts.transpose { transpose3(&h) } else { h })
}

/// Minimum-norm least squares (`np.linalg.lstsq(a, b, rcond=None)`).
fn lstsq(a: &Mat<f64>, b: &Mat<f64>) -> Result<Mat<f64>> {
    let (u, s, v) = svd(a.as_ref())?;
    let cutoff = f64::EPSILON * a.nrows().max(a.ncols()) as f64 * s.first().copied().unwrap_or(0.0);
    let k = s.len();
    let utb = u.transpose() * b;
    let z = Mat::from_fn(k, b.ncols(), |i, j| if s[i] > cutoff { utb[(i, j)] / s[i] } else { 0.0 });
    let vk = Mat::from_fn(v.nrows(), k, |i, j| v[(i, j)]);
    Ok(&vk * &z)
}
