//! Block diagram algebra (port of `control/bdalg.py`).
//!
//! Python's dynamic operand types are modelled by [`System`] (an LTI
//! system) and [`Block`] (a system or a constant gain matrix). As in python,
//! the result of a binary operation has the type of the left operand unless
//! either operand is frequency response data, in which case it is FRD.

use crate::error::{Error, Result};
use crate::frdata::{FrequencyResponseData, convert_to_frd};
use crate::iosys::{InputOutputSystem, IoOptions, Timebase};
use crate::linalg::Mat;
use crate::lti::System;
use crate::statesp::StateSpace;
use crate::xferfcn::TransferFunction;

/// Purpose: Operand of block diagram functions that accept a system or a constant (python `sys1`/`sys2`, array-likes of `combine_tf`).
/// Rationale: An explicit enum replaces python's runtime type inspection of scalars, arrays and I/O systems.
/// Reference: Req: SRS-BDALG-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, feedback
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    /// An LTI system.
    Sys(System),
    /// A constant gain matrix (a scalar is a 1x1 matrix; a 1-D array is one row).
    Gain(Mat<f64>),
}

impl From<System> for Block {
    fn from(s: System) -> Self {
        Block::Sys(s)
    }
}
impl From<StateSpace> for Block {
    fn from(s: StateSpace) -> Self {
        Block::Sys(System::Ss(s))
    }
}
impl From<TransferFunction> for Block {
    fn from(s: TransferFunction) -> Self {
        Block::Sys(System::Tf(s))
    }
}
impl From<FrequencyResponseData> for Block {
    fn from(s: FrequencyResponseData) -> Self {
        Block::Sys(System::Frd(s))
    }
}
impl From<f64> for Block {
    fn from(k: f64) -> Self {
        Block::Gain(Mat::from_fn(1, 1, |_, _| k))
    }
}
impl From<Mat<f64>> for Block {
    fn from(k: Mat<f64>) -> Self {
        Block::Gain(k)
    }
}

/// Apply the python `update_names(**kwargs)` keywords (`name`, `inputs`, `outputs`, `states`).
fn rename(sys: &mut System, opts: &IoOptions) -> Result<()> {
    if opts.dt.is_some() {
        return Err(Error::Type("unrecognized keywords: 'dt'".into()));
    }
    sys.update_names(
        opts.name.as_deref(),
        opts.inputs.clone(),
        opts.outputs.clone(),
        opts.states.clone(),
    )
}

/// Bring `r` to the type of `l` (FRD wins over everything).
fn promote(l: &System, r: &System) -> Result<(System, System)> {
    Ok(match (l, r) {
        (System::Frd(f), _) => (l.clone(), System::Frd(convert_to_frd(r, &f.omega, 1, 1)?)),
        (_, System::Frd(f)) => (System::Frd(convert_to_frd(l, &f.omega, 1, 1)?), r.clone()),
        (System::Ss(_), _) => (l.clone(), System::Ss(r.to_ss()?)),
        (System::Tf(_), _) => (l.clone(), System::Tf(r.to_tf()?)),
    })
}

/// `l * r` with python's type promotion.
fn sys_mul(l: &System, r: &System) -> Result<System> {
    Ok(match promote(l, r)? {
        (System::Ss(a), System::Ss(b)) => System::Ss(a.mul(&b)?),
        (System::Tf(a), System::Tf(b)) => System::Tf(a.mul(&b)?),
        (System::Frd(a), System::Frd(b)) => System::Frd(a.mul(&b)?),
        _ => unreachable!("promote returns equal types"),
    })
}

/// `l + r` with python's type promotion.
fn sys_add(l: &System, r: &System) -> Result<System> {
    Ok(match promote(l, r)? {
        (System::Ss(a), System::Ss(b)) => System::Ss(a.add(&b)?),
        (System::Tf(a), System::Tf(b)) => System::Tf(a.add(&b)?),
        (System::Frd(a), System::Frd(b)) => System::Frd(a.add(&b)?),
        _ => unreachable!("promote returns equal types"),
    })
}

/// Purpose: Series connection of systems (`series`).
/// Rationale: `sys[n] * ... * sys[1] * sys[0]`, the same left fold as python's `reduce(lambda x, y: y * x, ...)`.
/// Reference: Req: SRS-BDALG-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, series
pub fn series(sys: &[System], opts: &IoOptions) -> Result<System> {
    let (first, rest) = sys
        .split_first()
        .ok_or_else(|| Error::Argument("series requires at least one system".into()))?;
    let mut out = first.clone();
    for s in rest {
        out = sys_mul(s, &out)?;
    }
    rename(&mut out, opts)?;
    Ok(out)
}

/// Purpose: Parallel connection of systems (`parallel`).
/// Rationale: `sys[0] + sys[1] + ...` as python's `reduce(lambda x, y: x + y, ...)`.
/// Reference: Req: SRS-BDALG-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, parallel
pub fn parallel(sys: &[System], opts: &IoOptions) -> Result<System> {
    let (first, rest) = sys
        .split_first()
        .ok_or_else(|| Error::Argument("parallel requires at least one system".into()))?;
    let mut out = first.clone();
    for s in rest {
        out = sys_add(&out, s)?;
    }
    rename(&mut out, opts)?;
    Ok(out)
}

/// Purpose: Negate a system (`negate`).
/// Rationale: Delegates to each system type's unary minus, as python's `-sys`.
/// Reference: Req: SRS-BDALG-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, negate
pub fn negate(sys: &System, opts: &IoOptions) -> Result<System> {
    let mut out = match sys {
        System::Ss(s) => System::Ss(s.neg()?),
        System::Tf(s) => System::Tf(s.neg()?),
        System::Frd(s) => System::Frd(s.neg()?),
    };
    rename(&mut out, opts)?;
    Ok(out)
}

/// Static-gain state space (square 1x1 gains broadcast to `k I` for square `like`).
fn gain_ss(k: &Mat<f64>, like: Option<&StateSpace>) -> Result<StateSpace> {
    if let Some(s) = like {
        if k.nrows() == 1 && k.ncols() == 1 && s.ninputs() == s.noutputs() {
            let n = s.ninputs();
            let g = k[(0, 0)];
            return StateSpace::static_gain(
                Mat::from_fn(n, n, |i, j| if i == j { g } else { 0.0 }),
                None,
            );
        }
    }
    StateSpace::static_gain(k.clone(), None)
}

/// Purpose: Feedback interconnection of two systems (`feedback`).
/// Rationale: Constants are converted with the type of the other operand (transfer function when possible, FRD on the FRD grid, otherwise state space) and the left operand's `feedback` method is used, as in python.
/// Reference: Req: SRS-BDALG-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, feedback
///
/// `sys2` defaults to unity (`Block::from(1.0)`) and `sign` to `-1.0` in
/// python; both must be given explicitly here.
pub fn feedback(sys1: &Block, sys2: &Block, sign: f64, opts: &IoOptions) -> Result<System> {
    let s1 = match sys1 {
        Block::Sys(s) => s.clone(),
        Block::Gain(k) => match sys2 {
            Block::Gain(_) | Block::Sys(System::Tf(_)) => System::Tf(TransferFunction::from_gain(k)?),
            Block::Sys(System::Frd(f)) => System::Frd(convert_to_frd(
                &System::Tf(TransferFunction::from_gain(k)?),
                &f.omega,
                1,
                1,
            )?),
            Block::Sys(System::Ss(_)) => System::Ss(gain_ss(k, None)?),
        },
    };
    let mut out = match &s1 {
        System::Ss(s) => {
            let o = match sys2 {
                Block::Gain(k) => gain_ss(k, Some(s))?,
                Block::Sys(x) => x.to_ss()?,
            };
            System::Ss(s.feedback(&o, sign)?)
        }
        System::Tf(t) => match sys2 {
            Block::Gain(k) if k.nrows() == 1 && k.ncols() == 1 => {
                System::Tf(t.feedback_scalar(k[(0, 0)], sign)?)
            }
            Block::Gain(k) => System::Tf(t.feedback(&TransferFunction::from_gain(k)?, sign)?),
            Block::Sys(x) => System::Tf(t.feedback(&x.to_tf()?, sign)?),
        },
        System::Frd(f) => {
            let o = match sys2 {
                Block::Gain(k) => System::Tf(TransferFunction::from_gain(k)?),
                Block::Sys(x) => x.clone(),
            };
            System::Frd(f.feedback(&o, sign)?)
        }
    };
    rename(&mut out, opts)?;
    Ok(out)
}

/// Purpose: Group systems by appending their inputs and outputs (`append`).
/// Rationale: Repeated block-diagonal `append` of the left operand's type, as python's loop over `s1.append(s)`.
/// Reference: Req: SRS-BDALG-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, append
pub fn append(sys: &[System], opts: &IoOptions) -> Result<System> {
    let (first, rest) = sys
        .split_first()
        .ok_or_else(|| Error::Argument("append requires at least one system".into()))?;
    let mut out = first.clone();
    for s in rest {
        out = match &out {
            System::Ss(a) => System::Ss(a.append(&s.to_ss()?)?),
            System::Tf(a) => System::Tf(a.append(&s.to_tf()?)?),
            System::Frd(a) => System::Frd(a.append(s)?),
        };
    }
    rename(&mut out, opts)?;
    Ok(out)
}

/// Purpose: Index-based interconnection of an appended system (`connect`, deprecated in python in favour of `interconnect`).
/// Rationale: Builds the python connection matrix `K` from `Q`, closes the loop with positive feedback and trims inputs and outputs with selection matrices.
/// Constraints: Indices are 1-based as in python; out-of-range indices raise `Error::Index` (python's off-by-one check is made strict). The python `FutureWarning` is not emitted.
/// Reference: Req: SRS-BDALG-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, connect
///
/// Each row of `q` is `[input, output1, output2, ...]`; a negative output
/// index means negative feedback and `0` means no connection.
pub fn connect(sys: &StateSpace, q: &[Vec<i64>], inputv: &[i64], outputv: &[i64]) -> Result<StateSpace> {
    let (m, p) = (sys.ninputs() as i64, sys.noutputs() as i64);
    let bad: Vec<i64> = inputv.iter().copied().filter(|&u| u < 1 || u > m).collect();
    if !bad.is_empty() {
        return Err(Error::Index(format!("inputv index {bad:?} out of bounds")));
    }
    let bad: Vec<i64> = outputv.iter().copied().filter(|&y| y < 1 || y > p).collect();
    if !bad.is_empty() {
        return Err(Error::Index(format!("outputv index {bad:?} out of bounds")));
    }
    for r in q {
        match r.first() {
            Some(&u) if u >= 1 && u <= m => {}
            Some(&u) => return Err(Error::Index(format!("Q input index {u} out of bounds"))),
            None => return Err(Error::Index("Q row is empty".into())),
        }
        if let Some(&y) = r[1..].iter().find(|y| y.abs() > p) {
            return Err(Error::Index(format!("Q output index {y} out of bounds")));
        }
    }
    let mut k = Mat::<f64>::zeros(m as usize, p as usize);
    for r in q {
        let inp = (r[0] - 1) as usize;
        for &outp in &r[1..] {
            if outp < 0 {
                k[(inp, (-outp - 1) as usize)] = -1.0;
            } else if outp > 0 {
                k[(inp, (outp - 1) as usize)] = 1.0;
            }
        }
    }
    let cl = sys.feedback(&StateSpace::static_gain(k, None)?, 1.0)?;
    let utrim = Mat::from_fn(m as usize, inputv.len(), |r, c| {
        if r as i64 == inputv[c] - 1 { 1.0 } else { 0.0 }
    });
    let ytrim = Mat::from_fn(outputv.len(), p as usize, |r, c| {
        if c as i64 == outputv[r] - 1 { 1.0 } else { 0.0 }
    });
    let (a, b, c, d) = (
        cl.a.clone(),
        &cl.b * &utrim,
        &ytrim * &cl.c,
        &ytrim * &cl.d * &utrim,
    );
    StateSpace::new_dt(a, b, c, d, cl.dt())
}

/// Purpose: Convert an array-like or transfer function to a transfer function with a required timebase (`_ensure_tf`).
/// Rationale: Gains become static transfer functions with unit denominators; a transfer function whose timebase differs from `dt` is an error, as in python.
/// Reference: Req: SRS-BDALG-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, _ensure_tf
pub fn ensure_tf(block: &Block, dt: Option<Timebase>) -> Result<TransferFunction> {
    match block {
        Block::Sys(System::Tf(t)) => {
            if let Some(dt) = dt {
                if t.dt() != dt {
                    return Err(Error::Value(format!(
                        "`arraylike_or_tf.dt={}` does not match argument `dt={}`.",
                        t.dt().repr(),
                        dt.repr()
                    )));
                }
            }
            Ok(t.clone())
        }
        Block::Sys(_) => Err(Error::Value(
            "`arraylike_or_tf` must only contain array_likes or transfer functions.".into(),
        )),
        Block::Gain(k) => {
            let num = (0..k.nrows())
                .map(|i| (0..k.ncols()).map(|j| vec![k[(i, j)]]).collect())
                .collect();
            let den = (0..k.nrows())
                .map(|_| (0..k.ncols()).map(|_| vec![1.0]).collect())
                .collect();
            TransferFunction::with_options(num, den, &IoOptions { dt, ..Default::default() })
        }
    }
}

/// Purpose: Combine a 2-D array of transfer functions (or gains) into one MIMO transfer function (`combine_tf`).
/// Rationale: Rows of blocks are concatenated element by element, checking output counts per block row and input counts per resulting row, as python does.
/// Reference: Req: SRS-BDALG-007, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, combine_tf
pub fn combine_tf(tf_array: &[Vec<Block>], opts: &IoOptions) -> Result<TransferFunction> {
    let mut dts: Vec<Timebase> = Vec::new();
    for b in tf_array.iter().flatten() {
        if let Block::Sys(s) = b {
            let d = s.dt();
            if d != Timebase::Unspecified && !dts.contains(&d) {
                dts.push(d);
            }
        }
    }
    if dts.len() > 1 {
        return Err(Error::Value(format!(
            "Time steps of transfer functions are mismatched: {:?}",
            dts.iter().map(|d| d.repr()).collect::<Vec<_>>()
        )));
    }
    let dt = dts.first().copied();
    let ensured = tf_array
        .iter()
        .map(|row| row.iter().map(|b| ensure_tf(b, dt)).collect::<Result<Vec<_>>>())
        .collect::<Result<Vec<_>>>()?;
    let mut num = Vec::new();
    let mut den = Vec::new();
    for (ri, row) in ensured.iter().enumerate() {
        let Some(first) = row.first() else {
            return Err(Error::Value("`tf_array` has too few dimensions.".into()));
        };
        for jo in 0..first.noutputs() {
            let mut nr = Vec::new();
            let mut dr = Vec::new();
            for col in row {
                if col.noutputs() != first.noutputs() {
                    return Err(Error::Value(format!(
                        "Mismatched number of transfer function outputs in row {ri}."
                    )));
                }
                for ji in 0..col.ninputs() {
                    nr.push(col.num[jo][ji].clone());
                    dr.push(col.den[jo][ji].clone());
                }
            }
            num.push(nr);
            den.push(dr);
        }
    }
    for (ri, row) in num.iter().enumerate() {
        if row.len() != num[0].len() {
            return Err(Error::Value(format!(
                "Mismatched number transfer function inputs in row {ri} of numerator."
            )));
        }
    }
    let o = IoOptions {
        dt: opts.dt.or(dt),
        ..opts.clone()
    };
    TransferFunction::with_options(num, den, &o)
}

/// Purpose: Split a MIMO transfer function into a 2-D array of SISO transfer functions (`split_tf`).
/// Rationale: Each element keeps the timebase, the matching input/output label and the system name, as python does.
/// Reference: Req: SRS-BDALG-008, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/bdalg.py, split_tf
pub fn split_tf(transfer_function: &TransferFunction) -> Result<Vec<Vec<TransferFunction>>> {
    let t = transfer_function;
    (0..t.noutputs())
        .map(|i| {
            (0..t.ninputs())
                .map(|j| {
                    TransferFunction::with_options(
                        vec![vec![t.num[i][j].clone()]],
                        vec![vec![t.den[i][j].clone()]],
                        &IoOptions {
                            dt: Some(t.dt()),
                            inputs: Some(t.input_labels()[j].as_str().into()),
                            outputs: Some(t.output_labels()[i].as_str().into()),
                            name: Some(t.name().to_string()),
                            states: None,
                        },
                    )
                })
                .collect()
        })
        .collect()
}
