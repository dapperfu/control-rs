//! State-space arithmetic and interconnection (`StateSpace.__add__`,
//! `__mul__`, `feedback`, `lft`, `append`, `__getitem__`, ...).

use std::ops::{Add, Div, Mul, Neg, Sub};

use super::StateSpace;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase, common_timebase, extended_system_name};
use crate::linalg::{Mat, MatRef, block_diag, eye, hstack, matrix_rank, select, solve, vstack};
use crate::xferfcn::TransferFunction;

fn sub(m: &Mat<f64>, r0: usize, r1: usize, c0: usize, c1: usize) -> Mat<f64> {
    Mat::from_fn(r1 - r0, c1 - c0, |i, j| m[(r0 + i, c0 + j)])
}

fn ss(a: Mat<f64>, b: Mat<f64>, c: Mat<f64>, d: Mat<f64>, dt: Timebase) -> Result<StateSpace> {
    StateSpace::raw(a, b, c, d, dt)
}

impl StateSpace {
    /// Negation (`__neg__`).
    pub fn neg(&self) -> Result<StateSpace> {
        ss(
            self.a.clone(),
            self.b.clone(),
            -&self.c,
            -&self.d,
            self.io.dt,
        )
    }

    /// Add a scalar to every feedthrough entry (`sys + k`).
    pub fn add_scalar(&self, k: f64) -> Result<StateSpace> {
        let d = Mat::from_fn(self.d.nrows(), self.d.ncols(), |i, j| self.d[(i, j)] + k);
        ss(
            self.a.clone(),
            self.b.clone(),
            self.c.clone(),
            d,
            self.io.dt,
        )
    }

    /// Add a constant matrix (`sys + K`).
    pub fn add_mat(&self, k: MatRef<'_, f64>) -> Result<StateSpace> {
        let s = if self.issiso() {
            self.rmul_mat(Mat::<f64>::ones(k.nrows(), k.ncols()).as_ref())?
        } else {
            self.clone()
        };
        if s.ninputs() != k.nrows() || s.d.ncols() != k.ncols() {
            return Err(Error::Value("array has incompatible shape".into()));
        }
        ss(s.a.clone(), s.b.clone(), s.c.clone(), &s.d + k, s.io.dt)
    }

    /// Parallel connection (`sys1 + sys2`).
    pub fn add(&self, other: &StateSpace) -> Result<StateSpace> {
        let (mut s, mut o) = (self.clone(), other.clone());
        if s.issiso() && !o.issiso() {
            s = s.rmul_mat(Mat::<f64>::ones(o.noutputs(), o.ninputs()).as_ref())?;
        } else if !s.issiso() && o.issiso() {
            o = o.rmul_mat(Mat::<f64>::ones(s.noutputs(), s.ninputs()).as_ref())?;
        }
        if s.ninputs() != o.ninputs() || s.noutputs() != o.noutputs() {
            return Err(Error::Value(
                "can't add systems with incompatible inputs and outputs".into(),
            ));
        }
        let dt = common_timebase(s.io.dt, o.io.dt)?;
        let a = block_diag(&[s.a.as_ref(), o.a.as_ref()]);
        let b = vstack(&[s.b.as_ref(), o.b.as_ref()])?;
        let c = hstack(&[s.c.as_ref(), o.c.as_ref()])?;
        ss(a, b, c, &s.d + &o.d, dt)
    }

    /// Difference (`sys1 - sys2`).
    pub fn sub(&self, other: &StateSpace) -> Result<StateSpace> {
        self.add(&other.neg()?)
    }

    /// Multiply by a scalar (`sys * k`).
    pub fn mul_scalar(&self, k: f64) -> Result<StateSpace> {
        ss(
            self.a.clone(),
            &self.b * k,
            self.c.clone(),
            &self.d * k,
            self.io.dt,
        )
    }

    /// Right-multiply by a constant matrix (`sys @ K`, input side).
    pub fn mul_mat(&self, k: MatRef<'_, f64>) -> Result<StateSpace> {
        let s = if self.issiso() {
            append_n(self, k.nrows())?
        } else {
            self.clone()
        };
        if s.ninputs() != k.nrows() {
            return Err(Error::Value("array has incompatible shape".into()));
        }
        ss(s.a.clone(), &s.b * k, s.c.clone(), &s.d * k, s.io.dt)
    }

    /// Left-multiply by a constant matrix (`K * sys`, output side).
    pub fn rmul_mat(&self, k: MatRef<'_, f64>) -> Result<StateSpace> {
        let s = if self.issiso() {
            append_n(self, k.ncols())?
        } else {
            self.clone()
        };
        if s.noutputs() != k.ncols() {
            return Err(Error::Value("array has incompatible shape".into()));
        }
        ss(s.a.clone(), s.b.clone(), k * &s.c, k * &s.d, s.io.dt)
    }

    /// Series connection `self * other` (`other` feeds `self`).
    pub fn mul(&self, other: &StateSpace) -> Result<StateSpace> {
        let (mut s, mut o) = (self.clone(), other.clone());
        if s.issiso() && !o.issiso() {
            s = append_n(&s, o.noutputs())?;
        } else if !s.issiso() && o.issiso() {
            o = append_n(&o, s.ninputs())?;
        }
        if s.ninputs() != o.noutputs() {
            return Err(Error::Value(
                "can't multiply systems with incompatible inputs and outputs".into(),
            ));
        }
        let dt = common_timebase(s.io.dt, o.io.dt)?;
        let (no, ns) = (o.a.nrows(), s.a.nrows());
        let a = vstack(&[
            hstack(&[o.a.as_ref(), Mat::<f64>::zeros(no, ns).as_ref()])?.as_ref(),
            hstack(&[(&s.b * &o.c).as_ref(), s.a.as_ref()])?.as_ref(),
        ])?;
        let b = vstack(&[o.b.as_ref(), (&s.b * &o.d).as_ref()])?;
        let c = hstack(&[(&s.d * &o.c).as_ref(), s.c.as_ref()])?;
        ss(a, b, c, &s.d * &o.d, dt)
    }

    /// Divide by a scalar (`sys / k`).
    pub fn div_scalar(&self, k: f64) -> Result<StateSpace> {
        self.mul_scalar(1.0 / k)
    }

    /// Divide by a system (`sys1 / sys2 = sys1 * sys2**-1`).
    pub fn div(&self, other: &StateSpace) -> Result<StateSpace> {
        self.mul(&other.pow(-1)?)
    }

    /// Integer power (`sys ** k`); negative powers need an invertible `D`.
    pub fn pow(&self, k: i32) -> Result<StateSpace> {
        if self.ninputs() != self.noutputs() {
            return Err(Error::Type("power requires a square system".into()));
        }
        match k {
            k if k < -1 => self.pow(-1)?.pow(-k),
            -1 => {
                let di = crate::linalg::inv(self.d.as_ref()).map_err(|_| {
                    Error::Type("D matrix is singular; cannot invert system".into())
                })?;
                let ai = &self.a - &self.b * &di * &self.c;
                let bi = &self.b * &di;
                let ci = -(&di * &self.c);
                ss(ai, bi, ci, di, self.io.dt)
            }
            0 => ss(
                Mat::zeros(0, 0),
                Mat::zeros(0, self.ninputs()),
                Mat::zeros(self.ninputs(), 0),
                eye(self.ninputs()),
                self.io.dt,
            ),
            1 => Ok(self.clone()),
            _ => self.mul(&self.pow(k - 1)?),
        }
    }

    /// Purpose: Feedback interconnection with another system (`StateSpace.feedback`).
    /// Rationale: Same closed-loop formulas as python, solving `F = I - sign*D2*D1` once for both right-hand sides.
    /// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/statesp.py, StateSpace.feedback
    pub fn feedback(&self, other: &StateSpace, sign: f64) -> Result<StateSpace> {
        if self.ninputs() != other.noutputs() || self.noutputs() != other.ninputs() {
            return Err(Error::Value(
                "State space systems don't have compatible inputs/outputs for feedback.".into(),
            ));
        }
        let dt = common_timebase(self.io.dt, other.io.dt)?;
        let (a1, b1, c1, d1) = (&self.a, &self.b, &self.c, &self.d);
        let (a2, b2, c2, d2) = (&other.a, &other.b, &other.c, &other.d);
        let m1 = self.ninputs();
        let f = eye(m1) - sign * (d2 * d1);
        if matrix_rank(f.as_ref(), None)? != m1 {
            return Err(Error::Value(
                "I - sign * D2 * D1 is singular to working precision.".into(),
            ));
        }
        let e = solve(f.as_ref(), hstack(&[d2.as_ref(), c2.as_ref()])?.as_ref())?;
        let m2 = other.ninputs();
        let e_d2 = sub(&e, 0, m1, 0, m2);
        let e_c2 = sub(&e, 0, m1, m2, e.ncols());
        let t1 = eye(self.noutputs()) + sign * (d1 * &e_d2);
        let t2 = eye(m1) + sign * (&e_d2 * d1);
        let a = vstack(&[
            hstack(&[
                (a1 + sign * (b1 * &e_d2 * c1)).as_ref(),
                (sign * (b1 * &e_c2)).as_ref(),
            ])?
            .as_ref(),
            hstack(&[
                (b2 * &t1 * c1).as_ref(),
                (a2 + sign * (b2 * d1 * &e_c2)).as_ref(),
            ])?
            .as_ref(),
        ])?;
        let b = vstack(&[(b1 * &t2).as_ref(), (b2 * d1 * &t2).as_ref()])?;
        let c = hstack(&[(&t1 * c1).as_ref(), (sign * (d1 * &e_c2)).as_ref()])?;
        ss(a, b, c, d1 * &t2, dt)
    }

    /// Unity/static gain feedback `sys.feedback(k)` with `k*I`.
    pub fn feedback_scalar(&self, k: f64, sign: f64) -> Result<StateSpace> {
        let g = StateSpace::static_gain(
            Mat::from_fn(self.ninputs(), self.noutputs(), |i, j| {
                if i == j { k } else { 0.0 }
            }),
            None,
        )?;
        self.feedback(&g, sign)
    }

    /// Purpose: Linear fractional transformation (`StateSpace.lft`).
    /// Rationale: Direct port of python's block formulas; `nu`/`ny` of `None` mean python's `-1` default.
    /// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/statesp.py, StateSpace.lft
    /// Reference: S. Skogestad, I. Postlethwaite, Multivariable Feedback Control, 2nd ed., 2005, p. 512
    pub fn lft(
        &self,
        other: &StateSpace,
        nu: Option<usize>,
        ny: Option<usize>,
    ) -> Result<StateSpace> {
        let ny = ny.unwrap_or_else(|| other.ninputs().min(self.noutputs()));
        let nu = nu.unwrap_or_else(|| other.noutputs().min(self.ninputs()));
        if ny > self.noutputs()
            || nu > self.ninputs()
            || ny > other.ninputs()
            || nu > other.noutputs()
        {
            return Err(Error::Value("lft: nu/ny exceed system dimensions".into()));
        }
        let dt = common_timebase(self.io.dt, other.io.dt)?;
        let (n, nb) = (self.nstates(), other.nstates());
        let (m, p, mb, pb) = (
            self.ninputs(),
            self.noutputs(),
            other.ninputs(),
            other.noutputs(),
        );
        let a = &self.a;
        let b1 = sub(&self.b, 0, n, 0, m - nu);
        let b2 = sub(&self.b, 0, n, m - nu, m);
        let c1 = sub(&self.c, 0, p - ny, 0, n);
        let c2 = sub(&self.c, p - ny, p, 0, n);
        let d11 = sub(&self.d, 0, p - ny, 0, m - nu);
        let d12 = sub(&self.d, 0, p - ny, m - nu, m);
        let d21 = sub(&self.d, p - ny, p, 0, m - nu);
        let d22 = sub(&self.d, p - ny, p, m - nu, m);
        let abar = &other.a;
        let bbar1 = sub(&other.b, 0, nb, 0, ny);
        let bbar2 = sub(&other.b, 0, nb, ny, mb);
        let cbar1 = sub(&other.c, 0, nu, 0, nb);
        let cbar2 = sub(&other.c, nu, pb, 0, nb);
        let dbar11 = sub(&other.d, 0, nu, 0, ny);
        let dbar12 = sub(&other.d, 0, nu, ny, mb);
        let dbar21 = sub(&other.d, nu, pb, 0, ny);
        let dbar22 = sub(&other.d, nu, pb, ny, mb);
        let f = vstack(&[
            hstack(&[eye(ny).as_ref(), (-&d22).as_ref()])?.as_ref(),
            hstack(&[(-&dbar11).as_ref(), eye(nu).as_ref()])?.as_ref(),
        ])?;
        if matrix_rank(f.as_ref(), None)? != ny + nu {
            return Err(Error::Value(
                "LFT not well-posed to working precision.".into(),
            ));
        }
        let z = |r, c| Mat::<f64>::zeros(r, c);
        let rhs = vstack(&[
            hstack(&[
                c2.as_ref(),
                z(ny, nb).as_ref(),
                d21.as_ref(),
                z(ny, mb - ny).as_ref(),
            ])?
            .as_ref(),
            hstack(&[
                z(nu, n).as_ref(),
                cbar1.as_ref(),
                z(nu, m - nu).as_ref(),
                dbar12.as_ref(),
            ])?
            .as_ref(),
        ])?;
        let th = solve(f.as_ref(), rhs.as_ref())?;
        let w = th.ncols();
        let t11 = sub(&th, 0, ny, 0, n);
        let t12 = sub(&th, 0, ny, n, n + nb);
        let t21 = sub(&th, ny, ny + nu, 0, n);
        let t22 = sub(&th, ny, ny + nu, n, n + nb);
        let h11 = sub(&th, 0, ny, n + nb, n + nb + m - nu);
        let h12 = sub(&th, 0, ny, n + nb + m - nu, w);
        let h21 = sub(&th, ny, ny + nu, n + nb, n + nb + m - nu);
        let h22 = sub(&th, ny, ny + nu, n + nb + m - nu, w);
        let blk = |tl: Mat<f64>, tr: Mat<f64>, bl: Mat<f64>, br: Mat<f64>| -> Result<Mat<f64>> {
            vstack(&[
                hstack(&[tl.as_ref(), tr.as_ref()])?.as_ref(),
                hstack(&[bl.as_ref(), br.as_ref()])?.as_ref(),
            ])
        };
        let ares = blk(
            a + &b2 * &t21,
            &b2 * &t22,
            &bbar1 * &t11,
            abar + &bbar1 * &t12,
        )?;
        let bres = blk(
            &b1 + &b2 * &h21,
            &b2 * &h22,
            &bbar1 * &h11,
            &bbar2 + &bbar1 * &h12,
        )?;
        let cres = blk(
            &c1 + &d12 * &t21,
            &d12 * &t22,
            &dbar21 * &t11,
            &cbar2 + &dbar21 * &t12,
        )?;
        let dres = blk(
            &d11 + &d12 * &h21,
            &d12 * &h22,
            &dbar21 * &h11,
            &dbar22 + &dbar21 * &h12,
        )?;
        ss(ares, bres, cres, dres, dt)
    }

    /// Purpose: Append a second model, block-diagonally (`StateSpace.append`).
    /// Rationale: Inputs, outputs and states of `other` follow those of `self`.
    /// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/statesp.py, StateSpace.append
    pub fn append(&self, other: &StateSpace) -> Result<StateSpace> {
        let dt = common_timebase(self.io.dt, other.io.dt)?;
        ss(
            block_diag(&[self.a.as_ref(), other.a.as_ref()]),
            block_diag(&[self.b.as_ref(), other.b.as_ref()]),
            block_diag(&[self.c.as_ref(), other.c.as_ref()]),
            block_diag(&[self.d.as_ref(), other.d.as_ref()]),
            dt,
        )
    }

    /// Purpose: Subsystem from output and input indices (`sys[outputs, inputs]`).
    /// Rationale: Python `__getitem__`; names are carried and the system name gets the `indexed` prefix/suffix.
    /// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/statesp.py, StateSpace.__getitem__
    pub fn subsystem(&self, outputs: &[usize], inputs: &[usize]) -> Result<StateSpace> {
        if outputs.iter().any(|&i| i >= self.noutputs())
            || inputs.iter().any(|&j| j >= self.ninputs())
        {
            return Err(Error::Index("index out of range".into()));
        }
        let all: Vec<usize> = (0..self.nstates()).collect();
        let mut s = ss(
            self.a.clone(),
            select(self.b.as_ref(), &all, inputs),
            select(self.c.as_ref(), outputs, &all),
            select(self.d.as_ref(), outputs, inputs),
            self.io.dt,
        )?;
        s.io.name = extended_system_name(&self.io.name, "", "", Some("indexed"));
        s.io.inputs = inputs.iter().map(|&j| self.io.inputs[j].clone()).collect();
        s.io.outputs = outputs
            .iter()
            .map(|&i| self.io.outputs[i].clone())
            .collect();
        s.io.states = self.io.states.clone();
        Ok(s)
    }

    /// Subsystem by signal names / patterns.
    pub fn subsystem_by_name(&self, outputs: &[&str], inputs: &[&str]) -> Result<StateSpace> {
        let o = self
            .find_outputs(outputs)
            .ok_or_else(|| Error::Index(format!("unknown outputs {outputs:?}")))?;
        let i = self
            .find_inputs(inputs)
            .ok_or_else(|| Error::Index(format!("unknown inputs {inputs:?}")))?;
        self.subsystem(&o, &i)
    }
}

/// `bdalg.append(*[sys] * n)`.
pub(crate) fn append_n(sys: &StateSpace, n: usize) -> Result<StateSpace> {
    let mut out = sys.clone();
    for _ in 1..n {
        out = out.append(sys)?;
    }
    Ok(out)
}

macro_rules! ss_binop {
    ($tr:ident, $f:ident, $m:ident, $ms:ident) => {
        impl $tr<&StateSpace> for &StateSpace {
            type Output = Result<StateSpace>;
            fn $f(self, rhs: &StateSpace) -> Result<StateSpace> {
                StateSpace::$m(self, rhs)
            }
        }
        impl $tr<StateSpace> for StateSpace {
            type Output = Result<StateSpace>;
            fn $f(self, rhs: StateSpace) -> Result<StateSpace> {
                StateSpace::$m(&self, &rhs)
            }
        }
        impl $tr<f64> for &StateSpace {
            type Output = Result<StateSpace>;
            fn $f(self, rhs: f64) -> Result<StateSpace> {
                $ms(self, rhs)
            }
        }
        impl $tr<&TransferFunction> for &StateSpace {
            type Output = Result<StateSpace>;
            fn $f(self, rhs: &TransferFunction) -> Result<StateSpace> {
                StateSpace::$m(self, &StateSpace::from_tf(rhs)?)
            }
        }
    };
}

fn add_s(s: &StateSpace, k: f64) -> Result<StateSpace> {
    s.add_scalar(k)
}
fn sub_s(s: &StateSpace, k: f64) -> Result<StateSpace> {
    s.add_scalar(-k)
}
fn mul_s(s: &StateSpace, k: f64) -> Result<StateSpace> {
    s.mul_scalar(k)
}
fn div_s(s: &StateSpace, k: f64) -> Result<StateSpace> {
    s.div_scalar(k)
}

ss_binop!(Add, add, add, add_s);
ss_binop!(Sub, sub, sub, sub_s);
ss_binop!(Mul, mul, mul, mul_s);
ss_binop!(Div, div, div, div_s);

impl Neg for &StateSpace {
    type Output = Result<StateSpace>;
    fn neg(self) -> Result<StateSpace> {
        StateSpace::neg(self)
    }
}

impl Add<&StateSpace> for f64 {
    type Output = Result<StateSpace>;
    fn add(self, rhs: &StateSpace) -> Result<StateSpace> {
        rhs.add_scalar(self)
    }
}
impl Sub<&StateSpace> for f64 {
    type Output = Result<StateSpace>;
    fn sub(self, rhs: &StateSpace) -> Result<StateSpace> {
        rhs.neg()?.add_scalar(self)
    }
}
impl Mul<&StateSpace> for f64 {
    type Output = Result<StateSpace>;
    fn mul(self, rhs: &StateSpace) -> Result<StateSpace> {
        rhs.mul_scalar(self)
    }
}
impl Div<&StateSpace> for f64 {
    type Output = Result<StateSpace>;
    fn div(self, rhs: &StateSpace) -> Result<StateSpace> {
        rhs.pow(-1)?.mul_scalar(self)
    }
}
