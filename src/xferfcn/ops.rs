//! Transfer-function arithmetic and interconnection.

use std::ops::{Add, Div, Mul, Neg, Sub};

use super::{PolyMatrix, TransferFunction};
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, Timebase, common_timebase, extended_system_name};
use crate::linalg::{poly, polyadd, polymul, roots};
use crate::statesp::StateSpace;

fn add_siso(n1: &[f64], d1: &[f64], n2: &[f64], d2: &[f64]) -> (Vec<f64>, Vec<f64>) {
    (polyadd(&polymul(n1, d2), &polymul(n2, d1)), polymul(d1, d2))
}

fn tf(num: PolyMatrix, den: PolyMatrix, dt: Timebase) -> Result<TransferFunction> {
    TransferFunction::new_dt(num, den, dt)
}

impl TransferFunction {
    /// Constant gain matrix as a transfer function (`_convert_to_transfer_function(D)`).
    pub fn from_gain(d: &crate::linalg::Mat<f64>) -> Result<TransferFunction> {
        let num = (0..d.nrows())
            .map(|i| (0..d.ncols()).map(|j| vec![d[(i, j)]]).collect())
            .collect();
        let den = (0..d.nrows())
            .map(|_| (0..d.ncols()).map(|_| vec![1.0]).collect())
            .collect();
        TransferFunction::new_dt(num, den, Timebase::Unspecified)
    }

    /// Scalar times identity of the given size.
    fn scalar_eye(k: f64, n: usize) -> Result<TransferFunction> {
        TransferFunction::from_gain(&crate::linalg::Mat::from_fn(n, n, |i, j| {
            if i == j { k } else { 0.0 }
        }))
    }

    /// Negation (`__neg__`).
    pub fn neg(&self) -> Result<TransferFunction> {
        let num = self
            .num
            .iter()
            .map(|r| r.iter().map(|p| p.iter().map(|x| -x).collect()).collect())
            .collect();
        tf(num, self.den.clone(), self.io.dt)
    }

    /// Parallel connection (`__add__`).
    pub fn add(&self, other: &TransferFunction) -> Result<TransferFunction> {
        let (mut s, mut o) = (self.clone(), other.clone());
        if s.issiso() && !o.issiso() {
            s = TransferFunction::from_gain(&crate::linalg::Mat::<f64>::ones(
                o.noutputs(),
                o.ninputs(),
            ))?
            .mul_elementwise_siso(&s)?;
        } else if !s.issiso() && o.issiso() {
            o = TransferFunction::from_gain(&crate::linalg::Mat::<f64>::ones(
                s.noutputs(),
                s.ninputs(),
            ))?
            .mul_elementwise_siso(&o)?;
        }
        if s.ninputs() != o.ninputs() {
            return Err(Error::Value(format!(
                "The first summand has {} input(s), but the second has {}.",
                s.ninputs(),
                o.ninputs()
            )));
        }
        if s.noutputs() != o.noutputs() {
            return Err(Error::Value(format!(
                "The first summand has {} output(s), but the second has {}.",
                s.noutputs(),
                o.noutputs()
            )));
        }
        let dt = common_timebase(s.io.dt, o.io.dt)?;
        let (mut num, mut den) = (Vec::new(), Vec::new());
        for i in 0..s.noutputs() {
            let (mut nr, mut dr) = (Vec::new(), Vec::new());
            for j in 0..s.ninputs() {
                let (n, d) = add_siso(&s.num[i][j], &s.den[i][j], &o.num[i][j], &o.den[i][j]);
                nr.push(n);
                dr.push(d);
            }
            num.push(nr);
            den.push(dr);
        }
        tf(num, den, dt)
    }

    /// `K * sys` for a constant `K` and SISO `sys` as numpy broadcasting does
    /// (`np.ones((p, m)) * sys`): every entry becomes `K[i,j] * sys`.
    fn mul_elementwise_siso(&self, sys: &TransferFunction) -> Result<TransferFunction> {
        let num = self
            .num
            .iter()
            .map(|r| {
                r.iter()
                    .map(|k| sys.num[0][0].iter().map(|x| x * k[0]).collect())
                    .collect()
            })
            .collect();
        let den = self
            .num
            .iter()
            .map(|r| r.iter().map(|_| sys.den[0][0].clone()).collect())
            .collect();
        tf(num, den, sys.io.dt)
    }

    /// Add a scalar (`sys + k`).
    pub fn add_scalar(&self, k: f64) -> Result<TransferFunction> {
        let g = TransferFunction::from_gain(&crate::linalg::Mat::from_fn(
            self.noutputs(),
            self.ninputs(),
            |_, _| k,
        ))?;
        self.add(&g)
    }

    /// Difference (`__sub__`).
    pub fn sub(&self, other: &TransferFunction) -> Result<TransferFunction> {
        self.add(&other.neg()?)
    }

    /// Series connection `self * other` (`__mul__`).
    pub fn mul(&self, other: &TransferFunction) -> Result<TransferFunction> {
        let (mut s, mut o) = (self.clone(), other.clone());
        if s.issiso() && !o.issiso() {
            s = append_n(&s, o.noutputs())?;
        } else if !s.issiso() && o.issiso() {
            o = append_n(&o, s.ninputs())?;
        }
        if s.ninputs() != o.noutputs() {
            return Err(Error::Value(format!(
                "C = A * B: A has {} column(s) (input(s)), but B has {} row(s)\n(output(s)).",
                s.ninputs(),
                o.noutputs()
            )));
        }
        let dt = common_timebase(s.io.dt, o.io.dt)?;
        let (p, m) = (s.noutputs(), o.ninputs());
        let mut num = vec![vec![vec![0.0]; m]; p];
        let mut den = vec![vec![vec![1.0]; m]; p];
        for r in 0..p {
            for c in 0..m {
                for k in 0..s.ninputs() {
                    let ns = polymul(&s.num[r][k], &o.num[k][c]);
                    let ds = polymul(&s.den[r][k], &o.den[k][c]);
                    let (n, d) = add_siso(&num[r][c], &den[r][c], &ns, &ds);
                    num[r][c] = n;
                    den[r][c] = d;
                }
            }
        }
        tf(num, den, dt)
    }

    /// Multiply by a scalar (`sys * k` = `sys * (k I)`).
    pub fn mul_scalar(&self, k: f64) -> Result<TransferFunction> {
        self.mul(&TransferFunction::scalar_eye(k, self.ninputs())?)
    }

    /// Division (`__truediv__`): SISO, or MIMO divided by SISO.
    pub fn div(&self, other: &TransferFunction) -> Result<TransferFunction> {
        if !self.issiso() && other.issiso() {
            return self.mul(&append_n(&other.pow(-1)?, self.noutputs())?);
        }
        if !self.issiso() || !other.issiso() {
            return Err(Error::NotImplemented(
                "division of MIMO transfer functions is not supported".into(),
            ));
        }
        let dt = common_timebase(self.io.dt, other.io.dt)?;
        let num = polymul(&self.num[0][0], &other.den[0][0]);
        let den = polymul(&self.den[0][0], &other.num[0][0]);
        tf(vec![vec![num]], vec![vec![den]], dt)
    }

    /// Divide by a scalar.
    pub fn div_scalar(&self, k: f64) -> Result<TransferFunction> {
        self.div(&TransferFunction::scalar_eye(k, self.ninputs())?)
    }

    /// Integer power (`__pow__`).
    pub fn pow(&self, k: i32) -> Result<TransferFunction> {
        let one = || TransferFunction::new(vec![vec![vec![1.0]]], vec![vec![vec![1.0]]]);
        match k {
            0 => one(),
            k if k > 0 => self.mul(&self.pow(k - 1)?),
            _ => TransferFunction::mul(&TransferFunction::div(&one()?, self)?, &self.pow(k + 1)?),
        }
    }

    /// Purpose: SISO feedback interconnection (`TransferFunction.feedback`).
    /// Rationale: `num1 den2 / (den2 den1 - sign num2 num1)` as in python; MIMO raises `ControlMIMONotImplemented`.
    /// Reference: Req: SRS-XFERFCN-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/xferfcn.py, TransferFunction.feedback
    pub fn feedback(&self, other: &TransferFunction, sign: f64) -> Result<TransferFunction> {
        if !self.issiso() || !other.issiso() {
            return Err(Error::MimoNotImplemented(
                "TransferFunction.feedback is currently not implemented for MIMO systems.".into(),
            ));
        }
        let dt = common_timebase(self.io.dt, other.io.dt)?;
        let (n1, d1, n2, d2) = (
            &self.num[0][0],
            &self.den[0][0],
            &other.num[0][0],
            &other.den[0][0],
        );
        let num = polymul(n1, d2);
        let den = polyadd(
            &polymul(d2, d1),
            &polymul(n2, n1)
                .iter()
                .map(|x| -sign * x)
                .collect::<Vec<_>>(),
        );
        tf(vec![vec![num]], vec![vec![den]], dt)
    }

    /// Feedback with a static gain `k`.
    pub fn feedback_scalar(&self, k: f64, sign: f64) -> Result<TransferFunction> {
        self.feedback(&TransferFunction::scalar_eye(k, 1)?, sign)
    }

    /// Purpose: Append a second system block-diagonally (`TransferFunction.append`).
    /// Rationale: Off-diagonal blocks are zero transfer functions, as `combine_tf` builds them.
    /// Reference: Req: SRS-XFERFCN-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/xferfcn.py, TransferFunction.append
    pub fn append(&self, other: &TransferFunction) -> Result<TransferFunction> {
        let dt = common_timebase(self.io.dt, other.io.dt)?;
        let (p1, m1, p2, m2) = (
            self.noutputs(),
            self.ninputs(),
            other.noutputs(),
            other.ninputs(),
        );
        let mut num = vec![vec![vec![0.0]; m1 + m2]; p1 + p2];
        let mut den = vec![vec![vec![1.0]; m1 + m2]; p1 + p2];
        for i in 0..p1 {
            for j in 0..m1 {
                num[i][j] = self.num[i][j].clone();
                den[i][j] = self.den[i][j].clone();
            }
        }
        for i in 0..p2 {
            for j in 0..m2 {
                num[p1 + i][m1 + j] = other.num[i][j].clone();
                den[p1 + i][m1 + j] = other.den[i][j].clone();
            }
        }
        tf(num, den, dt)
    }

    /// Purpose: Cancel coincident poles and zeros (`TransferFunction.minreal`).
    /// Rationale: Same root matching rule and default tolerance `1000 max(eps, |z| sqrt(eps))` as python.
    /// Reference: Req: SRS-XFERFCN-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/xferfcn.py, TransferFunction.minreal
    pub fn minreal(&self, tol: Option<f64>) -> Result<TransferFunction> {
        let eps = f64::EPSILON;
        let sqrt_eps = eps.sqrt();
        let mut num = Vec::new();
        let mut den = Vec::new();
        for i in 0..self.noutputs() {
            let (mut nr, mut dr) = (Vec::new(), Vec::new());
            for j in 0..self.ninputs() {
                let zeros = roots(&self.num[i][j])?;
                let mut poles = roots(&self.den[i][j])?;
                let gain = self.num[i][j][0] / self.den[i][j][0];
                let mut newzeros = Vec::new();
                for z in zeros {
                    let t = match tol {
                        Some(t) if t != 0.0 => t,
                        _ => 1000.0 * eps.max(z.norm() * sqrt_eps),
                    };
                    if let Some(idx) = poles.iter().position(|p| (z - p).norm() < t) {
                        poles.remove(idx);
                    } else {
                        newzeros.push(z);
                    }
                }
                nr.push(poly(&newzeros).into_iter().map(|c| c * gain).collect());
                dr.push(poly(&poles));
            }
            num.push(nr);
            den.push(dr);
        }
        tf(num, den, self.io.dt)
    }

    /// Purpose: Subsystem by output/input indices (`sys[outputs, inputs]`).
    /// Rationale: Python `__getitem__`; names are kept and the system name gets the `indexed` prefix/suffix.
    /// Reference: Req: SRS-XFERFCN-001, plans/20261219_124159_port-python-control-to-rust.md
    /// Reference: python-control/control/xferfcn.py, TransferFunction.__getitem__
    pub fn subsystem(&self, outputs: &[usize], inputs: &[usize]) -> Result<TransferFunction> {
        if outputs.iter().any(|&i| i >= self.noutputs())
            || inputs.iter().any(|&j| j >= self.ninputs())
        {
            return Err(Error::Index("index out of range".into()));
        }
        let num = outputs
            .iter()
            .map(|&i| inputs.iter().map(|&j| self.num[i][j].clone()).collect())
            .collect();
        let den = outputs
            .iter()
            .map(|&i| inputs.iter().map(|&j| self.den[i][j].clone()).collect())
            .collect();
        let mut t = tf(num, den, self.io.dt)?;
        t.io.name = extended_system_name(&self.io.name, "", "", Some("indexed"));
        t.io.inputs = inputs.iter().map(|&j| self.io.inputs[j].clone()).collect();
        t.io.outputs = outputs
            .iter()
            .map(|&i| self.io.outputs[i].clone())
            .collect();
        Ok(t)
    }

    /// Subsystem by signal names / patterns.
    pub fn subsystem_by_name(&self, outputs: &[&str], inputs: &[&str]) -> Result<TransferFunction> {
        let o = self
            .find_outputs(outputs)
            .ok_or_else(|| Error::Index(format!("unknown outputs {outputs:?}")))?;
        let i = self
            .find_inputs(inputs)
            .ok_or_else(|| Error::Index(format!("unknown inputs {inputs:?}")))?;
        self.subsystem(&o, &i)
    }
}

/// `bdalg.append(*[sys] * n)` for transfer functions.
pub(crate) fn append_n(sys: &TransferFunction, n: usize) -> Result<TransferFunction> {
    let mut out = sys.clone();
    for _ in 1..n {
        out = out.append(sys)?;
    }
    Ok(out)
}

macro_rules! tf_binop {
    ($tr:ident, $f:ident, $m:ident, $ms:expr) => {
        impl $tr<&TransferFunction> for &TransferFunction {
            type Output = Result<TransferFunction>;
            fn $f(self, rhs: &TransferFunction) -> Result<TransferFunction> {
                TransferFunction::$m(self, rhs)
            }
        }
        impl $tr<TransferFunction> for TransferFunction {
            type Output = Result<TransferFunction>;
            fn $f(self, rhs: TransferFunction) -> Result<TransferFunction> {
                TransferFunction::$m(&self, &rhs)
            }
        }
        impl $tr<f64> for &TransferFunction {
            type Output = Result<TransferFunction>;
            fn $f(self, rhs: f64) -> Result<TransferFunction> {
                let f: fn(&TransferFunction, f64) -> Result<TransferFunction> = $ms;
                f(self, rhs)
            }
        }
        impl $tr<&StateSpace> for &TransferFunction {
            type Output = Result<TransferFunction>;
            fn $f(self, rhs: &StateSpace) -> Result<TransferFunction> {
                TransferFunction::$m(self, &TransferFunction::from_ss(rhs)?)
            }
        }
    };
}

tf_binop!(Add, add, add, |s, k| s.add_scalar(k));
tf_binop!(Sub, sub, sub, |s, k| s.add_scalar(-k));
tf_binop!(Mul, mul, mul, |s, k| s.mul_scalar(k));
tf_binop!(Div, div, div, |s, k| s.div_scalar(k));

impl Neg for &TransferFunction {
    type Output = Result<TransferFunction>;
    fn neg(self) -> Result<TransferFunction> {
        TransferFunction::neg(self)
    }
}

impl Add<&TransferFunction> for f64 {
    type Output = Result<TransferFunction>;
    fn add(self, rhs: &TransferFunction) -> Result<TransferFunction> {
        rhs.add_scalar(self)
    }
}
impl Sub<&TransferFunction> for f64 {
    type Output = Result<TransferFunction>;
    fn sub(self, rhs: &TransferFunction) -> Result<TransferFunction> {
        rhs.neg()?.add_scalar(self)
    }
}
impl Mul<&TransferFunction> for f64 {
    type Output = Result<TransferFunction>;
    fn mul(self, rhs: &TransferFunction) -> Result<TransferFunction> {
        TransferFunction::mul(&TransferFunction::scalar_eye(self, rhs.noutputs())?, rhs)
    }
}
impl Div<&TransferFunction> for f64 {
    type Output = Result<TransferFunction>;
    fn div(self, rhs: &TransferFunction) -> Result<TransferFunction> {
        TransferFunction::div(&TransferFunction::scalar_eye(self, rhs.ninputs())?, rhs)
    }
}
