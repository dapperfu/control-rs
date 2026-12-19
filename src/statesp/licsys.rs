//! `LinearICSystem`: an interconnection of linear systems that is itself a
//! state-space system.

use super::StateSpace;
use crate::error::{Error, Result};
use crate::iosys::{InputOutputSystem, IoSignals};
use crate::linalg::{CMat, Mat, block_diag, c64, eye, solve};
use crate::lti::Lti;

/// Purpose: Interconnection of linear I/O systems with an equivalent state-space form (`LinearICSystem`).
/// Rationale: The subsystem list and connection matrices are kept (as in python's InterconnectedSystem) and the closed-loop `(A, B, C, D)` is computed algebraically, which equals python's linearization of a linear interconnection.
/// Assumptions: Subsystem inputs are `u_sys = connect_map * y_sys + input_map * u`; outputs are `y = output_map * [y_sys; u_sys]` when `output_map` has `p_sys + m_sys` columns, else `output_map * y_sys`.
/// Reference: Req: SRS-STATESP-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/statesp.py, LinearICSystem
#[derive(Debug, Clone, PartialEq)]
pub struct LinearICSystem {
    /// Equivalent state-space system (names and timebase of the interconnection).
    pub ss: StateSpace,
    /// Subsystems.
    pub syslist: Vec<StateSpace>,
    /// `connect_map` (total subsystem inputs x total subsystem outputs).
    pub connect_map: Mat<f64>,
    /// `input_map` (total subsystem inputs x external inputs).
    pub input_map: Mat<f64>,
    /// `output_map` (external outputs x total subsystem outputs [+ inputs]).
    pub output_map: Mat<f64>,
    /// Optional connection type tag (python `connection_type`).
    pub connection_type: Option<String>,
}

impl LinearICSystem {
    /// Build from subsystems and connection matrices, computing the
    /// equivalent state-space realization. `io` supplies the names and
    /// timebase of the result (its state labels are replaced by
    /// `sysname_statename` when their count does not match).
    pub fn new(
        syslist: Vec<StateSpace>,
        connect_map: Mat<f64>,
        input_map: Mat<f64>,
        output_map: Mat<f64>,
        io: IoSignals,
        connection_type: Option<String>,
    ) -> Result<Self> {
        let a = block_diag(&syslist.iter().map(|s| s.a.as_ref()).collect::<Vec<_>>());
        let b = block_diag(&syslist.iter().map(|s| s.b.as_ref()).collect::<Vec<_>>());
        let c = block_diag(&syslist.iter().map(|s| s.c.as_ref()).collect::<Vec<_>>());
        let d = block_diag(&syslist.iter().map(|s| s.d.as_ref()).collect::<Vec<_>>());
        let (ms, ps) = (b.ncols(), c.nrows());
        let (m, p) = (input_map.ncols(), output_map.nrows());
        if connect_map.nrows() != ms || connect_map.ncols() != ps || input_map.nrows() != ms {
            return Err(Error::Dimension(
                "connection matrices do not match subsystem sizes".into(),
            ));
        }
        // y_sys = C x + D (K y_sys + N u)  =>  (I - D K) y_sys = C x + D N u
        let f = eye(ps) - &d * &connect_map;
        let rhs = crate::linalg::hstack(&[c.as_ref(), (&d * &input_map).as_ref()])?;
        let sol = solve(f.as_ref(), rhs.as_ref())
            .map_err(|_| Error::Value("algebraic loop is singular".into()))?;
        let n = a.nrows();
        let yx = Mat::from_fn(ps, n, |i, j| sol[(i, j)]);
        let yu = Mat::from_fn(ps, m, |i, j| sol[(i, n + j)]);
        // u_sys = K y_sys + N u
        let ux = &connect_map * &yx;
        let uu = &connect_map * &yu + &input_map;
        let a_cl = &a + &b * &ux;
        let b_cl = &b * &uu;
        let (c_cl, d_cl) = if output_map.ncols() == ps + ms {
            let oy = Mat::from_fn(p, ps, |i, j| output_map[(i, j)]);
            let ou = Mat::from_fn(p, ms, |i, j| output_map[(i, ps + j)]);
            (&oy * &yx + &ou * &ux, &oy * &yu + &ou * &uu)
        } else if output_map.ncols() == ps {
            (&output_map * &yx, &output_map * &yu)
        } else {
            return Err(Error::Dimension(
                "output_map has wrong number of columns".into(),
            ));
        };
        let mut ss = StateSpace::raw(a_cl, b_cl, c_cl, d_cl, io.dt)?;
        let delim = crate::config::get_str("iosys.state_name_delim").unwrap_or_else(|| "_".into());
        let states = if io.states.len() == n {
            io.states.clone()
        } else {
            syslist
                .iter()
                .flat_map(|s| {
                    s.io.states
                        .iter()
                        .map(|x| format!("{}{delim}{x}", s.io.name))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        ss.io = IoSignals { states, ..io };
        Ok(LinearICSystem {
            ss,
            syslist,
            connect_map,
            input_map,
            output_map,
            connection_type,
        })
    }

    /// The equivalent state-space system.
    pub fn to_ss(&self) -> &StateSpace {
        &self.ss
    }
}

impl InputOutputSystem for LinearICSystem {
    fn io(&self) -> &IoSignals {
        &self.ss.io
    }
    fn io_mut(&mut self) -> &mut IoSignals {
        &mut self.ss.io
    }
    fn class_name(&self) -> &'static str {
        "LinearICSystem"
    }
    fn repr_eval(&self) -> String {
        self.repr_info(false)
    }
    fn repr_html(&self) -> Option<String> {
        self.ss.repr_html()
    }
}

impl Lti for LinearICSystem {
    fn poles(&self) -> Result<Vec<c64>> {
        self.ss.poles()
    }
    fn zeros(&self) -> Result<Vec<c64>> {
        self.ss.zeros()
    }
    fn eval_at(&self, x: c64) -> Result<CMat> {
        self.ss.eval_at(x)
    }
}
