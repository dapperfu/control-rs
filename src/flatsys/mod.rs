//! Differentially flat systems (port of `control/flatsys`).

pub mod basis;
pub mod bezier;
pub mod bspline;
#[allow(clippy::module_inception)]
pub mod flatsys;
pub mod linflat;
pub mod poly;
pub mod systraj;

pub use basis::BasisFamily;
pub use bezier::BezierFamily;
pub use bspline::BSplineFamily;
pub use poly::PolyFamily;
pub use flatsys::{
    Flat, FlatSystem, FlatTrajectoryOptions, ForwardFn, ReverseFn, flatsys, flatsys_from_ss,
    point_to_point, solve_flat_ocp, solve_flat_optimal,
};
pub use linflat::LinearFlatSystem;
pub use systraj::SystemTrajectory;
