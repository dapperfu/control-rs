//! Differentially flat systems (port of `control/flatsys`).

pub mod basis;
pub mod bezier;
pub mod bspline;
pub mod poly;

pub use basis::BasisFamily;
pub use bezier::BezierFamily;
pub use bspline::BSplineFamily;
pub use poly::PolyFamily;
