//! Tests for the s- and z-plane grids (control/grid.py has no python unit
//! tests of its own; these check the computed grid data).

use control_rs::ctrlplot::Axes;
use control_rs::grid::*;

#[test]
fn test_formatter_dms() {
    assert_eq!(FormatterDMS.call("x", 1.0, &[180.0, 90.0, 120.0]), vec!["1.00", "0.00", "0.50"]);
}

#[test]
fn test_sgrid_zgrid_nogrid() {
    let mut ax = Axes::default();
    sgrid(&mut ax, (-5.0, 1.0), (-4.0, 4.0), None);
    assert!(!ax.lines.is_empty());
    let mut ax = Axes::default();
    zgrid(&mut ax, None, None, None);
    assert!(ax.lines.len() >= 20);
    // all grid lines stay inside the plotted axes box
    for l in ax.lines.iter().filter(|l| !l.label.starts_with("_ax")) {
        for (x, y) in l.xdata.iter().zip(&l.ydata) {
            assert!(x.hypot(*y) <= 1.1 * 2f64.sqrt() + 1e-9);
        }
    }
    let mut ax = Axes::default();
    nogrid(&mut ax, Some(control_rs::Timebase::from_f64(0.1).unwrap()), None);
    // unit circle plus the two axis lines
    assert_eq!(ax.lines.len(), 3);
}
