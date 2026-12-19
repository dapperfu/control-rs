//! Tests for `control_rs::ctrlplot` (port of control/tests/ctrlplot_test.py
//! items that do not depend on matplotlib internals).

use control_rs::Timebase;
use control_rs::ctrlplot::*;
use control_rs::{Error, config};

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

#[test]
#[allow(non_snake_case)]
fn test_rcParams() {
    config::reset_defaults();
    let rc = rcParams();
    assert_eq!(rc.get("axes.labelsize").map(String::as_str), Some("small"));
    assert_eq!(rc.len(), 6);
    set_rcParam("axes.labelsize", "large");
    assert_eq!(rcParams()["axes.labelsize"], "large");
    assert_eq!(config::get("ctrlplot.rcParams").unwrap()["axes.labelsize"], "large");
    reset_rcParams();
    assert_eq!(rcParams()["axes.labelsize"], "small");
}

#[test]
fn test_make_legend_labels() {
    assert_eq!(make_legend_labels(&s(&["From u[0], sys", "From u[1], sys"]), false), s(&["From u[0]", "From u[1]"]));
    assert_eq!(make_legend_labels(&s(&["a, x, sys", "a, y, sys"]), false), s(&["x", "y"]));
    assert_eq!(make_legend_labels(&s(&["y[0], sys", "u[0], sys"]), true), s(&["y[0], sys", "u[0], sys"]));
    assert_eq!(make_legend_labels(&s(&["abc"]), false), s(&["abc"]));
}

#[test]
fn test_ControlPlot_init_and_title() {
    let mut fig = Figure::new(2, 1);
    let k = fig.ax_mut(0, 0).unwrap().plot(Line::new(vec![0.0, 1.0], vec![0.0, 1.0], "a", COLOR_CYCLE[0]));
    let mut c = ControlPlot::new(fig, vec![vec![vec![k]], vec![vec![]]]);
    assert_eq!(c.shape(), (2, 1));
    assert_eq!(c.len(), 2);
    assert_eq!(c.lines_at(0, 0).unwrap()[0].label, "a");
    c.set_plot_title("Hello", "axes").unwrap();
    assert_eq!(c.figure.suptitle.as_deref(), Some("Hello"));
    assert!(matches!(c.set_plot_title("x", "bogus"), Err(Error::Value(_))));
    #[allow(deprecated)]
    {
        suptitle("New", &mut c.figure, "figure").unwrap();
        assert_eq!(c.figure.suptitle.as_deref(), Some("New"));
        assert_eq!(get_plot_axes(&c).len(), 2);
    }
}

#[test]
fn test_update_plot_title_merge() {
    let mut fig = Figure::new(1, 1);
    update_plot_title(Some("Step response for g1"), &mut fig, "axes", true).unwrap();
    update_plot_title(Some("Step response for g2"), &mut fig, "axes", true).unwrap();
    assert_eq!(fig.suptitle.as_deref(), Some("Step response for g1, g2"));
    update_plot_title(Some("Other"), &mut fig, "axes", true).unwrap();
    assert_eq!(fig.suptitle.as_deref(), Some("Step response for g1, g2;Other"));
}

#[test]
fn test_pole_zero_subplots() {
    let f = pole_zero_subplots(2, 1, &[PzGrid::Grid, PzGrid::NoGrid], &[Some(Timebase::Continuous), Some(Timebase::Discrete(0.1))]).unwrap();
    assert_eq!(f.shape(), (2, 1));
    assert_eq!(f.axes[0][0].grid_type, Some(GridType::SGrid));
    assert_eq!(f.axes[1][0].grid_type, Some(GridType::NoGrid));
    // discrete no-grid axes show the unit circle
    assert_eq!(f.axes[1][0].lines.len(), 1);
    let f = pole_zero_subplots(1, 2, &[PzGrid::Grid], &[Some(Timebase::Discrete(1.0))]).unwrap();
    assert!(f.axes[0].iter().all(|a| a.grid_type == Some(GridType::ZGrid)));
    assert!(pole_zero_subplots(1, 3, &[PzGrid::Grid, PzGrid::Empty], &[]).is_err());
}

#[test]
fn test_process_legend_keywords_and_labels() {
    let k = process_legend_keywords(None, None, None, Some((1, 1)), "center right").unwrap();
    assert_eq!((k.legend_loc.as_str(), k.show_legend), ("center right", None));
    let k = process_legend_keywords(Some(None), None, Some(true), Some((1, 1)), "center right").unwrap();
    assert_eq!(k.show_legend, Some(false));
    let k = process_legend_keywords(Some(Some("upper left".into())), None, None, Some((1, 1)), "x").unwrap();
    assert_eq!((k.legend_loc.as_str(), k.show_legend), ("upper left", Some(true)));
    assert!(matches!(process_legend_keywords(None, Some(Some(vec![])), None, None, "x"), Err(Error::Type(_))));
    assert!(process_legend_keywords(None, Some(Some(vec![vec![None]])), None, Some((2, 1)), "x").is_err());
    let l = process_line_labels(Some(&s(&["a"])), 2, 1, 1).unwrap().unwrap();
    assert_eq!(l[1][0][0], "a");
    assert!(process_line_labels(Some(&s(&["a", "b", "c"])), 2, 1, 1).is_err());
}

#[test]
fn test_line_labels_colors_arrows() {
    let mut ax = Axes::default();
    ax.plot(Line::new(vec![0.0, 1.0], vec![0.0, 0.0], "sys", COLOR_CYCLE[0]));
    ax.plot(Line::new(vec![0.0, 1.0], vec![1.0, 1.0], "_hidden", COLOR_CYCLE[1]));
    ax.plot(Line::new(vec![0.0, 1.0], vec![0.0, 0.0], "sys", COLOR_CYCLE[0]));
    let (idx, labels) = get_line_labels(&ax, true);
    assert_eq!((idx, labels), (vec![0], s(&["sys"])));
    assert_eq!(get_color_offset(&ax), 1);
    assert_eq!(get_color(None, None, Some(&ax)), COLOR_CYCLE[1]);
    assert_eq!(get_color(Some("k"), None, None), "k");
    assert_eq!(color_to_hex("tab:red"), COLOR_CYCLE[3]);
    let k = ax.plot(Line::new(vec![0.0, 0.5, 1.0], vec![0.0, 0.5, 1.0], "diag", "black"));
    let arrows = add_arrows_to_line2d(&mut ax, k, &[0.2, 0.8], 1).unwrap();
    assert_eq!(arrows.len(), 2);
    assert_eq!(arrows[0].head, (0.5, 0.5));
}

#[cfg(feature = "plot")]
#[test]
fn test_render_svg() {
    let mut fig = Figure::new(1, 2);
    fig.ax_mut(0, 0).unwrap().plot(Line::new(vec![0.0, 1.0], vec![0.0, 1.0], "a", COLOR_CYCLE[0]));
    fig.suptitle = Some("t".into());
    let dir = std::env::temp_dir().join("control_rs_ctrlplot_test.svg");
    fig.save_svg(dir.to_str().unwrap(), (400, 300)).unwrap();
    assert!(std::fs::metadata(&dir).unwrap().len() > 0);
}
