//! Tests for `control_rs::timeplot` (port of control/tests/timeplot_test.py;
//! expected layouts and labels taken from python-control with matplotlib Agg).

use control_rs::ctrlplot::ControlPlot;
use control_rs::linalg::{linspace, mat};
use control_rs::statesp::StateSpace;
use control_rs::timeplot::*;
use control_rs::timeresp::*;
use control_rs::{Error, IoOptions, System, tf_siso};

fn mimo() -> System {
    let mut s = StateSpace::new(
        mat(&[&[-1.0, 1.0], &[0.0, -2.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        mat(&[&[0.0, 0.0], &[0.0, 0.0]]).unwrap(),
    )
    .unwrap();
    s.io.name = "sys".into();
    System::Ss(s)
}

fn named_tf(name: &str, den: &[f64]) -> System {
    System::Tf(tf_siso(&[1.0], den, &IoOptions::named(name)).unwrap())
}

fn ylabels(c: &ControlPlot) -> Vec<Vec<String>> {
    c.figure.axes.iter().map(|r| r.iter().map(|a| a.ylabel.clone()).collect()).collect()
}

fn labels_at(c: &ControlPlot, r: usize, col: usize) -> Vec<String> {
    c.lines_at(r, col).unwrap().iter().map(|l| l.label.clone()).collect()
}

#[test]
fn test_response_plot_layouts() {
    let t = linspace(0.0, 1.0, 5);
    let r = step_response(&mimo(), Some(&t), &Default::default()).unwrap();
    let c = r.plot(&Default::default()).unwrap();
    assert_eq!(c.shape(), (2, 2));
    assert_eq!(ylabels(&c), vec![vec!["y[0]", ""], vec!["y[1]", ""]]);
    assert_eq!(c.figure.axes[0][0].title, "From u[0]");
    assert_eq!(c.figure.axes[0][1].title, "From u[1]");
    assert_eq!(c.figure.suptitle.as_deref(), Some("Step response for sys"));
    assert_eq!(c.figure.axes[1][0].xlabel, "Time [s]");

    let c = r.plot(&TimeResponsePlotOptions { plot_inputs: Some(PlotInputs::True), ..Default::default() }).unwrap();
    assert_eq!(c.shape(), (4, 2));
    assert!(c.lines.iter().flatten().all(|l| l.len() == 1));

    let c = r.plot(&TimeResponsePlotOptions { overlay_traces: true, ..Default::default() }).unwrap();
    assert_eq!(c.shape(), (2, 1));
    assert_eq!(labels_at(&c, 0, 0), vec!["From u[0], sys", "From u[1], sys"]);
    assert_eq!(c.figure.axes[0][0].legend.as_ref().unwrap().labels, vec!["From u[0]", "From u[1]"]);

    let c = r.plot(&TimeResponsePlotOptions { overlay_signals: true, transpose: true, ..Default::default() }).unwrap();
    assert_eq!(c.shape(), (2, 1));
    assert_eq!(ylabels(&c), vec![vec!["From u[0]\nOutputs"], vec!["From u[1]\nOutputs"]]);
}

#[test]
fn test_forced_response_plot_colors_and_overlay() {
    let t = linspace(0.0, 1.0, 5);
    let f = forced_response(&mimo(), Some(&t), &ForcedResponseOptions { inputs: vec![vec![1.0; 5]; 2].into(), ..Default::default() }).unwrap();
    let c = f.plot(&Default::default()).unwrap();
    assert_eq!(c.shape(), (4, 1));
    assert_eq!(ylabels(&c), vec![vec!["y[0]"], vec!["y[1]"], vec!["u[0]"], vec!["u[1]"]]);
    assert_eq!(c.lines_at(0, 0).unwrap()[0].color, "#1f77b4");
    assert_eq!(c.lines_at(2, 0).unwrap()[0].color, "#d62728");

    let c = f.plot(&TimeResponsePlotOptions { plot_inputs: Some(PlotInputs::Overlay), ..Default::default() }).unwrap();
    assert_eq!(c.shape(), (2, 1));
    assert_eq!(labels_at(&c, 0, 0), vec!["y[0], sys", "u[0], sys"]);
    assert_eq!(labels_at(&c, 1, 0), vec!["y[1], sys", "u[1], sys"]);
}

#[test]
fn test_list_responses_and_title_merge() {
    let t = linspace(0.0, 1.0, 5);
    let l = step_response_list(&[named_tf("g1", &[1.0, 1.0]), named_tf("g2", &[1.0, 2.0])], Some(&t), &Default::default()).unwrap();
    let c = l.plot(&Default::default()).unwrap();
    assert_eq!(c.shape(), (1, 1));
    assert_eq!(labels_at(&c, 0, 0), vec!["g1", "g2"]);
    assert_eq!(c.figure.suptitle.as_deref(), Some("Step response for g1, g2"));
    assert_eq!(c.figure.axes[0][0].legend.as_ref().unwrap().labels, vec!["g1", "g2"]);
    // second line uses the next output colour
    assert_eq!(c.lines_at(0, 0).unwrap()[1].color, "#ff7f0e");
}

#[test]
fn test_combine_time_responses() {
    let t = linspace(0.0, 1.0, 5);
    let a = step_response(&named_tf("g1", &[1.0, 1.0]), Some(&t), &Default::default()).unwrap();
    let b = step_response(&named_tf("g2", &[1.0, 2.0]), Some(&t), &Default::default()).unwrap();
    let c = combine_time_responses(&[a.clone(), b.clone()], None, None).unwrap();
    assert_eq!(c.ntraces, 2);
    assert_eq!(c.trace_labels, Some(vec!["From u[0]".to_string(), "From u[0]".to_string()]));
    assert_eq!(c.y.shape, vec![1, 2, 5]);
    assert_eq!(c.trace_types, Some(vec!["step".to_string(), "step".to_string()]));
    let c = combine_time_responses(&[a.clone(), b.clone()], Some(vec!["A".into(), "B".into()]), Some("T".into())).unwrap();
    assert_eq!(c.title.as_deref(), Some("T"));
    assert!(combine_time_responses(&[a.clone(), b], Some(vec!["A".into()]), None).is_err());
    let t2 = linspace(0.0, 2.0, 5);
    let d = step_response(&named_tf("g3", &[1.0, 3.0]), Some(&t2), &Default::default()).unwrap();
    assert!(matches!(combine_time_responses(&[a, d], None, None), Err(Error::Value(m)) if m.contains("same time vector")));
}

#[test]
fn test_errors() {
    let t = linspace(0.0, 1.0, 5);
    let r = step_response(&mimo(), Some(&t), &Default::default()).unwrap();
    let e = r.plot(&TimeResponsePlotOptions { plot_inputs: Some(PlotInputs::False), plot_outputs: false, ..Default::default() });
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("no data to plot")));
    let i = initial_response(&mimo(), Some(&t), &StepResponseOptions { initial_state: vec![1.0, 1.0].into(), ..Default::default() }).unwrap();
    let e = i.plot(&TimeResponsePlotOptions { plot_inputs: Some(PlotInputs::True), ..Default::default() });
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("no inputs")));
    let e = r.plot(&TimeResponsePlotOptions { label: Some(vec!["a".into(), "b".into(), "c".into()]), ..Default::default() });
    assert!(e.is_err());
}

#[test]
fn test_legend_suppression_and_custom_title() {
    let t = linspace(0.0, 1.0, 5);
    let r = step_response(&mimo(), Some(&t), &Default::default()).unwrap();
    let c = r.plot(&TimeResponsePlotOptions { overlay_traces: true, legend_loc: Some(None), title: Some("Custom".into()), ..Default::default() }).unwrap();
    assert!(c.figure.axes.iter().flatten().all(|a| a.legend.is_none()));
    assert_eq!(c.figure.suptitle.as_deref(), Some("Custom"));
    let c = r.plot(&TimeResponsePlotOptions { trace_labels: Some(vec!["A".into(), "B".into()]), ..Default::default() }).unwrap();
    assert_eq!(c.figure.axes[0][1].title, "B");
}
