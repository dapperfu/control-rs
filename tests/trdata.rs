//! Tests for `control_rs::timeresp::TimeResponseData` (port of
//! control/tests/trdata_test.py).

mod common;

use control_rs::linalg::{linspace, mat};
use control_rs::statesp::StateSpace;
use control_rs::timeresp::*;
use control_rs::{Error, System};

/// Fixed stable system with `nout` outputs, `nin` inputs and 4 states
/// (python uses `rss`; only shapes matter).
fn sys(nout: usize, nin: usize) -> System {
    let a = mat(&[&[-1.0, 0.0, 0.0, 0.0], &[0.0, -2.0, 0.0, 0.0], &[0.0, 0.0, -3.0, 0.0], &[0.0, 0.0, 0.0, -4.0]]).unwrap();
    let b = control_rs::linalg::Mat::from_fn(4, nin, |i, j| (i + j + 1) as f64);
    let c = control_rs::linalg::Mat::from_fn(nout, 4, |i, j| (i * 4 + j + 1) as f64);
    let d = control_rs::linalg::Mat::zeros(nout, nin);
    System::Ss(StateSpace::new(a, b, c, d).unwrap())
}

#[test]
fn test_trdata_shapes() {
    let t = linspace(0.0, 1.0, 10);
    for (nin, nout) in [(1, 1), (1, 2), (2, 1), (2, 3)] {
        let s = sys(nout, nin);
        let siso = nin == 1 && nout == 1;
        for squeeze in [None, Some(true), Some(false)] {
            // initial response
            let r = initial_response(&s, Some(&t), &StepResponseOptions { initial_state: vec![1.0; 4].into(), squeeze, ..Default::default() }).unwrap();
            assert_eq!((r.ntraces, r.ninputs, r.noutputs, r.nstates), (0, 0, nout, 4));
            assert!(r.u.is_none() && r.inputs().unwrap().is_none());
            assert_eq!(r.y.shape, vec![nout, 10]);
            let exp = if squeeze == Some(false) { vec![nout, 10] } else if siso || squeeze == Some(true) && nout == 1 { vec![10] } else { vec![nout, 10] };
            assert_eq!(r.outputs().unwrap().shape, exp, "initial {nin}x{nout} {squeeze:?}");
            assert_eq!(r.states().unwrap().unwrap().shape, vec![4, 10]);

            // step response
            let r = step_response(&s, Some(&t), &StepResponseOptions { squeeze, ..Default::default() }).unwrap();
            assert_eq!((r.ntraces, r.ninputs, r.noutputs, r.nstates), (nin, nin, nout, 4));
            assert_eq!(r.y.shape, vec![nout, nin, 10]);
            let full = vec![nout, nin, 10];
            let exp = match squeeze {
                Some(false) => full,
                Some(true) => full.into_iter().filter(|&d| d != 1).collect(),
                None if siso => vec![10],
                None => full,
            };
            assert_eq!(r.outputs().unwrap().shape, exp, "step {nin}x{nout} {squeeze:?}");

            // forced response
            let u: Vec<Vec<f64>> = (0..nin).map(|_| t.iter().map(|v| v.sin()).collect()).collect();
            let o = ForcedResponseOptions { inputs: u.into(), initial_state: vec![1.0; 4].into(), squeeze, ..Default::default() };
            let r = forced_response(&s, Some(&t), &o).unwrap();
            assert_eq!((r.ntraces, r.ninputs, r.noutputs), (0, nin, nout));
            assert_eq!(r.y.shape, vec![nout, 10]);
            assert_eq!(r.u.as_ref().unwrap().shape, vec![nin, 10]);
        }
    }
}

#[test]
fn test_response_copy() {
    let mimo = step_response(&sys(2, 1), None, &Default::default()).unwrap();
    let n = mimo.t.len();
    let tr = mimo.with_options(Some(true), None, None, None, None, None).unwrap();
    assert_eq!(mimo.outputs().unwrap().shape, vec![2, 1, n]);
    assert_eq!(tr.outputs().unwrap().shape, vec![n, 2, 1]);
    assert_eq!(tr.states().unwrap().unwrap().shape, vec![n, 4, 1]);
    let sq = mimo.with_options(None, Some(Some(true)), None, None, None, None).unwrap();
    assert_eq!(sq.outputs().unwrap().shape, vec![2, n]);
    assert_eq!(sq.states().unwrap().unwrap().shape, vec![4, n]);
    assert_eq!(sq.legacy_states().unwrap().unwrap().shape, vec![4, 1, n]);
    let sqtr = mimo.with_options(Some(true), Some(Some(true)), None, None, None, None).unwrap();
    assert_eq!(sqtr.outputs().unwrap().shape, vec![n, 2]);
    assert_eq!(sqtr.legacy_states().unwrap().unwrap().shape, vec![n, 4, 1]);
    // return_x controls tuple length
    assert_eq!(mimo.len(), 2);
    assert_eq!(mimo.with_options(None, None, Some(true), None, None, None).unwrap().len(), 3);
    // relabelling
    let r = mimo
        .with_options(None, None, None, Some(vec!["u".into()]), Some(vec!["y1".into(), "y2".into()]), Some((0..4).map(|i| format!("x{i}")).collect()))
        .unwrap();
    assert_eq!(r.output_labels, Some(vec!["y1".to_string(), "y2".to_string()]));
    assert_eq!(r.input_labels, Some(vec!["u".to_string()]));
    assert_eq!(r.state_labels.unwrap()[3], "x3");
}

#[test]
fn test_trdata_labels() {
    let s = sys(3, 2);
    let t = linspace(1.0, 10.0, 10);
    for nu in 0..2 {
        for ny in 0..3 {
            let r = step_response(&s, Some(&t), &StepResponseOptions { input_indices: Some(nu), output_indices: Some(ny), ..Default::default() }).unwrap();
            assert_eq!(r.input_labels, Some(vec![format!("u[{nu}]")]));
            assert_eq!(r.output_labels, Some(vec![format!("y[{ny}]")]));
            let r = initial_response(&s, Some(&t), &StepResponseOptions { output_indices: Some(ny), ..Default::default() }).unwrap();
            assert_eq!(r.input_labels, None);
            assert_eq!(r.output_labels, Some(vec![format!("y[{ny}]")]));
        }
    }
}

#[test]
fn test_trdata_params() {
    let lin = System::Ss(StateSpace::new(mat(&[&[-0.5]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[1.0]]).unwrap(), mat(&[&[0.0]]).unwrap()).unwrap());
    let r = step_response(&lin, Some(&linspace(0.0, 1.0, 50)), &Default::default()).unwrap();
    assert_eq!(r.params, None);
}

#[test]
fn test_trdata_exceptions() {
    let z = vec![0.0; 5];
    let one = NdArray::from_1d(vec![1.0; 5]);
    let opt = |u: NdArray| TimeResponseDataOptions { inputs: Some(u), ..Default::default() };
    assert!(TimeResponseData::new(z.clone(), one.clone(), opt(one.clone())).unwrap().issiso);
    let r = TimeResponseData::new(z.clone(), NdArray::from_2d(&[vec![1.0; 5]]).unwrap(), opt(NdArray::from_2d(&[vec![1.0; 5]]).unwrap())).unwrap();
    assert!(r.issiso);
    let y3 = NdArray::from_3d(&[vec![vec![1.0; 5]; 2]]).unwrap();
    assert!(TimeResponseData::new(z.clone(), y3.clone(), opt(y3.clone())).unwrap().issiso);
    let e = TimeResponseData::new(z.clone(), y3, TimeResponseDataOptions { states: Some(NdArray::from_3d(&vec![vec![vec![1.0; 5]; 2]; 4]).unwrap()), ..Default::default() });
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("Can't determine if system is SISO")));
    let e = TimeResponseData::new(
        z.clone(),
        NdArray::from_2d(&[vec![1.0; 5], vec![1.0; 5]]).unwrap(),
        TimeResponseDataOptions { inputs: Some(NdArray::from_2d(&[vec![1.0; 5]]).unwrap()), issiso: Some(true), ..Default::default() },
    );
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("Keyword `issiso` does not match")));
    // legacy tuple has at most 3 entries
    let r = TimeResponseData::new(z, one.clone(), opt(one)).unwrap();
    assert!(r.len() <= 3);
}
