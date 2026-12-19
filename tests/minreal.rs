//! Port of python-control/control/tests/minreal_test.py.
//! Requirements: SRS-STATESP-001, SRS-XFERFCN-001, SRS-MODELSIMP-010.

mod common;

use common::*;
use control_rs::linalg::{c64, eigvals, mat as m};
use control_rs::*;

/// Every element of `a` has a partner in `b` within `tol`.
fn contained(a: &[c64], b: &[c64], tol: f64) -> bool {
    a.iter()
        .all(|z| b.iter().map(|w| (z - w).norm()).fold(f64::INFINITY, f64::min) <= tol)
}

#[test]
fn test_minreal_brute() {
    // python counts the reductions produced by its fixed numpy seed; the Rust
    // random generator differs, so only the invariants are checked: a system
    // that is not reduced keeps its poles and the zeros of every SISO channel.
    let mut seed = 0;
    for n in 1..6usize {
        for mm in 1..6usize {
            for p in 1..6usize {
                if n == mm || n == p || mm == p {
                    continue;
                }
                seed += 1;
                let s = rss(n, p, mm, &RssOptions { seed: Some(seed), ..Default::default() }).unwrap();
                let sr = s.minreal(0.0).unwrap();
                assert_eq!((sr.ninputs(), sr.noutputs()), (mm, p));
                if sr.nstates() < s.nstates() {
                    continue;
                }
                let (pa, pb) = (sorted(eigvals(s.a.as_ref()).unwrap()), sorted(eigvals(sr.a.as_ref()).unwrap()));
                assert_cvec_close(&pa, &pb, 0.0, 1e-6, "poles");
                for i in 0..mm {
                    for j in 0..p {
                        let z1 = s.subsystem(&[j], &[i]).unwrap().zeros().unwrap();
                        let z2 = sr.subsystem(&[j], &[i]).unwrap().zeros().unwrap();
                        assert_eq!(z1.len(), z2.len());
                        assert!(contained(&z1, &z2, 1e-7) && contained(&z2, &z1, 1e-7), "{z1:?} {z2:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn test_minreal_ss() {
    let s = StateSpace::new(
        m(&[&[-2., 0.5, 0.], &[0.5, -0.3, 0.], &[0., 0., -0.1]]).unwrap(),
        m(&[&[0.3, -1.3], &[0.1, 0.], &[1.0, 0.0]]).unwrap(),
        m(&[&[0., 0.1, 0.0], &[-0.3, -0.2, 0.0]]).unwrap(),
        m(&[&[0., -0.8], &[-0.3, 0.]]).unwrap(),
    )
    .unwrap();
    let r = s.minreal(0.0).unwrap();
    assert_eq!(r.nstates(), 2);
    assert_eq!((r.ninputs(), r.noutputs()), (s.ninputs(), s.noutputs()));
    // python reference given to 6 decimals
    let e = sorted(eigvals(r.a.as_ref()).unwrap());
    assert_cvec_close(&e, &sorted(vec![c64::new(-2.136154, 0.), c64::new(-0.1638459, 0.)]), 0.0, 1e-6, "eig");
}

#[test]
fn test_minreal_tf() {
    let s = TransferFunction::siso(vec![1., 0.], vec![1.], Timebase::Continuous).unwrap();
    let one = |k: f64| s.add_scalar(k).unwrap();
    let s2 = s.mul(&s).unwrap().add(&s).unwrap().add_scalar(1.0).unwrap();
    let h = TransferFunction::div(&TransferFunction::div(&one(1.).mul(&one(2.00000000001)).unwrap(), &one(2.)).unwrap(), &s2)
        .unwrap();
    let hm = h.minreal(None).unwrap();
    let hr = TransferFunction::div(&one(1.), &s2).unwrap();
    // python: assert_array_almost_equal (decimal 6)
    assert_vec_close(&hm.num[0][0], &hr.num[0][0], 0.0, 1e-6, "num");
    assert_vec_close(&hm.den[0][0], &hr.den[0][0], 0.0, 1e-6, "den");
}
