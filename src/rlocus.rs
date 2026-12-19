//! Root locus (`control/rlocus.py`).

use crate::ctrlplot::ControlPlot;
use crate::error::{Error, Result};
use crate::iosys::InputOutputSystem;
use crate::linalg::{c64, linspace, polyadd, polyder, polymul, polysub, polyval, roots, sort_complex};
use crate::lti::{Lti, System};
use crate::pzmap::{PoleZeroData, PoleZeroList, PoleZeroPlotOptions, pole_zero_plot_data};

/// Numerator and denominator of a SISO system (`_systopoly1d`), leading
/// zeros stripped as `numpy.poly1d` does.
pub(crate) fn systopoly1d(sys: &System) -> Result<(Vec<f64>, Vec<f64>)> {
    let tf = sys.to_tf()?;
    if !tf.issiso() {
        return Err(Error::MimoNotImplemented("sys must be single-input single-output (SISO)".into()));
    }
    Ok((crate::linalg::poly_trim(&tf.num[0][0]), crate::linalg::poly_trim(&tf.den[0][0])))
}

fn order(p: &[f64]) -> usize {
    p.len().saturating_sub(1)
}

/// Closed-loop roots of `den + k num` for each gain (`_RLFindRoots`),
/// sorted like `numpy.sort`, padded with `inf` when the order drops.
pub(crate) fn rl_find_roots(nump: &[f64], denp: &[f64], kvect: &[f64]) -> Result<Vec<Vec<c64>>> {
    kvect
        .iter()
        .map(|&k| {
            let kn: Vec<f64> = nump.iter().map(|x| x * k).collect();
            let p = crate::linalg::poly_trim(&polyadd(denp, &kn));
            let mut r = roots(&p)?;
            if r.len() < order(denp) {
                r.push(c64::new(f64::INFINITY, 0.0));
            }
            sort_complex(&mut r);
            Ok(r)
        })
        .collect()
}

/// numpy `argmin` (first NaN wins, as numpy).
fn argmin(v: &[f64]) -> usize {
    let mut k = 0;
    for (i, x) in v.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if *x < v[k] {
            k = i;
        }
    }
    k
}

/// Reorder roots so each locus is continuous (`_RLSortRoots`).
pub(crate) fn rl_sort_roots(roots: &[Vec<c64>]) -> Vec<Vec<c64>> {
    if roots.is_empty() {
        return vec![];
    }
    let mut sorted = vec![roots[0].clone()];
    for row in &roots[1..] {
        let prev = sorted.last().unwrap().clone();
        let mut new = vec![c64::new(0.0, 0.0); prev.len()];
        let mut avail: Vec<usize> = (0..prev.len()).collect();
        for &e in row {
            let d: Vec<f64> = avail.iter().map(|&i| (e - prev[i]).norm()).collect();
            let i1 = argmin(&d);
            let ind = avail.remove(i1);
            new[ind] = e;
        }
        sorted.push(new);
    }
    sorted
}

fn break_points(num: &[f64], den: &[f64]) -> Result<(Vec<f64>, Vec<c64>)> {
    let poly = polysub(&polymul(den, &polyder(num)), &polymul(num, &polyder(den)));
    let r = roots(&crate::linalg::poly_trim(&poly))?;
    let mut kb = Vec::new();
    let mut rb = Vec::new();
    for x in r {
        let nv = polyval(num, x);
        if nv == c64::new(0.0, 0.0) {
            continue;
        }
        let k = -polyval(den, x) / nv;
        // numpy complex >= 0 compares the real part, then the imaginary part
        if k.re > 0.0 || (k.re == 0.0 && k.im >= 0.0) {
            kb.push(k.re);
            rb.push(x);
        }
    }
    if kb.is_empty() {
        return Ok((vec![0.0], roots(den)?));
    }
    Ok((kb, rb))
}

fn k_max(num: &[f64], den: &[f64], real_break: &[c64], k_break: &[f64]) -> Result<f64> {
    let asymp = order(den) as i64 - order(num) as i64;
    let (nr, dr) = (roots(num)?, roots(den)?);
    let mut important: Vec<c64> = nr.iter().chain(&dr).copied().collect();
    important.extend_from_slice(real_break);
    let false_gain = den[0] / num[0];
    let kmax_asymp: Vec<f64> = if asymp > 0 {
        let center = (dr.iter().sum::<c64>() - nr.iter().sum::<c64>()) / asymp as f64;
        let dmax = 4.0 * important.iter().map(|p| (p - center).norm()).fold(f64::NEG_INFINITY, f64::max);
        (0..asymp)
            .map(|k| {
                let mut ang = (2.0 * k as f64 - 1.0) * std::f64::consts::PI / asymp as f64;
                if false_gain <= 0.0 {
                    ang += std::f64::consts::PI;
                }
                let fp = center + c64::from_polar(dmax, ang);
                (polyval(den, fp) / polyval(num, fp)).norm()
            })
            .collect()
    } else {
        vec![(den[0].abs() / num[0].abs() * 3.0).abs()]
    };
    let mut kmax = kmax_asymp.iter().chain(k_break).copied().fold(f64::NEG_INFINITY, f64::max);
    if false_gain.abs() > kmax {
        kmax = false_gain.abs();
    }
    Ok(kmax)
}

fn ax_lim(v: &[f64]) -> (f64, f64) {
    let mn = v.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let d = if mx != mn { (mx - mn) * 0.02 } else { 1f64.max(mx / 2.0) };
    (mn - d, mx + d)
}

fn indexes_filt(roots: &[Vec<c64>], tol: f64) -> Vec<usize> {
    let mut idx = Vec::new();
    for i in 0..roots.len().saturating_sub(1) {
        if roots[i].iter().zip(&roots[i + 1]).any(|(a, b)| (b - a).norm() > tol) {
            idx.push(i);
        }
    }
    idx
}

/// Default gains and loci (`_default_gains`): returns `(kvect, roots, xlim, ylim)`.
pub(crate) fn default_gains(
    num: &[f64],
    den: &[f64],
    xlim: Option<(f64, f64)>,
    ylim: Option<(f64, f64)>,
) -> Result<(Vec<f64>, Vec<Vec<c64>>, (f64, f64), (f64, f64))> {
    let (k_break, real_break) = break_points(num, den)?;
    let kmax = k_max(num, den, &real_break, &k_break)?;
    let mut kvect = linspace(0.0, kmax, 50);
    kvect.extend_from_slice(&k_break);
    kvect.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut root_array = rl_sort_roots(&rl_find_roots(num, den, &kvect)?);
    let (olp, olz) = (roots(den)?, roots(num)?);
    let mut xl: Vec<c64> = root_array.iter().flatten().copied().collect();
    if !olz.is_empty() && olz.len() < olp.len() {
        xl.extend_from_slice(&olz);
        xl.extend(std::iter::repeat_n(*olz.last().unwrap(), olp.len() - olz.len()));
    }
    let mut important: Vec<c64> = olz.iter().chain(&olp).copied().collect();
    important.extend_from_slice(&real_break);
    important.extend([c64::new(0.0, 0.0); 2]);
    xl.extend_from_slice(&important);
    let false_gain = den[0] / num[0];
    if false_gain < 0.0 && order(den) <= order(num) {
        return Err(Error::Value(
            "Not implemented support for 0 degrees root locus with equal order of numerator and denominator."
                .into(),
        ));
    }
    let xre: Vec<f64> = xl.iter().map(|c| c.re).collect();
    let xim: Vec<f64> = xl.iter().map(|c| c.im).collect();
    let rng = |v: &[f64]| {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max) - v.iter().copied().fold(f64::INFINITY, f64::min)
    };
    let (xlim, x_tol) = match xlim {
        Some(l) => (l, 0.05 * (l.1 - l.0)),
        None if false_gain > 0.0 => (ax_lim(&xre), 0.05 * rng(&xre)),
        None => {
            let ire: Vec<f64> = important.iter().map(|c| c.re).collect();
            let imn = ire.iter().copied().fold(f64::INFINITY, f64::min);
            let imx = ire.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let axmin = (imn - (imx - imn)).min(xre.iter().copied().fold(f64::INFINITY, f64::min));
            let axmax = (imx + imx - imn).max(xre.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            ((axmin, axmax), 0.05 * (axmax - axmin))
        }
    };
    let (ylim, y_tol) = match ylim {
        Some(l) => (l, 0.05 * (l.1 - l.0)),
        // _ax_lim(root_array_xl * 1j) uses the real part of j*x = -imag(x)
        None => (ax_lim(&xim.iter().map(|x| -x).collect::<Vec<_>>()), 0.05 * rng(&xim)),
    };
    let tol = if x_tol == 0.0 {
        y_tol
    } else if y_tol == 0.0 {
        x_tol
    } else {
        x_tol.min(y_tol)
    };
    let mut too_far = indexes_filt(&root_array, tol);
    while !too_far.is_empty() && kvect.len() < 5000 {
        for (counter, &index) in too_far.iter().enumerate() {
            let index = index + counter * 3;
            let ng = linspace(kvect[index], kvect[index + 1], 5);
            let np = rl_find_roots(num, den, &ng[1..4])?;
            for (k, (g, p)) in ng[1..4].iter().zip(np).enumerate() {
                kvect.insert(index + 1 + k, *g);
                root_array.insert(index + 1 + k, p);
            }
        }
        root_array = rl_sort_roots(&root_array);
        too_far = indexes_filt(&root_array, tol);
    }
    let last = *kvect.last().unwrap();
    let ng: Vec<f64> = [10.0, 100.0, 1000.0].iter().map(|f| last * f).collect();
    root_array.extend(rl_find_roots(num, den, &ng)?);
    kvect.extend(ng);
    let root_array = rl_sort_roots(&root_array);
    Ok((kvect, root_array, xlim, ylim))
}

/// Purpose: Root locus data (`root_locus_map`).
/// Rationale: Closed-loop roots of `den + k num` for the given gains (sorted into continuous loci), or the adaptive default gain vector of python (break points, asymptote-based maximum gain, refinement until neighbouring roots are close).
/// Constraints: SISO systems only (`MimoNotImplemented`).
/// Reference: Req: SRS-RLOCUS-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/rlocus.py, root_locus_map
pub fn root_locus_map(
    syslist: &[System],
    gains: Option<&[f64]>,
    xlim: Option<(f64, f64)>,
    ylim: Option<(f64, f64)>,
) -> Result<PoleZeroList> {
    let mut out = Vec::new();
    for sys in syslist {
        if !sys.issiso() {
            return Err(Error::MimoNotImplemented("sys must be single-input single-output (SISO)".into()));
        }
        let (nump, denp) = systopoly1d(sys)?;
        let (kvect, loci) = match gains {
            None => {
                let (k, r, _, _) = default_gains(&nump, &denp, xlim, ylim)?;
                (k, r)
            }
            Some(g) => (g.to_vec(), rl_sort_roots(&rl_find_roots(&nump, &denp, g)?)),
        };
        out.push(PoleZeroData {
            poles: sys.poles()?,
            zeros: sys.zeros()?,
            gains: Some(kvect),
            loci: Some(loci),
            dt: sys.dt(),
            sysname: sys.name().to_string(),
            sys: Some(sys.clone()),
        });
    }
    Ok(PoleZeroList(out))
}

/// Purpose: Root locus plot (`root_locus_plot`).
/// Rationale: [`root_locus_map`] drawn by the pole/zero plot with loci, as python; interactive zoom recomputation is not available without a GUI.
/// Reference: Req: SRS-RLOCUS-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/rlocus.py, root_locus_plot
pub fn root_locus_plot(
    syslist: &[System],
    gains: Option<&[f64]>,
    opts: &PoleZeroPlotOptions,
) -> Result<ControlPlot> {
    let r = root_locus_map(syslist, gains, None, None)?;
    pole_zero_plot_data(&r, opts)
}

/// Purpose: Alias `root_locus` of [`root_locus_plot`].
/// Rationale: Python exports `root_locus = root_locus_plot`.
/// Reference: Req: SRS-RLOCUS-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/rlocus.py, root_locus
pub fn root_locus(syslist: &[System], gains: Option<&[f64]>, opts: &PoleZeroPlotOptions) -> Result<ControlPlot> {
    root_locus_plot(syslist, gains, opts)
}

/// Purpose: Alias `rlocus` of [`root_locus_plot`].
/// Rationale: Python exports `rlocus = root_locus_plot` (MATLAB name).
/// Reference: Req: SRS-RLOCUS-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/rlocus.py, rlocus
pub fn rlocus(syslist: &[System], gains: Option<&[f64]>, opts: &PoleZeroPlotOptions) -> Result<ControlPlot> {
    root_locus_plot(syslist, gains, opts)
}
