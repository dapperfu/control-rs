//! Linear-algebra and polynomial helpers shared by all control_rs modules.
//!
//! Thin wrappers over `faer` with numpy/scipy semantics: polynomial
//! coefficient vectors are ordered highest power first (numpy `poly1d`
//! convention), `roots` follows `numpy.roots`, and `expm` follows
//! `scipy.linalg.expm` (Padé approximant with scaling and squaring).

pub use faer::{Mat, MatRef, c64};

use crate::error::{Error, Result};

/// Complex dense matrix.
pub type CMat = Mat<c64>;

// ---------------------------------------------------------------------------
// Construction and reshaping
// ---------------------------------------------------------------------------

/// Build a matrix from row slices (`np.array([[..], [..]])`).
///
/// All rows must have the same length; a ragged input is a `Dimension` error.
pub fn mat(rows: &[&[f64]]) -> Result<Mat<f64>> {
    let nr = rows.len();
    let nc = rows.first().map_or(0, |r| r.len());
    if rows.iter().any(|r| r.len() != nc) {
        return Err(Error::Dimension("rows of unequal length".into()));
    }
    Ok(Mat::from_fn(nr, nc, |i, j| rows[i][j]))
}

/// Build a matrix from owned rows.
pub fn from_rows(rows: &[Vec<f64>]) -> Result<Mat<f64>> {
    let v: Vec<&[f64]> = rows.iter().map(|r| r.as_slice()).collect();
    mat(&v)
}

/// Convert a matrix to nested row vectors.
pub fn to_rows(a: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)]).collect())
        .collect()
}

/// Column vector (`n x 1`) from a slice.
pub fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// Row vector (`1 x n`) from a slice.
pub fn row(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(1, v.len(), |_, j| v[j])
}

/// Zero matrix.
pub fn zeros(r: usize, c: usize) -> Mat<f64> {
    Mat::zeros(r, c)
}

/// Identity matrix.
pub fn eye(n: usize) -> Mat<f64> {
    Mat::identity(n, n)
}

/// Diagonal matrix from a slice.
pub fn diag(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), v.len(), |i, j| if i == j { v[i] } else { 0.0 })
}

/// Horizontal concatenation (`np.hstack`). Matrices with zero columns are
/// skipped when checking row counts, as numpy does for empty blocks.
pub fn hstack(blocks: &[MatRef<'_, f64>]) -> Result<Mat<f64>> {
    let nr = blocks.iter().map(|b| b.nrows()).max().unwrap_or(0);
    if blocks.iter().any(|b| b.nrows() != nr && b.ncols() != 0) {
        return Err(Error::Dimension("hstack: row counts differ".into()));
    }
    let nc: usize = blocks.iter().map(|b| b.ncols()).sum();
    let mut out = Mat::zeros(nr, nc);
    let mut off = 0;
    for b in blocks {
        for j in 0..b.ncols() {
            for i in 0..nr {
                out[(i, off + j)] = b[(i, j)];
            }
        }
        off += b.ncols();
    }
    Ok(out)
}

/// Vertical concatenation (`np.vstack`).
pub fn vstack(blocks: &[MatRef<'_, f64>]) -> Result<Mat<f64>> {
    let nc = blocks.iter().map(|b| b.ncols()).max().unwrap_or(0);
    if blocks.iter().any(|b| b.ncols() != nc && b.nrows() != 0) {
        return Err(Error::Dimension("vstack: column counts differ".into()));
    }
    let nr: usize = blocks.iter().map(|b| b.nrows()).sum();
    let mut out = Mat::zeros(nr, nc);
    let mut off = 0;
    for b in blocks {
        for i in 0..b.nrows() {
            for j in 0..nc {
                out[(off + i, j)] = b[(i, j)];
            }
        }
        off += b.nrows();
    }
    Ok(out)
}

/// Block-diagonal matrix (`scipy.linalg.block_diag`).
pub fn block_diag(blocks: &[MatRef<'_, f64>]) -> Mat<f64> {
    let nr: usize = blocks.iter().map(|b| b.nrows()).sum();
    let nc: usize = blocks.iter().map(|b| b.ncols()).sum();
    let mut out = Mat::zeros(nr, nc);
    let (mut r0, mut c0) = (0, 0);
    for b in blocks {
        for i in 0..b.nrows() {
            for j in 0..b.ncols() {
                out[(r0 + i, c0 + j)] = b[(i, j)];
            }
        }
        r0 += b.nrows();
        c0 += b.ncols();
    }
    out
}

/// Real matrix to complex.
pub fn to_complex(a: MatRef<'_, f64>) -> CMat {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| c64::new(a[(i, j)], 0.0))
}

/// Select rows and columns (`a[np.ix_(rows, cols)]`).
pub fn select(a: MatRef<'_, f64>, rows: &[usize], cols: &[usize]) -> Mat<f64> {
    Mat::from_fn(rows.len(), cols.len(), |i, j| a[(rows[i], cols[j])])
}

/// Largest absolute entry difference; `inf` if shapes differ.
pub fn max_abs_diff(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return f64::INFINITY;
    }
    let mut m: f64 = 0.0;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m = m.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    m
}

/// `np.allclose(a, b, rtol, atol)` for real matrices.
pub fn allclose(a: MatRef<'_, f64>, b: MatRef<'_, f64>, rtol: f64, atol: f64) -> bool {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return false;
    }
    (0..a.nrows()).all(|i| {
        (0..a.ncols()).all(|j| (a[(i, j)] - b[(i, j)]).abs() <= atol + rtol * b[(i, j)].abs())
    })
}

// ---------------------------------------------------------------------------
// Dense solvers
// ---------------------------------------------------------------------------

trait Field:
    Copy + std::ops::Sub<Output = Self> + std::ops::Mul<Output = Self> + std::ops::Div<Output = Self>
{
    fn abs(self) -> f64;
}
impl Field for f64 {
    fn abs(self) -> f64 {
        f64::abs(self)
    }
}
impl Field for c64 {
    fn abs(self) -> f64 {
        self.norm()
    }
}

/// Below this size `solve` and `csolve` use `lu_solve_small` (small-n check in the plan).
const LU_SMALL_SOLVE: usize = 8;
/// Below this size `inv` solves against the identity with `lu_solve_small`.
const LU_SMALL_INV: usize = 16;

/// Purpose: The original unblocked partial-pivot LU solve, kept for small matrices and as the test oracle.
/// Rationale: faer's LU has more fixed overhead; the small-n check in plans/20261220_193608_faer-lu-for-solve-inv.md found it up to 1.5x slower for `solve` below n = 8 and up to 2x slower for `inv` below n = 16.
/// Reference: Req: SRS-STATESP-013, plans/20261220_193608_faer-lu-for-solve-inv.md
#[allow(clippy::needless_range_loop)]
fn lu_solve_small<T: Field>(mut a: Vec<Vec<T>>, mut b: Vec<Vec<T>>) -> Result<Vec<Vec<T>>> {
    let n = a.len();
    let m = b.first().map_or(0, |r| r.len());
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| {
                a[i][k]
                    .abs()
                    .partial_cmp(&a[j][k].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(k);
        if a[p][k].abs() == 0.0 || a[p][k].abs().is_nan() {
            return Err(Error::LinAlg("Singular matrix".into()));
        }
        a.swap(k, p);
        b.swap(k, p);
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            if f.abs() == 0.0 {
                continue;
            }
            for j in k..n {
                let t = a[k][j];
                a[i][j] = a[i][j] - f * t;
            }
            for j in 0..m {
                let t = b[k][j];
                b[i][j] = b[i][j] - f * t;
            }
        }
    }
    for k in (0..n).rev() {
        for j in 0..m {
            let mut s = b[k][j];
            for l in k + 1..n {
                s = s - a[k][l] * b[l][j];
            }
            b[k][j] = s / a[k][k];
        }
    }
    Ok(b)
}

fn to_vv<T: Copy>(a: MatRef<'_, T>) -> Vec<Vec<T>> {
    (0..a.nrows()).map(|i| (0..a.ncols()).map(|j| a[(i, j)]).collect()).collect()
}

fn mat_vv<T: Copy>(x: &[Vec<T>], ncols: usize) -> Mat<T> {
    Mat::from_fn(x.len(), ncols, |i, j| x[i][j])
}

/// Smallest matrix size at which the LU factorization and solve run on rayon threads.
/// Measured in plans/20261220_193608_faer-lu-for-solve-inv.md: threads lost at every size up to 1024 and won from 1536.
const LU_PAR_MIN: usize = 1536;

/// Purpose: Solve `A X = B` with faer's blocked partial-pivot LU, raising numpy's error on an exactly zero or NaN pivot.
/// Rationale: The previous unblocked LU on nested `Vec`s took over half of `expm` at large n; faer's LU is 14-20x faster there. faer does not report singularity, so the U diagonal is checked after factorization.
/// Constraints: Threads only from `LU_PAR_MIN`, passing its own `Par` so faer's global default (single-threaded, set at load) is not used.
/// Reference: Req: SRS-STATESP-012, plans/20261220_193608_faer-lu-for-solve-inv.md
fn lu_solve<T: Field + faer::traits::ComplexField>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> Result<Mat<T>> {
    if a.nrows() < LU_SMALL_SOLVE {
        return Ok(mat_vv(&lu_solve_small(to_vv(a), to_vv(b))?, b.ncols()));
    }
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::lu::partial_pivoting::solve;
    let (lu, fwd, bwd, par) = lu_factor(a)?;
    let perm = faer::perm::PermRef::new_checked(&fwd, &bwd, a.nrows());
    let mut x = b.to_owned();
    let mut mem = MemBuffer::new(solve::solve_in_place_scratch::<usize, T>(a.nrows(), x.ncols(), par));
    solve::solve_in_place(lu.as_ref(), lu.as_ref(), perm, x.as_mut(), par, MemStack::new(&mut mem));
    Ok(x)
}

/// Purpose: faer partial-pivot LU of `A` (L and U packed in one matrix) with its row permutation and thread setting, or numpy's error on an exactly zero or NaN pivot.
/// Rationale: Shared by `lu_solve` and `inv` so both apply the same singular rule and size cutoff.
/// Constraints: Threads only from `LU_PAR_MIN`, passing its own `Par` so faer's global default is not used.
/// Reference: Req: SRS-STATESP-012, plans/20261220_193608_faer-lu-for-solve-inv.md
#[allow(clippy::type_complexity)]
fn lu_factor<T: Field + faer::traits::ComplexField>(a: MatRef<'_, T>) -> Result<(Mat<T>, Vec<usize>, Vec<usize>, faer::Par)> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::lu::partial_pivoting::factor;
    let n = a.nrows();
    let par = if n >= LU_PAR_MIN { faer::Par::rayon(0) } else { faer::Par::Seq };
    let mut lu = a.to_owned();
    let (mut fwd, mut bwd) = (vec![0usize; n], vec![0usize; n]);
    let mut mem = MemBuffer::new(factor::lu_in_place_scratch::<usize, T>(n, n, par, Default::default()));
    factor::lu_in_place(lu.as_mut(), &mut fwd, &mut bwd, par, MemStack::new(&mut mem), Default::default());
    if (0..n).any(|i| {
        let d = Field::abs(lu[(i, i)]);
        d == 0.0 || d.is_nan()
    }) {
        return Err(Error::LinAlg("Singular matrix".into()));
    }
    Ok((lu, fwd, bwd, par))
}

/// Solve `A X = B` (`np.linalg.solve`). Singular `A` gives `Error::LinAlg`.
pub fn solve(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
    if a.nrows() != a.ncols() || a.nrows() != b.nrows() {
        return Err(Error::Dimension("solve: incompatible dimensions".into()));
    }
    lu_solve(a, b)
}

/// Complex `A X = B`.
pub fn csolve(a: MatRef<'_, c64>, b: MatRef<'_, c64>) -> Result<CMat> {
    if a.nrows() != a.ncols() || a.nrows() != b.nrows() {
        return Err(Error::Dimension("solve: incompatible dimensions".into()));
    }
    lu_solve(a, b)
}

/// Matrix inverse (`np.linalg.inv`).
///
/// Purpose: Inverse from faer's LU inverse routine, with the same singular rule and thread cutoff as `solve`.
/// Reference: Req: SRS-STATESP-012, plans/20261220_193608_faer-lu-for-solve-inv.md
pub fn inv(a: MatRef<'_, f64>) -> Result<Mat<f64>> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::lu::partial_pivoting::inverse;
    if a.nrows() != a.ncols() {
        return Err(Error::Dimension("solve: incompatible dimensions".into()));
    }
    let n = a.nrows();
    if n < LU_SMALL_INV {
        return Ok(mat_vv(&lu_solve_small(to_vv(a), to_vv(eye(n).as_ref()))?, n));
    }
    let (lu, fwd, bwd, par) = lu_factor(a)?;
    let perm = faer::perm::PermRef::new_checked(&fwd, &bwd, n);
    let mut out = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(inverse::inverse_scratch::<usize, f64>(n, par));
    inverse::inverse(out.as_mut(), lu.as_ref(), lu.as_ref(), perm, par, MemStack::new(&mut mem));
    Ok(out)
}

/// Determinant.
pub fn det(a: MatRef<'_, f64>) -> f64 {
    if a.nrows() == 0 {
        return 1.0;
    }
    a.determinant()
}

/// Eigenvalues of a general real square matrix (`np.linalg.eigvals`).
pub fn eigvals(a: MatRef<'_, f64>) -> Result<Vec<c64>> {
    if a.nrows() != a.ncols() {
        return Err(Error::Dimension("eigvals: matrix must be square".into()));
    }
    if a.nrows() == 0 {
        return Ok(vec![]);
    }
    if (0..a.nrows()).any(|i| (0..a.ncols()).any(|j| !a[(i, j)].is_finite())) {
        return Err(Error::LinAlg("Array must not contain infs or NaNs".into()));
    }
    a.eigenvalues()
        .map_err(|e| Error::LinAlg(format!("eigenvalue computation failed: {e:?}")))
}

/// Generalized eigenvalues of `(A, E)`; infinite eigenvalues are returned as `inf`.
pub fn eigvals_generalized(a: MatRef<'_, f64>, e: MatRef<'_, f64>) -> Result<Vec<c64>> {
    if a.nrows() == 0 {
        return Ok(vec![]);
    }
    /* faer 0.24 under-allocates the gevd workspace for a 1 x 1 pencil and
     * panics; the eigenvalue of a scalar pencil is the quotient */
    if a.nrows() == 1 {
        let b = e[(0, 0)];
        return Ok(vec![if b == 0.0 { c64::new(f64::INFINITY, 0.0) } else { c64::new(a[(0, 0)] / b, 0.0) }]);
    }
    /* RLICOT's DGGES port: faer's eigenvalue-only `gevd_real` leaves most
     * `beta` entries at zero for n >~ 50 (every eigenvalue reported infinite),
     * and its eigenvector path under-allocates for complex pairs; DGGES
     * recomputes (alpha, beta) from the generalized Schur form */
    let (mut aa, mut bb) = (a.to_owned(), e.to_owned());
    let g = rlicot::la::dgges::dgges(aa.as_mut(), bb.as_mut())
        .map_err(|e| Error::LinAlg(format!("generalized eigenvalues: {e:?}")))?;
    Ok((0..a.nrows())
        .map(|i| {
            if g.beta[i] == 0.0 {
                c64::new(f64::INFINITY, 0.0)
            } else {
                c64::new(g.alphar[i] / g.beta[i], g.alphai[i] / g.beta[i])
            }
        })
        .collect())
}

/// Singular values in descending order (`np.linalg.svd(a, compute_uv=False)`).
pub fn singular_values(a: MatRef<'_, f64>) -> Result<Vec<f64>> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Ok(vec![]);
    }
    let mut s = a
        .singular_values()
        .map_err(|e| Error::LinAlg(format!("{e:?}")))?;
    s.sort_by(|x, y| y.total_cmp(x));
    Ok(s)
}

/// Singular values of a complex matrix, descending.
pub fn csingular_values(a: MatRef<'_, c64>) -> Result<Vec<f64>> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Ok(vec![]);
    }
    let mut s = a
        .singular_values()
        .map_err(|e| Error::LinAlg(format!("{e:?}")))?;
    s.sort_by(|x, y| y.total_cmp(x));
    Ok(s)
}

/// Full SVD `A = U diag(s) V^T` (`np.linalg.svd`), singular values descending.
pub fn svd(a: MatRef<'_, f64>) -> Result<(Mat<f64>, Vec<f64>, Mat<f64>)> {
    let d = a.svd().map_err(|e| Error::LinAlg(format!("{e:?}")))?;
    let s: Vec<f64> = d.S().column_vector().iter().copied().collect();
    Ok((d.U().to_owned(), s, d.V().to_owned()))
}

/// Matrix rank (`np.linalg.matrix_rank`) with numpy's default tolerance.
pub fn matrix_rank(a: MatRef<'_, f64>, tol: Option<f64>) -> Result<usize> {
    let s = singular_values(a)?;
    let tol = tol.unwrap_or_else(|| {
        s.first().copied().unwrap_or(0.0) * a.nrows().max(a.ncols()) as f64 * f64::EPSILON
    });
    Ok(s.iter().filter(|&&x| x > tol).count())
}

/// Matrix 2-norm (largest singular value).
pub fn norm2(a: MatRef<'_, f64>) -> Result<f64> {
    Ok(singular_values(a)?.first().copied().unwrap_or(0.0))
}

/// 1-norm (maximum absolute column sum).
pub fn norm1(a: MatRef<'_, f64>) -> f64 {
    (0..a.ncols())
        .map(|j| (0..a.nrows()).map(|i| a[(i, j)].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Infinity norm (maximum absolute row sum).
pub fn norm_inf(a: MatRef<'_, f64>) -> f64 {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Purpose: Matrix exponential with `scipy.linalg.expm` semantics.
/// Rationale: Higham (2005) scaling-and-squaring Padé algorithm, the method scipy is based on.
/// Reference: Req: SRS-STATESP-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: N. J. Higham, The scaling and squaring method for the matrix exponential revisited, SIAM J. Matrix Anal. Appl. 26(4), 2005
pub fn expm(a: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(Error::Dimension("expm: matrix must be square".into()));
    }
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }
    const B13: [f64; 14] = [
        64764752532480000.,
        32382376266240000.,
        7771770303897600.,
        1187353796428800.,
        129060195264000.,
        10559470521600.,
        670442572800.,
        33522128640.,
        1323241920.,
        40840800.,
        960960.,
        16380.,
        182.,
        1.,
    ];
    let thetas = [
        (3usize, 1.495585217958292e-2),
        (5, 2.539398330063230e-1),
        (7, 9.504178996162932e-1),
        (9, 2.097847961257068),
    ];
    let norm = norm1(a);
    let id = eye(n);
    let a = a.to_owned();
    let pade = |a: &Mat<f64>, m: usize| -> Result<Mat<f64>> {
        let c: Vec<f64> = match m {
            3 => vec![120., 60., 12., 1.],
            5 => vec![30240., 15120., 3360., 420., 30., 1.],
            7 => vec![
                17297280., 8648640., 1995840., 277200., 25200., 1512., 56., 1.,
            ],
            _ => vec![
                17643225600.,
                8821612800.,
                2075673600.,
                302702400.,
                30270240.,
                2162160.,
                110880.,
                3960.,
                90.,
                1.,
            ],
        };
        let a2 = a * a;
        let mut pw = id.clone();
        let mut u = Mat::<f64>::zeros(n, n);
        let mut v = Mat::<f64>::zeros(n, n);
        for k in 0..=m / 2 {
            v += c[2 * k] * &pw;
            u += c[2 * k + 1] * &pw;
            pw = &pw * &a2;
        }
        let u = a * &u;
        solve((&v - &u).as_ref(), (&v + &u).as_ref())
    };
    for (m, th) in thetas {
        if norm <= th {
            return pade(&a, m);
        }
    }
    let s = ((norm / 5.371920351148152).log2().ceil()).max(0.0) as i32;
    let a = (0.5f64).powi(s) * &a;
    let a2 = &a * &a;
    let a4 = &a2 * &a2;
    let a6 = &a4 * &a2;
    let b = &B13;
    let u_inner = b[13] * &a6 + b[11] * &a4 + b[9] * &a2;
    let u = &a * (&a6 * &u_inner + b[7] * &a6 + b[5] * &a4 + b[3] * &a2 + b[1] * &id);
    let v_inner = b[12] * &a6 + b[10] * &a4 + b[8] * &a2;
    let v = &a6 * &v_inner + b[6] * &a6 + b[4] * &a4 + b[2] * &a2 + b[0] * &id;
    let mut r = solve((&v - &u).as_ref(), (&v + &u).as_ref())?;
    for _ in 0..s {
        r = &r * &r;
    }
    Ok(r)
}

// ---------------------------------------------------------------------------
// Polynomials (numpy convention: highest power first)
// ---------------------------------------------------------------------------

/// Remove leading zeros of a polynomial; the zero polynomial becomes `[0.0]`.
pub fn poly_trim(p: &[f64]) -> Vec<f64> {
    match p.iter().position(|&x| x != 0.0) {
        Some(i) => p[i..].to_vec(),
        None => vec![0.0],
    }
}

/// Purpose: Roots of a polynomial with `numpy.roots` semantics.
/// Rationale: Companion-matrix eigenvalues, stripping leading zeros and turning trailing zeros into zero roots as numpy does.
/// Reference: Req: SRS-LTI-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: numpy/lib/polynomial.py, roots
pub fn roots(p: &[f64]) -> Result<Vec<c64>> {
    let nz: Vec<usize> = p
        .iter()
        .enumerate()
        .filter(|(_, x)| **x != 0.0)
        .map(|(i, _)| i)
        .collect();
    if nz.is_empty() {
        return Ok(vec![]);
    }
    let trailing = p.len() - nz[nz.len() - 1] - 1;
    let p = &p[nz[0]..=nz[nz.len() - 1]];
    let n = p.len();
    let mut r = if n > 1 {
        let comp = Mat::from_fn(n - 1, n - 1, |i, j| {
            if i == 0 {
                -p[j + 1] / p[0]
            } else if i == j + 1 {
                1.0
            } else {
                0.0
            }
        });
        eigvals(comp.as_ref())?
    } else {
        vec![]
    };
    r.extend(std::iter::repeat_n(c64::new(0.0, 0.0), trailing));
    Ok(r)
}

/// Polynomial with the given roots (`numpy.poly`), complex coefficients.
pub fn poly_c(roots: &[c64]) -> Vec<c64> {
    let mut p = vec![c64::new(1.0, 0.0)];
    for &r in roots {
        let mut q = vec![c64::new(0.0, 0.0); p.len() + 1];
        for (i, &c) in p.iter().enumerate() {
            q[i] += c;
            q[i + 1] -= c * r;
        }
        p = q;
    }
    p
}

/// Polynomial with the given roots; imaginary parts dropped (numpy does this
/// when roots come in conjugate pairs).
pub fn poly(roots: &[c64]) -> Vec<f64> {
    poly_c(roots).into_iter().map(|c| c.re).collect()
}

/// Characteristic polynomial of a square matrix (`numpy.poly(A)`).
pub fn poly_matrix(a: MatRef<'_, f64>) -> Result<Vec<f64>> {
    Ok(poly(&eigvals(a)?))
}

/// Evaluate a real polynomial at a complex point (Horner).
pub fn polyval(p: &[f64], x: c64) -> c64 {
    p.iter().fold(c64::new(0.0, 0.0), |acc, &c| acc * x + c)
}

/// Evaluate a real polynomial at a real point.
pub fn polyval_re(p: &[f64], x: f64) -> f64 {
    p.iter().fold(0.0, |acc, &c| acc * x + c)
}

/// Evaluate a complex polynomial at a complex point.
pub fn polyval_c(p: &[c64], x: c64) -> c64 {
    p.iter().fold(c64::new(0.0, 0.0), |acc, &c| acc * x + c)
}

/// Polynomial sum (`numpy.polyadd`), right-aligned.
pub fn polyadd(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    let mut out = vec![0.0; n];
    for (i, &x) in a.iter().enumerate() {
        out[n - a.len() + i] += x;
    }
    for (i, &x) in b.iter().enumerate() {
        out[n - b.len() + i] += x;
    }
    out
}

/// Polynomial difference (`numpy.polysub`).
pub fn polysub(a: &[f64], b: &[f64]) -> Vec<f64> {
    let nb: Vec<f64> = b.iter().map(|x| -x).collect();
    polyadd(a, &nb)
}

/// Polynomial product (`numpy.polymul` / `convolve`).
pub fn polymul(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// Polynomial derivative (`numpy.polyder`).
pub fn polyder(p: &[f64]) -> Vec<f64> {
    let n = p.len();
    if n <= 1 {
        return vec![0.0];
    }
    (0..n - 1).map(|i| p[i] * (n - 1 - i) as f64).collect()
}

/// Polynomial division (`numpy.polydiv`): returns (quotient, remainder).
pub fn polydiv(u: &[f64], v: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let v = poly_trim(v);
    if v == [0.0] {
        return Err(Error::Value("polydiv: division by zero polynomial".into()));
    }
    let m = u.len() as isize - 1;
    let n = v.len() as isize - 1;
    let scale = 1.0 / v[0];
    let mut q = vec![0.0; (m - n + 1).max(1) as usize];
    let mut r = u.to_vec();
    if m >= n {
        for k in 0..=(m - n) as usize {
            let d = scale * r[k];
            q[k] = d;
            for (j, &vj) in v.iter().enumerate() {
                r[k + j] -= d * vj;
            }
        }
    }
    let r = poly_trim_tol(&r, 1e-14);
    Ok((q, r))
}

fn poly_trim_tol(p: &[f64], tol: f64) -> Vec<f64> {
    let scale = p.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1.0);
    match p.iter().position(|&x| x.abs() > tol * scale) {
        Some(i) => p[i..].to_vec(),
        None => vec![0.0],
    }
}

/// Sort complex values like `numpy.sort_complex` (by real, then imaginary part).
pub fn sort_complex(v: &mut [c64]) {
    /* total_cmp: a NaN must not break the total order (sort panics) */
    v.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
}

/// `numpy.logspace(start, stop, num)` (base 10).
pub fn logspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    linspace(start, stop, num)
        .into_iter()
        .map(|x| 10f64.powf(x))
        .collect()
}

/// `numpy.linspace(start, stop, num)` (endpoint included).
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    match num {
        0 => vec![],
        1 => vec![start],
        _ => {
            let step = (stop - start) / (num - 1) as f64;
            (0..num)
                .map(|i| {
                    if i == num - 1 {
                        stop
                    } else {
                        start + step * i as f64
                    }
                })
                .collect()
        }
    }
}

// ---------------------------------------------------------------------------
// numpy-style array printing
// ---------------------------------------------------------------------------

fn np_format_values(vals: &[f64]) -> Vec<String> {
    let finite: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    let max_abs = finite.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let min_abs = finite
        .iter()
        .filter(|x| **x != 0.0)
        .fold(f64::INFINITY, |m, x| m.min(x.abs()));
    let sci = max_abs >= 1e8
        || (min_abs < 1e-4 && min_abs.is_finite())
        || (min_abs.is_finite() && max_abs / min_abs > 1e3 && min_abs < 1e-4);
    let special = |x: f64| {
        if x.is_nan() {
            "nan".to_string()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        }
    };
    if sci {
        let mant_digits = finite
            .iter()
            .map(|x| {
                let s = format!("{:.7e}", x);
                let m = s
                    .split('e')
                    .next()
                    .unwrap_or("")
                    .trim_end_matches('0')
                    .to_string();
                m.split('.').nth(1).map_or(0, |f| f.len())
            })
            .max()
            .unwrap_or(0);
        vals.iter()
            .map(|&x| {
                if !x.is_finite() {
                    return special(x);
                }
                let s = format!("{:.*e}", mant_digits, x);
                let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
                let e: i32 = e.parse().unwrap_or(0);
                let m = if m.contains('.') {
                    m.to_string()
                } else {
                    format!("{m}.")
                };
                format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
            })
            .collect()
    } else {
        let frac = |x: f64| {
            let s = format!("{:.8}", x);
            let t = s.trim_end_matches('0');
            t.split('.').nth(1).map_or(0, |f| f.len())
        };
        let nfrac = finite.iter().map(|&x| frac(x)).max().unwrap_or(0);
        vals.iter()
            .map(|&x| {
                if !x.is_finite() {
                    return special(x);
                }
                let s = format!("{:.*}", nfrac, x);
                let s = if s == "-0"
                    || s.starts_with("-0.")
                        && s.trim_start_matches("-0.").bytes().all(|c| c == b'0')
                        && x == 0.0
                {
                    s.trim_start_matches('-').to_string()
                } else {
                    s
                };
                if nfrac == 0 { format!("{s}.") } else { s }
            })
            .collect()
    }
}

fn np_rows(a: MatRef<'_, f64>, sep: &str, indent: &str) -> String {
    let vals: Vec<f64> = (0..a.nrows())
        .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| a[(i, j)])
        .collect();
    let strs = np_format_values(&vals);
    let w = strs.iter().map(|s| s.len()).max().unwrap_or(0);
    let rows: Vec<String> = (0..a.nrows())
        .map(|i| {
            let cells: Vec<String> = (0..a.ncols())
                .map(|j| format!("{:>w$}", strs[i * a.ncols() + j]))
                .collect();
            format!("[{}]", cells.join(sep))
        })
        .collect();
    format!("[{}]", rows.join(&format!("{}\n{indent} ", sep.trim_end())))
}

/// numpy `str(array)` of a 2-D float array (approximation of numpy's
/// default print options: 8 significant fractional digits, aligned).
pub fn np_array_str(a: MatRef<'_, f64>) -> String {
    if a.nrows() == 0 || a.ncols() == 0 {
        return "[]".into();
    }
    np_rows(a, " ", "")
}

/// numpy `repr(array)` of a 2-D float array, e.g. `array([[1., 2.]])`.
pub fn np_array_repr(a: MatRef<'_, f64>) -> String {
    if a.nrows() == 0 || a.ncols() == 0 {
        return format!(
            "array([], shape=({}, {}), dtype=float64)",
            a.nrows(),
            a.ncols()
        );
    }
    format!("array({})", np_rows(a, ", ", "      "))
}

/// Purpose: Test-only copy of the hand-written LU solve that backed `solve`, `csolve` and `inv` before the faer LU change.
/// Rationale: Cross-checks the faer-backed routines on random and singular inputs.
/// Reference: Req: SRS-STATESP-012, plans/20261220_193608_faer-lu-for-solve-inv.md
#[cfg(test)]
mod oracle {
    use super::{Error, Field, Result};
    use super::lu_solve_small as lu_solve_scalar;


    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Random `n x n` matrix with `n` added to the diagonal, so it is well conditioned.
    fn rmat(n: usize, m: usize, seed: &mut u64, boost: bool) -> Vec<Vec<f64>> {
        (0..n).map(|i| (0..m).map(|j| lcg(seed) + if boost && i == j { n as f64 } else { 0.0 }).collect()).collect()
    }

    fn mat_of<T: Copy>(v: &[Vec<T>]) -> faer::Mat<T> {
        faer::Mat::from_fn(v.len(), v.first().map_or(0, |r| r.len()), |i, j| v[i][j])
    }

    fn assert_close<T: Field>(got: &faer::Mat<T>, want: &[Vec<T>], what: &str) {
        let scale = want.iter().flatten().map(|x| x.abs()).fold(1.0, f64::max);
        for (i, row) in want.iter().enumerate() {
            for (j, &w) in row.iter().enumerate() {
                let d = (got[(i, j)] - w).abs();
                assert!(d <= 1e-12 * scale, "{what} ({i},{j}): diff {d}");
            }
        }
    }

    fn is_singular<T>(r: Result<T>) -> bool {
        matches!(r, Err(Error::LinAlg(m)) if m == "Singular matrix")
    }

    #[test]
    fn solve_matches_scalar_oracle() {
        let mut seed = 7;
        for &(n, m) in &[(1, 1), (2, 2), (3, 1), (7, 2), (8, 8), (17, 3), (64, 64), (100, 5)] {
            let (a, b) = (rmat(n, n, &mut seed, true), rmat(n, m, &mut seed, false));
            let want = lu_solve_scalar(a.clone(), b.clone()).unwrap();
            let got = super::solve(mat_of(&a).as_ref(), mat_of(&b).as_ref()).unwrap();
            assert_close(&got, &want, &format!("solve {n}x{m}"));
        }
    }

    #[test]
    fn csolve_matches_scalar_oracle() {
        let mut seed = 11;
        for &(n, m) in &[(1, 1), (4, 2), (8, 8), (33, 4)] {
            let c = |re: Vec<Vec<f64>>, im: Vec<Vec<f64>>| -> Vec<Vec<super::c64>> {
                re.iter().zip(&im).map(|(r, i)| r.iter().zip(i).map(|(&x, &y)| super::c64::new(x, y)).collect()).collect()
            };
            let a = c(rmat(n, n, &mut seed, true), rmat(n, n, &mut seed, false));
            let b = c(rmat(n, m, &mut seed, false), rmat(n, m, &mut seed, false));
            let want = lu_solve_scalar(a.clone(), b.clone()).unwrap();
            let got = super::csolve(mat_of(&a).as_ref(), mat_of(&b).as_ref()).unwrap();
            assert_close(&got, &want, &format!("csolve {n}x{m}"));
        }
    }

    #[test]
    fn inv_matches_scalar_oracle() {
        let mut seed = 13;
        for n in [1, 2, 5, 8, 15, 16, 40] {
            let a = rmat(n, n, &mut seed, true);
            let id: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
            let want = lu_solve_scalar(a.clone(), id).unwrap();
            let got = super::inv(mat_of(&a).as_ref()).unwrap();
            assert_close(&got, &want, &format!("inv {n}"));
        }
    }

    #[test]
    fn empty_system_solves_to_empty() {
        let x = super::solve(faer::Mat::<f64>::zeros(0, 0).as_ref(), faer::Mat::<f64>::zeros(0, 2).as_ref()).unwrap();
        assert_eq!((x.nrows(), x.ncols()), (0, 2));
    }

    /// The threaded path (`n >= LU_PAR_MIN`) of `solve` and `inv` is checked by residual; the scalar oracle is too slow at this size.
    #[test]
    fn threaded_solve_has_small_residual() {
        let mut seed = 19;
        let n = super::LU_PAR_MIN;
        let a = mat_of(&rmat(n, n, &mut seed, true));
        let b = mat_of(&rmat(n, 2, &mut seed, false));
        let x = super::solve(a.as_ref(), b.as_ref()).unwrap();
        let r = &a * &x - &b;
        let worst = (0..n).flat_map(|i| (0..2).map(move |j| (i, j))).map(|(i, j)| r[(i, j)].abs()).fold(0.0, f64::max);
        assert!(worst <= 1e-10, "residual {worst}");
        let ai = super::inv(a.as_ref()).unwrap();
        let e = &a * &ai - faer::Mat::<f64>::identity(n, n);
        let worst = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| e[(i, j)].abs()).fold(0.0, f64::max);
        assert!(worst <= 1e-10, "inv residual {worst}");
    }

    /// Size 5 takes the small-matrix path; size 20 takes faer's LU in `solve` and `inv`.
    #[test]
    fn singular_inputs_raise_like_the_oracle() {
        let mut seed = 17;
        for n in [5, 20] {
            let mut zero_col = rmat(n, n, &mut seed, true);
            zero_col.iter_mut().for_each(|r| r[2] = 0.0);
            let mut dup_row = rmat(n, n, &mut seed, true);
            dup_row[3] = dup_row[1].clone();
            let mut nan_col = rmat(n, n, &mut seed, true);
            nan_col.iter_mut().for_each(|r| r[0] = f64::NAN);
            let b = rmat(n, 2, &mut seed, false);
            for (name, a) in [("zero column", zero_col), ("duplicate row", dup_row), ("NaN column", nan_col)] {
                assert!(is_singular(lu_solve_scalar(a.clone(), b.clone())), "oracle {name} n={n}");
                assert!(is_singular(super::solve(mat_of(&a).as_ref(), mat_of(&b).as_ref())), "solve {name} n={n}");
                assert!(is_singular(super::inv(mat_of(&a).as_ref())), "inv {name} n={n}");
            }
        }
    }
}

/// Purpose: Known-value tests for `det`, which wraps faer's LU-based `determinant()`.
/// Reference: Req: SRS-STATESP-012, plans/20261220_193608_faer-lu-for-solve-inv.md
#[cfg(test)]
mod det_tests {
    use super::{Mat, det};

    fn m(rows: &[&[f64]]) -> Mat<f64> {
        Mat::from_fn(rows.len(), rows.first().map_or(0, |r| r.len()), |i, j| rows[i][j])
    }

    #[test]
    fn det_known_values() {
        assert_eq!(det(Mat::<f64>::zeros(0, 0).as_ref()), 1.0, "empty matrix, numpy gives 1.0");
        assert!((det(m(&[&[1., 2.], &[3., 4.]]).as_ref()) + 2.0).abs() < 1e-14, "2x2");
        assert!((det(m(&[&[0., 1.], &[1., 0.]]).as_ref()) + 1.0).abs() < 1e-14, "row swap flips the sign");
        assert_eq!(det(m(&[&[1., 2.], &[2., 4.]]).as_ref()), 0.0, "singular");
        let t = m(&[&[2., 7., -1.], &[0., -3., 5.], &[0., 0., 0.5]]);
        assert!((det(t.as_ref()) + 3.0).abs() < 1e-14, "triangular: product of the diagonal");
    }

    #[test]
    fn det_is_multiplicative() {
        let a = Mat::from_fn(40, 40, |i, j| ((i * 7 + j * 13) % 11) as f64 / 11.0 + if i == j { 2.0 } else { 0.0 });
        let b = Mat::from_fn(40, 40, |i, j| ((i * 5 + j * 3) % 7) as f64 / 7.0 - 0.4 + if i == j { 1.5 } else { 0.0 });
        let (da, db, dab) = (det(a.as_ref()), det(b.as_ref()), det((&a * &b).as_ref()));
        assert!((dab - da * db).abs() <= 1e-10 * dab.abs(), "{dab} vs {da} * {db}");
    }
}
