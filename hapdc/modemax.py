"""hapdc.modemax -- mode-of-inheritance maximum test (MODEMAX) for one haplotype unit.

CELL_F tests all diplotype cells of a unit jointly; with k retained haplotypes
it spends up to k(k+1)/2 - 1 degrees of freedom, most of them on directions
that no simple mode of inheritance produces. MODEMAX instead looks along a
prespecified dictionary of one-degree-of-freedom directions, each of which is a
named mode of inheritance of one haplotype or of a pair of haplotypes:

  add(h)   additive dosage of haplotype h            (0/1/2)
  rec(h)   homozygous for h                          (recessive action of h)
  het(h)   exactly one copy of h                     (over/under-dominance of h)
  car(h)   at least one copy of h                    (dominant action of h)
  set(a,b) both haplotypes drawn from {a, b}         (recessive action of an
           allelic class formed by two haplotypes, e.g. two loss-of-function
           haplotypes: a/a, a/b and b/b carriers share the effect)

The statistic is the largest |t| over the dictionary, each direction tested
alone against the null model with the scan's variance ratio. Its p-value is
the Hunter (1976) / Worsley (1982) upper bound for the union of the events
|Z_j| >= z:  P <= sum_j P(|Z_j| >= z) - sum_{(i,j) in T} P(|Z_i| >= z, |Z_j| >= z),
with T the maximum spanning tree of |corr(Z_i, Z_j)|. The bivariate normal
two-sided joint tail is computed with Owen's T function. The bound is never
below the true p-value of a Gaussian vector with that correlation matrix, so the
test is valid (conservative) at any dependence; it is exact for one direction.

All non-additive directions are linear combinations of the diplotype cell
indicators C already rotated for CELL_F (`Uc`), and the additive directions are
the rotated haplotype dosages (`Ud`), so the test needs no extra rotation by the
GRM eigenvectors. Every choice (dictionary, minimum count, collinearity rule) is
fixed in advance and depends on the genotypes only.
"""
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.special import owens_t
from scipy.stats import norm

__all__ = ["dictionary", "joint_tail2", "hunter_bound", "modemax_unit"]

COLLINEAR = 0.9999


def dictionary(d, minc=5):
    """Dictionary of one-df directions for a window_design result `d`.

    Returns (A, V, labels): A (nk, q) coefficients on the haplotype dosages and
    V (ncell, q) coefficients on the cell indicators; direction j is
    dos @ A[:, j] + C @ V[:, j]. Non-additive directions whose expected count
    of individuals with indicator 1 (or 0) is below `minc` are dropped.
    """
    nk = d["nk"]; C = d["C"]
    ck = np.asarray(d.get("ck", np.zeros(0, int))); cl = np.asarray(d.get("cl", np.zeros(0, int)))
    n = C.shape[0]; ncell = C.shape[1]
    cnt = C.sum(0)
    Acols, Vcols, lab = [], [], []

    def add_cell(v, name):
        k = float(cnt @ v)
        if k >= minc and n - k >= minc:
            Acols.append(np.zeros(nk)); Vcols.append(v.astype(float)); lab.append(name)

    for h in range(nk):
        a = np.zeros(nk); a[h] = 1.0
        Acols.append(a); Vcols.append(np.zeros(ncell)); lab.append("add(%d)" % h)
        nh = (ck == h).astype(int) + (cl == h).astype(int)
        add_cell(nh == 2, "rec(%d)" % h)
        add_cell(nh == 1, "het(%d)" % h)
        add_cell(nh >= 1, "car(%d)" % h)
    for a_ in range(nk):
        for b_ in range(a_ + 1, nk):
            add_cell(np.isin(ck, (a_, b_)) & np.isin(cl, (a_, b_)), "set(%d,%d)" % (a_, b_))
    if not lab:
        return np.zeros((nk, 0)), np.zeros((ncell, 0)), []
    return np.column_stack(Acols), np.column_stack(Vcols), lab


def joint_tail2(z, r):
    """P(|Z1| >= z, |Z2| >= z) for a standard bivariate normal with correlation r.

    z : (B,) thresholds; r : (E,) correlations. Returns (E, B). Uses
    P(Z1 >= z, Z2 >= z; r) = sf(z) - 2 T(z, sqrt((1 - r) / (1 + r))) (Owen 1956).
    """
    z = np.asarray(z, float)[None, :]
    r = np.clip(np.asarray(r, float), -0.999999, 0.999999)[:, None]
    sf = norm.sf(z)
    pp = np.clip(sf - 2.0 * owens_t(z, np.sqrt((1 - r) / (1 + r))), 0.0, sf)
    pm = np.clip(sf - 2.0 * owens_t(z, np.sqrt((1 + r) / (1 - r))), 0.0, sf)
    return 2.0 * (pp + pm)


def hunter_bound(pmin, R):
    """Upper bound on P(max_j |Z_j| >= z) with 2 sf(z) = pmin (B,), corr R (q, q)."""
    pmin = np.clip(np.asarray(pmin, float), 1e-300, 1.0)
    q = R.shape[0]
    if q == 1:
        return pmin
    Wt = -(np.abs(R) + 1e-12)
    np.fill_diagonal(Wt, 0.0)
    T = minimum_spanning_tree(Wt).tocoo()
    z = norm.isf(pmin / 2.0)
    pair = joint_tail2(z, R[T.row, T.col]).sum(0)
    return np.clip(q * pmin - pair, pmin, 1.0)


def modemax_unit(Xd, Xc, d, R0, rss0, p0, df, t2p, minc=5):
    """MODEMAX p-values (B,) of one unit and the label of the best direction
    for phenotype column 0, or (None, None, 0) if no direction is testable.

    Xd, Xc : whitened rotated dosages / cell indicators (n, nk), (n, ncell);
    R0, rss0 : null-model residuals (n, B) and RSS (B,); p0 : projection off the
    fixed effects; df : residual df of a one-direction model; t2p : two-sided t p.
    """
    A, Vc, lab = dictionary(d, minc)
    if not lab:
        return None, None, 0
    X0 = Xd @ A + Xc @ Vc
    X = p0(X0)
    nr = (X * X).sum(0)
    raw = (X0 * X0).sum(0)
    ok = nr > 1e-8 * np.maximum(raw, 1e-300)
    if not ok.any():
        return None, None, 0
    X = X[:, ok]; nr = nr[ok]; lab = [l for l, o in zip(lab, ok) if o]
    Xs = X / np.sqrt(nr)
    R = Xs.T @ Xs
    keep = []
    for j in range(R.shape[0]):
        if all(abs(R[j, k]) < COLLINEAR for k in keep):
            keep.append(j)
    Xs = Xs[:, keep]; R = R[np.ix_(keep, keep)]; lab = [lab[j] for j in keep]
    b = Xs.T @ R0
    rss = np.clip(rss0[None, :] - b * b, 1e-300, None)
    t = b / np.sqrt(rss / df)
    pj = np.clip(t2p(t, df), 1e-300, 1.0)
    pmin = pj.min(0)
    p = hunter_bound(pmin, R)
    return p, lab[int(np.argmin(pj[:, 0]))], len(keep)
