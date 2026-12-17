"""Additive and dominance relationship kernels, leave-one-chromosome-out (LOCO).

Used by `hapdc ms --kernel AD` and/or `--loco`. Kernels are built from the
phased haplotypes written by `prep` (genotype = sum of the two haplotypes), on
the analysed samples only, from every `thin`-th marker with minor allele
frequency above `maf`.

Additive kernel (VanRaden 2008, method 1 with per-marker standardisation):
    z_ij = (g_ij - 2 p_j) / sqrt(2 p_j q_j),   K_A = Z Z' / m.
Dominance kernel (Vitezica et al. 2013, genotypic parameterisation):
    w_ij = -2 q_j^2 (g = 2), 2 p_j q_j (g = 1), -2 p_j^2 (g = 0),
    K_D = W W' / sum_j (2 p_j q_j)^2.
Both are Gower-centred and scaled (trace of the centred kernel = n - 1) before
they are combined, so the mixing weight rho is a share of genetic variance:
    K(rho) = (1 - rho) K_A + rho K_D.
rho is estimated once by profile REML on the genome-wide kernels (golden-section
search over [0, 1] after a coarse grid); the residual variance ratio is then
re-estimated by `Scan` for every kernel actually used, so with --loco each
chromosome is scanned with its own REML fit of the variance ratio.

The LOCO kernel of chromosome c is assembled from the genome-wide sums minus
chromosome c's own contribution, so the tested markers never enter the random
effect (no proximal contamination).
"""
import numpy as np
from scipy import optimize

from . import core

KINDS = ("A", "AD")


def _contrib(Hrows, cols, thin, maf, chunk=4000, dominance=True):
    """Sums for one set of marker columns: (ZZ', m, WW', sum (2pq)^2, n_used).

    Hrows is the (2n, m_c) haplotype block of the analysed samples (rows 2i, 2i+1),
    cols the global column indices of its markers (thinning is by global index,
    so a chromosome contributes the same markers to the total and to its own
    LOCO correction). With dominance=False the W sums are not accumulated at all
    (D is None, dden is 0.0): `--kernel A` must not pay for, or be able to fail
    on, a kernel it will never use."""
    keep = np.where(np.asarray(cols) % thin == 0)[0]
    n = Hrows.shape[0] // 2
    A = np.zeros((n, n)); m = 0; dden = 0.0
    D = np.zeros((n, n)) if dominance else None
    for lo in range(0, len(keep), chunk):
        j = keep[lo:lo + chunk]
        G = Hrows[0::2, j].astype(np.float64) + Hrows[1::2, j].astype(np.float64)
        p = G.mean(0) / 2.0; q = 1.0 - p
        ok = (np.minimum(p, q) > maf)
        if not ok.any():
            continue
        G, p, q = G[:, ok], p[ok], q[ok]
        Z = (G - 2 * p) / np.sqrt(2 * p * q)
        A += Z @ Z.T; m += Z.shape[1]
        if dominance:
            W = np.where(G == 2, -2 * q ** 2, np.where(G == 1, 2 * p * q, -2 * p ** 2))
            D += W @ W.T; dden += float(np.sum((2 * p * q) ** 2))
    return A, m, D, dden


def gower(K, what="relationship"):
    """Centre K (C K C, C = I - 11'/n) and scale it to trace n - 1.

    `what` names the kernel in the failure message. A kernel can be degenerate
    without anybody having asked for it -- all-homozygous genotypes at allele
    frequency 1/2 make the dominance deviation -1/2 whatever the genotype, so
    K_D is constant and has no variation -- and the message has to say which
    kernel that was, or the user is told their additive kernel is broken."""
    K = np.asarray(K, float)
    Kc = K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()
    tr = np.trace(Kc)
    if not np.isfinite(tr) or tr <= 0:
        raise core.AnalysisFailed("%s kernel has no variation (trace of the centred kernel = %g)"
                                  % (what, tr))
    return Kc * ((K.shape[0] - 1) / tr)


def from_sums(A, m, D, dden):
    """Gower-scaled (K_A, K_D) from accumulated sums.

    D is None (or a zero denominator) when the caller did not accumulate the
    dominance sums; the dominance kernel is then None, and every consumer here
    treats "None" as "not built" rather than as "all zero"."""
    if m < 1:
        raise core.AnalysisFailed("no polymorphic markers left for the relationship kernel")
    KA = gower(A / m, "additive")
    if D is None or not np.isfinite(dden) or dden <= 0:
        return KA, None
    return KA, gower(D / dden, "dominance")


def identifiability(KA, KD, resid_tol=1e-6, min_rank=2):
    """Is the dominance share rho estimable from this (K_A, K_D) pair?

    Returns dict(ok, reason, cos, resid, rank_a, rank_d). Two conditions:

    * The dominance kernel must have a component outside the additive one. The
      two matrices are compared after unit-norm scaling (the ratio is
      irrelevant because rho absorbs it): cos = <A, B> is the cosine between
      them and resid = ||B - cos A|| is the part of B that no value of rho can
      reproduce with A. resid -> 0 exactly when K_D is a multiple of K_A, and
      the off-diagonal correlation of the two kernels is *not* a substitute:
      it is close to zero both when the kernels are independent and when they
      coincide, so a correlation threshold passes the degenerate case.
    * Both kernels must span more than one direction (numerical rank >=
      min_rank). One marker gives a rank-1 kernel pair; no rho in [0, 1] is
      then distinguishable from any other by the likelihood.
    """
    KA = np.asarray(KA, float)
    KD = np.asarray(KD, float)
    if KA.shape != KD.shape or KA.shape[0] != KA.shape[1]:
        raise core.AnalysisFailed("kernels to compare must be square and the same size (%s vs %s)"
                                  % (KA.shape, KD.shape))
    out = dict(ok=False, reason="", cos=None, resid=None, rank_a=None, rank_d=None)
    # A non-finite entry has to be caught before matrix_rank, which runs an SVD
    # and raises LinAlgError out of a "does this kernel hold NaN" question.
    fa, fb = bool(np.isfinite(KA).all()), bool(np.isfinite(KD).all())
    na, nb = float(np.linalg.norm(KA)), float(np.linalg.norm(KD))
    if not (fa and fb):
        out["reason"] = ("%s holds non-finite values (NaN or inf), so its numerical rank and its "
                         "overlap with the other kernel are undefined; the dominance share cannot "
                         "be estimated" % ("the additive kernel" if not fa else "the dominance kernel"))
        return out
    if na == 0 or nb == 0:
        out["reason"] = ("a kernel is empty (norms %g, %g); the dominance share cannot be "
                         "estimated" % (na, nb))
        return out
    out["rank_a"] = int(np.linalg.matrix_rank(KA))
    out["rank_d"] = int(np.linalg.matrix_rank(KD))
    A, B = KA / na, KD / nb
    cos = float(np.sum(A * B))
    resid = float(np.linalg.norm(B - cos * A))
    out["cos"], out["resid"] = cos, resid
    if resid <= resid_tol:
        out["reason"] = ("the dominance kernel is indistinguishable from the additive kernel "
                         "(cosine %.6f, residual %.3g); every rho fits equally well" % (cos, resid))
        return out
    if min(out["rank_a"], out["rank_d"]) < min_rank:
        out["reason"] = ("the kernels have rank %d and %d, too few directions for a dominance share "
                         "to be estimated" % (out["rank_a"], out["rank_d"]))
        return out
    out["ok"] = True
    return out


def combine(KA, KD, rho):
    """K(rho) = (1 - rho) K_A + rho K_D; None or rho = 0 gives the additive kernel."""
    if KD is None or rho == 0:
        return KA
    return (1.0 - rho) * KA + rho * KD


def eig(K, floor=1e-6):
    S, U = np.linalg.eigh(K)
    return np.clip(S, floor, None), U


def _nll(KA, KD, rho, y, X):
    S, U = eig(combine(KA, KD, rho))
    f, d = core._reml_nll(U.T @ y, S, U.T @ X)
    return f, d


CHI2_1_95 = 3.841458820694124      # chi-square(1) 95 % quantile


def fit_rho(KA, KD, y, X, grid=11, tol=1e-3, level=CHI2_1_95, ci_step=0.02):
    """Profile REML for the dominance share rho in [0, 1].

    Returns dict(rho, rho_hat, nll, delta, nll_A, lrt, ci_lo, ci_hi, ci_width,
    ci_step, level, flat, n_eval). `rho` is None when `flat`; `rho_hat` is the
    profile argmin in every case. nll_A is the fit with the additive kernel alone
    (rho = 0) and lrt = 2 (nll_A - nll) >= 0 (a boundary test: compare with a
    50:50 mixture of 0 and chi-square(1) if used as a test).

    The interval is the profile-likelihood interval: the connected set of rho
    with 2 (nll(rho) - nll(rho_hat)) <= level, closed between 0 and 1, each edge
    refined by bisection to about ci_step / 64. rho is *not estimated* when that
    set is all of [0, 1] (`flat`): every value in the range fits the data equally
    well, so the point estimate carries no information and the additive kernel
    (rho = 0) is what the scan should use.

    0.7.12 decided this from span = 2 (max - min) of the profile nll over the
    evaluated points, which conflates "the profile is flat" with "the profile is
    steep but the optimum sits at a boundary": there the likelihood ratio at the
    optimum is 0 while span is large, so a bare point estimate went out (H23).
    An interval answers the question directly, and its width is reportable.
    """
    tab = {}

    def f(r):
        r = float(min(max(r, 0.0), 1.0))
        if r not in tab:
            tab[r] = _nll(KA, KD, r, y, X)
        return tab[r][0]

    pts = np.linspace(0.0, 1.0, grid)
    vals = [f(r) for r in pts]
    k = int(np.argmin(vals))
    lo, hi = pts[max(k - 1, 0)], pts[min(k + 1, grid - 1)]
    if hi > lo:
        res = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded", options=dict(xatol=tol))
        f(res.x)
    rb = min(tab, key=lambda r: tab[r][0])
    nll, dlt = tab[rb]
    nll0 = tab[0.0][0]

    def dev(r):
        return max(0.0, 2.0 * (f(r) - nll))       # >= 0 up to round-off at the optimum

    rs = np.unique(np.r_[np.arange(0.0, 1.0, ci_step), 1.0])
    inside = np.array([dev(r) <= level for r in rs])
    i = int(np.argmin(np.abs(rs - rb)))
    inside[i] = True                              # the optimum is always in the interval
    lo_i, hi_i = i, i
    while lo_i > 0 and inside[lo_i - 1]:
        lo_i -= 1
    while hi_i < len(rs) - 1 and inside[hi_i + 1]:
        hi_i += 1

    def edge(out_r, in_r):
        """Last r in (out_r, in_r] with dev(r) <= level; dev(out_r) > level."""
        for _ in range(6):
            mid = 0.5 * (out_r + in_r)
            if dev(mid) <= level:
                in_r = mid
            else:
                out_r = mid
        return in_r

    ci_lo = 0.0 if lo_i == 0 else edge(float(rs[lo_i - 1]), float(rs[lo_i]))
    ci_hi = 1.0 if hi_i == len(rs) - 1 else edge(float(rs[hi_i + 1]), float(rs[hi_i]))
    flat = bool(ci_lo <= 0.0 and ci_hi >= 1.0)
    # rho is None when the interval covers [0, 1]: rho_hat is then only the
    # profile argmin and must not be handed out as an estimate (H23).
    return dict(rho=None if flat else float(rb), rho_hat=float(rb),
                nll=float(nll), delta=float(dlt), nll_A=float(nll0),
                lrt=float(max(0.0, 2.0 * (nll0 - nll))),
                ci_lo=float(ci_lo), ci_hi=float(ci_hi), ci_width=float(ci_hi - ci_lo),
                ci_step=float(ci_step), level=float(level), flat=flat, n_eval=len(tab))
