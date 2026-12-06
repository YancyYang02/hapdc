"""LRD: mode-of-inheritance characterisation of detected loci (``hapdc ms --dominance``).

Theory (latent rank-one dominance)
----------------------------------
A haplotype unit has k haplotype classes with frequencies f. Suppose one untyped
biallelic causal variant is carried by a subset c of the classes (carrier frequency
P = sum of f over c) and has additive value a and dominance deviation d (genotypic
values -a, d, +a; HWE). Fisher's decomposition of the k x k diplotype mean table is

    M_ij = mu + alpha_i + alpha_j + delta_ij,   alpha_i = alpha* (c_i - P),
    delta_ij = theta * alpha_i * alpha_j,       theta = -2 d / alpha*^2,
    alpha*   = a + d (1 - 2P).

All k(k+1)/2 - k diplotype dominance deviations therefore lie on one known
direction, the outer product of the additive haplotype effects, and the
partition c is not needed to test them. With the additive haplotype effects
alpha_hat fitted, the column q_n = alpha_hat[h1_n] * alpha_hat[h2_n] is added to the
additive haplotype model; its coefficient estimates theta (Tukey's one-degree-of-
freedom test for non-additivity, applied to the two haplotypes of a diploid).

Per unit, in the whitened GLS model of the scan (same kinship, covariates and
phenotype transform as ``hapdc ms``):
  * pA     additive haplotype F test (A_joint);
  * pDOM1  1-df F test of q given the additive haplotype model (exact given the
           variance ratio, because q changes only by a term in the span of the
           additive model when alpha_hat is re-estimated);
  * theta, alpha*, P (best frequency-weighted two-group split of alpha_hat),
    d = -theta alpha*^2 / 2, a = alpha* - d (1 - 2P), k = d / a.
    The split is made on additive projections. Under strong over-dominance the
    group with the higher additive projection can carry the trait-decreasing
    allele (the average effect a + d(1 - 2p) changes sign), which shows up as
    a < 0. The allele is then re-oriented (a -> -a, P -> 1 - P, d unchanged), so
    a > 0 always refers to the homozygote of the trait-increasing allele and
    k = d / |a|; k > 0 means that allele is (partially) dominant, k < 0 that it
    is recessive. a = 0 gives k = NaN. (Fixed in 0.7.0.dev1; 0.7.0.dev0 returned
    NaN whenever a <= 0.)
    k is the dominance ratio of the latent causal allele under complete tagging.
    Under incomplete tagging it is biased in either direction: on average the
    simulations shrink it toward 0, but a constructed example with true k = 2
    gives k = 6, so |k| is NOT a bound in either direction.
  * k_plug: d/a from regressing on the recoded two-group genotype (descriptive).
  * k_lo, k_hi: percentile interval of k over a residual bootstrap in symmetric
    whitened coordinates (invariant to the sign/rotation of kinship eigenvectors).
  * LRD is defined only when the additive haplotype effects are identifiable
    beyond the covariates (lrd_testable); otherwise no test, k or label.
  * Labels: mode_point_estimate (category of the point estimate) and
    mode_resolved (only when the whole 95% interval lies in one category and the
    two-group split is stable over the bootstrap).

The primary unit of an anchor is the haplotype unit with the smallest pA (it
uses only the additive fit, on which DOM1 conditions); the ANCHOR-scale unit is
reported as a sensitivity result.

This module adds no detections. The loci come from a detection statistic
(P_M by default); LRD describes how the detected locus acts.
"""
import numpy as np

import zlib

from .core import window_design, f2p, copy_membership, diplotype_products
from . import scan as _SC
from . import ms as _M

# Mode labels from the point estimate k (boundaries fixed in PREREG_LRD_DA_v070.md),
# applied only to loci with a significant non-additivity call (BH over the loci of the run).
MODE_TABLE = "k<-1.25 under-dominance-like; -1.25<=k<-0.5 recessive-like; -0.5<=k<=0.5 partial/intermediate; " \
             "0.5<k<=1.25 dominant-like; k>1.25 over-dominance-like"


MODE_EDGES = (-1.25, -0.5, 0.5, 1.25)
MINC_PLUG = 5             # minimum expected count per recoded genotype class for k_plug
SPLIT_AGREE_MIN = 0.90    # bootstrap agreement of the two-group split needed for a resolved mode


def mode_label(k):
    if not np.isfinite(k):
        return "k not estimable"
    if k < -1.25:
        return "under-dominance-like"
    if k < -0.5:
        return "recessive-like"
    if k <= 0.5:
        return "partial/intermediate"
    if k <= 1.25:
        return "dominant-like"
    return "over-dominance-like"


def _split_scores(al, fr):
    """All ordered two-group splits of additive haplotype effects, best first:
    [(frequency-weighted between-group score, high-group class indices), ...]."""
    o = np.argsort(al, kind="stable"); v = al[o]; w = fr[o]; out = []
    for s in range(1, len(o)):
        m1 = np.average(v[:s], weights=w[:s]); m2 = np.average(v[s:], weights=w[s:])
        out.append((float(w[:s].sum() * w[s:].sum() * (m2 - m1) ** 2), tuple(sorted(int(x) for x in o[s:]))))
    out.sort(key=lambda x: -x[0])
    return out


def partition(al, fr):
    """Best frequency-weighted two-group split of additive haplotype effects."""
    o = np.argsort(al); v = al[o]; w = fr[o]; best = (-1.0, 1)
    for s in range(1, len(o)):
        m1 = np.average(v[:s], weights=w[:s]); m2 = np.average(v[s:], weights=w[s:])
        b = w[:s].sum() * w[s:].sum() * (m2 - m1) ** 2
        if b > best[0]:
            best = (b, s)
    s = best[1]
    astar = np.average(v[s:], weights=w[s:]) - np.average(v[:s], weights=w[:s])
    return astar, w[s:].sum() / w.sum(), o[s:]


_NAN_LRD = dict(pDOM1=np.nan, theta=np.nan, astar=np.nan, P=np.nan, a=np.nan, d=np.nan, k=np.nan, k_plug=np.nan)


class Unit:
    """One haplotype unit in the whitened GLS model of a ``scan.Scan``.

    0.7.0 (external review of 0.7.0.dev1):
      * diplotype product columns and the k_plug recoding are built per
        haplotype copy, so tied rare copies (fractional membership) give the
        expected indicators;
      * LRD (DOM1, theta, k, k_plug, bootstrap) is defined only when every
        additive haplotype contrast is identifiable beyond the fixed effects
        (rank([fixed, dosages]) - rank(fixed) == nk - 1); otherwise the fields
        are NaN with lrd_testable = 0 and lrd_reason;
      * k_plug is NaN unless every recoded genotype class has an expected
        count >= MINC_PLUG and the recoded columns add rank 2;
      * the bootstrap resamples individuals' residuals in symmetric whitened
        coordinates, which does not depend on eigenvector signs or rotations;
      * the two-group split, its margin over the runner-up split and its
        bootstrap agreement are exported.
    """

    def __init__(self, sc, s, t):
        d = window_design(sc.H[:, s:t], sc.minf, sc.minc)
        self.ok = d["nk"] >= 2
        if not self.ok:
            return
        nk = d["nk"]; dz = d["dos"]
        a1, a2, self.seqs = copy_membership(sc.H[:, s:t], sc.minf)
        if a1.shape != dz.shape or not np.allclose(a1 + a2, dz):
            raise RuntimeError("copy membership does not reproduce window_design dosages")
        self.a1, self.a2 = a1, a2
        self.nfrac = int(np.sum((a1 > 0) & (a1 < 1)) + np.sum((a2 > 0) & (a2 < 1)))
        Z, ia, ib = diplotype_products(a1, a2)
        Ut = sc.U.T; w = sc.w
        one = sc.one if sc.one.ndim == 2 else sc.one[:, None]
        self.nf = one.shape[1]
        self.Xf = np.column_stack([one, (Ut @ dz) * w[:, None]])
        self.Q = _SC._colbasis(self.Xf)
        self.Q0 = sc.Q0
        self.Uzw = (Ut @ Z) * w[:, None]
        self.ia, self.ib = ia, ib
        self.fr = dz.mean(0) / 2.0
        self.dz, self.Ut, self.w, self.one2 = dz, Ut, w, one
        self.nk, self.n = nk, sc.n
        self.dfa = int(self.Q.shape[1] - self.Q0.shape[1])
        self.identifiable = self.dfa == nk - 1
        self._kp = {}
        self._last = {}
        self._lastkey = None

    def _alpha(self, y):
        cf = np.linalg.lstsq(self.Xf, y, rcond=None)[0][self.nf:]
        return cf, cf - (self.fr @ cf) / self.fr.sum()

    def fit(self, y):
        Q = self.Q; n = self.n
        self._last = {}; self._lastkey = None
        RY = y - Q @ (Q.T @ y); rss1 = RY @ RY
        R0 = y - self.Q0 @ (self.Q0.T @ y); rss0 = R0 @ R0
        k = Q.shape[1]; df2 = n - k; dfa = self.dfa
        pA = float(f2p(np.array([((rss0 - rss1) / dfa) / (rss1 / df2)]), dfa, df2)[0]) if dfa > 0 and df2 > 0 else 1.0
        out = dict(pA=pA, nk=int(self.nk), df2=int(df2), dfa=dfa, nfrac_copies=self.nfrac)
        if not self.identifiable:
            out.update(_NAN_LRD, lrd_testable=0,
                       lrd_reason="additive haplotype effects not identifiable given covariates (extra df %d of %d)"
                       % (dfa, self.nk - 1))
            return out, None
        cf, al = self._alpha(y)
        Xq0 = self.Uzw @ (cf[self.ia] * cf[self.ib])
        Xq = Xq0 - Q @ (Q.T @ Xq0); qn = Xq @ Xq
        if df2 < 2:
            out.update(_NAN_LRD, lrd_testable=0, lrd_reason="no residual df for the product column")
            return out, None
        if qn <= 1e-8 * max(Xq0 @ Xq0, 1e-300):
            out.update(_NAN_LRD, lrd_testable=0, lrd_reason="product column in span of additive model")
            return out, None
        theta = (Xq @ RY) / qn
        ssq = (Xq @ RY) ** 2 / qn; rssq = max(rss1 - ssq, 1e-300)
        pD = float(f2p(np.array([ssq / (rssq / (df2 - 1))]), 1, df2 - 1)[0])
        astar, P, hi = partition(al, self.fr)
        dt = -theta * astar ** 2 / 2.0; at = astar - dt * (1 - 2 * P)
        if at < 0:                       # re-orient to the trait-increasing allele
            at, P = -at, 1.0 - P
        kk = dt / at if at > 0 else np.nan
        out.update(pDOM1=pD, theta=float(theta), astar=float(astar), P=float(P), a=float(at), d=float(dt),
                   k=float(kk), k_plug=self._kplug(y, hi), lrd_testable=1, lrd_reason="")
        out.update(self._last)
        sc_ = _split_scores(al, self.fr)
        self._lastkey = sc_[0][1]
        gap = ((sc_[0][0] - sc_[1][0]) / sc_[0][0] if sc_[0][0] > 0 else np.nan) if len(sc_) > 1 else 1.0
        out.update(split_high_classes=",".join(map(str, sc_[0][1])),
                   split_high_haplotypes=",".join(self.seqs[i] for i in sc_[0][1]),
                   class_haplotypes=",".join(self.seqs), class_freq=",".join("%.4f" % f for f in self.fr),
                   split_gap_rel=float(gap),
                   split_runnerup_classes=",".join(map(str, sc_[1][1])) if len(sc_) > 1 else "")
        resid = RY - theta * Xq
        return out, (y - resid, resid * np.sqrt(n / max(n - k - 1, 1)))

    def _kplug(self, y, hi):
        """d/|a| from the recoded two-group genotype, per haplotype copy; NaN with a
        reason unless all three classes have expected count >= MINC_PLUG and the
        recoded columns add rank 2 beyond the fixed effects."""
        key = tuple(sorted(int(x) for x in hi))
        if key not in self._kp:
            c1 = self.a1[:, list(key)].sum(1); c2 = self.a2[:, list(key)].sum(1)
            het = c1 * (1 - c2) + (1 - c1) * c2
            cnt = dict(n_hom_A=float((c1 * c2).sum()), n_het=float(het.sum()),
                       n_hom_B=float(((1 - c1) * (1 - c2)).sum()))
            X = np.column_stack([self.one2, self.Ut @ np.column_stack([c1 + c2 - 1, het]) * self.w[:, None]])
            rk = np.linalg.matrix_rank(X) - np.linalg.matrix_rank(self.one2)
            mc = min(cnt.values())
            why = "" if (rk == 2 and mc >= MINC_PLUG) else (
                "recoded genotype class count %.1f < %d" % (mc, MINC_PLUG) if mc < MINC_PLUG else
                "recoded additive/dominance columns rank %d of 2 beyond covariates" % rk)
            self._kp[key] = (X, cnt, why)
        X, cnt, why = self._kp[key]
        self._last = dict(cnt, k_plug_reason=why, k_extrapolated=int(min(cnt.values()) < MINC_PLUG))
        if why:
            return float("nan")
        bb = np.linalg.lstsq(X, y, rcond=None)[0]
        a, d = bb[-2], bb[-1]
        return float(d / abs(a)) if a != 0 else float("nan")

    def _split_of(self, y):
        return _split_scores(self._alpha(y)[1], self.fr)[0][1]

    def boot(self, fitted, resid, B, rng):
        """Residual bootstrap of k. Residuals are resampled by individual in the
        symmetric whitened coordinates e = U r (invariant to eigenvector signs and
        rotations): y* = fitted + U' e[idx]."""
        n = self.n; U = self.Ut.T
        if U.shape != (n, n):
            raise RuntimeError("symmetric bootstrap needs the full eigenbasis, got %s" % (U.shape,))
        e = U @ resid
        ks = np.empty(B); key0 = self._split_of(fitted); agree = 0
        for b in range(B):
            o, _ = self.fit(fitted + self.Ut @ e[rng.integers(0, n, n)])
            ks[b] = o["k"]; agree += int(self._lastkey is not None and self._lastkey == key0)
        f = ks[np.isfinite(ks)]
        res = dict(k_boot_ok=int(len(f)), k_lo=np.nan, k_hi=np.nan, k_boot_med=np.nan, k_boot_frac_abs_gt5=np.nan,
                   boot_B=int(B), split_boot_agree=float(agree / B) if B else np.nan)
        if len(f) >= 0.5 * B and len(f):
            res.update(k_lo=float(np.percentile(f, 2.5)), k_hi=float(np.percentile(f, 97.5)),
                       k_boot_med=float(np.median(f)), k_boot_frac_abs_gt5=float((np.abs(f) > 5).mean()))
        return res


def unit_rng(seed, y, ustart, uend, nk):
    """Bootstrap generator of one unit, seeded by (seed, unit coordinates, nk,
    phenotype hash): results do not depend on the order in which units are evaluated."""
    h = zlib.crc32(np.round(np.asarray(y, np.float64), 6).tobytes())
    return np.random.default_rng(np.random.SeedSequence([int(seed) & 0xffffffff, int(ustart) & 0xffffffff,
                                                         int(uend) & 0xffffffff, int(nk), int(h)]))


def anchor_eval(sc, anc_i, y, B, seed, pos):
    """LRD quantities of every haplotype unit of one anchor; returns the primary
    (smallest pA) and ANCHOR-scale units, with bootstrap CIs for k. A bootstrap
    is run once per marker interval; the ANCHOR row reuses it when it is the same
    interval as the primary (same_unit_as_primary = 1)."""
    a0, e0, lds = anc_i
    rows = []
    for scl, s, t in _M.anchor_units(a0, e0, lds):
        u = Unit(sc, s, t)
        if not u.ok:
            continue
        o, fr = u.fit(y)
        o.update(scale=scl, unit_start=int(pos[s]), unit_end=int(pos[t - 1]))
        rows.append((o, u, fr))
    if not rows:
        return None
    prim = min(range(len(rows)), key=lambda j: rows[j][0]["pA"])
    anc = [j for j, r in enumerate(rows) if r[0]["scale"] == "ANCHOR"]
    res = dict(n_units=len(rows))
    cache = {}
    for lab, j in (("primary", prim), ("anchor", anc[0] if anc else None)):
        if j is None:
            continue
        o, u, fr = rows[j]
        key = (o["unit_start"], o["unit_end"], int(u.nk))
        if B and fr is not None and o.get("lrd_testable") and np.isfinite(o["k"]):
            if key not in cache:
                cache[key] = u.boot(fr[0], fr[1], B, unit_rng(seed, y, *key))
            o = dict(o, **cache[key])
        if lab == "anchor":
            po = res.get("primary", {})
            o = dict(o, same_unit_as_primary=int((po.get("unit_start"), po.get("unit_end")) == key[:2]))
        res[lab] = o
    pv = [r[0]["pDOM1"] for r in rows if r[0].get("lrd_testable")]
    res["units_pDOM1_min"] = float(np.nanmin(pv)) if pv else float("nan")
    res["n_units_testable"] = len(pv)
    return res


def bh(p):
    """Benjamini-Hochberg q-values; NaN stays NaN."""
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]; o = np.argsort(pv); m = len(pv)
        r = pv[o] * m / np.arange(1, m + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty(m); qq[o] = np.minimum(r, 1.0); q[ok] = qq
    return q


def stable(o, B):
    """Bootstrap stability rule: a bootstrap was performed (B > 0, finite 95%
    interval), >= 50% finite replicates and <= 20% with |k| > 5. Without a
    bootstrap k is never called stable (0.7.0; dev1 returned stable for B = 0)."""
    if not B or not o.get("boot_B"):
        return False
    ok = o.get("k_boot_ok", 0); fr = o.get("k_boot_frac_abs_gt5", np.nan)
    return bool(np.isfinite(o.get("k", np.nan)) and np.isfinite(o.get("k_lo", np.nan))
                and np.isfinite(o.get("k_hi", np.nan)) and ok >= 0.5 * B and np.isfinite(fr) and fr <= 0.2)


def _category(k):
    return int(np.searchsorted(MODE_EDGES, k, side="left")) if np.isfinite(k) else -1


def k_direction(o):
    lo, hi = o.get("k_lo", np.nan), o.get("k_hi", np.nan)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return "k>0" if lo > 0 else ("k<0" if hi < 0 else "interval includes 0")


def mode_resolved(o, stable_):
    """Category of k only when k is stable, its 95% interval lies inside one
    category (edges MODE_EDGES) and the two-group split is chosen in at least
    SPLIT_AGREE_MIN of bootstrap replicates; otherwise 'unresolved: <reason>'."""
    if not stable_:
        return "unresolved: k not stable"
    lo, hi = o["k_lo"], o["k_hi"]
    # category membership as in mode_label: (-inf,-1.25) [-1.25,-0.5) [-0.5,0.5] (0.5,1.25] (1.25,inf)
    if mode_label(lo) != mode_label(hi):
        return "unresolved: interval crosses a category boundary"
    ag = o.get("split_boot_agree", np.nan)
    if not (np.isfinite(ag) and ag >= SPLIT_AGREE_MIN):
        return "unresolved: two-group split not stable (agreement %.2f)" % ag
    return mode_label(lo)


def summary_path(table):
    """Summary written next to an anchor table: NAME.anchors.tsv -> NAME.summary.json,
    NAME.tsv -> NAME.summary.json (the convention of `ms` and `merge`)."""
    p = str(table)
    if p.endswith(".anchors.tsv"):
        return p[:-len(".anchors.tsv")] + ".summary.json"
    if p.endswith(".tsv"):
        return p[:-len(".tsv")] + ".summary.json"
    return p + ".summary.json"


REQUIRED_COLS = ("chrom", "start_bp", "end_bp", "P", "sig_bonf", "first_marker", "last_marker", "testable")


def select_loci(path, gap):
    """Significant anchors of a hapdc >= 0.7.1 ``ms``/``merge`` anchor table, merged
    into loci when they lie within `gap` bp on one chromosome; the lead anchor
    has the smallest p-value (statistic M, column P).

    Significance is recomputed as P < threshold_bonf of the table's own
    summary.json; a table whose sig_bonf column disagrees (an edited table) or
    whose summary is missing, failed or from another statistic is refused
    (0.7.1, LRD_flag). Returns (loci, summary)."""
    import csv
    import json
    import os
    sp = summary_path(path)
    if not os.path.exists(sp):
        raise SystemExit("--dominance: %s has no summary %s; pass an anchor table written by "
                         "`hapdc ms` or `hapdc merge` (0.7.1 or later) together with its summary" % (path, sp))
    summ = json.load(open(sp))
    if summ.get("status") != "completed":
        raise SystemExit("--dominance: %s records status %r, not 'completed'" % (sp, summ.get("status")))
    if summ.get("statistic") != "M" or "fingerprint" not in summ:
        raise SystemExit("--dominance: %s was not written by hapdc >= 0.7.1 (statistic M with an analysis "
                         "fingerprint); re-run `hapdc ms`" % sp)
    import hashlib
    want = summ.get("anchors_sha256")
    with open(path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if not want or got != want:
        raise SystemExit("--dominance: %s is not the table recorded in %s (SHA-256 %s); the table was edited "
                         "after it was written or the summary belongs to another table"
                         % (path, sp, "missing" if not want else "differs"))
    thr = float(summ["threshold_bonf"])
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    if rows:
        miss = [c for c in REQUIRED_COLS if c not in rows[0]]
        if miss:
            raise SystemExit("--dominance: columns %s missing from %s" % (",".join(miss), path))
    bad = [r for r in rows if (float(r["P"]) < thr) != (r["sig_bonf"] == "1")]
    if bad:
        r = bad[0]
        raise SystemExit("--dominance: %d row(s) of %s have sig_bonf inconsistent with P < %.6g (summary "
                         "threshold), first %s:%s-%s; the table was edited or does not belong to %s"
                         % (len(bad), path, thr, r["chrom"], r["start_bp"], r["end_bp"], sp))
    sig = [r for r in rows if float(r["P"]) < thr]
    sig.sort(key=lambda r: (r["chrom"], int(r["first_marker"])))
    loci = []
    for r in sig:
        s, e, p = int(r["start_bp"]), int(r["end_bp"]), float(r["P"])
        f0, f1 = int(r["first_marker"]), int(r["last_marker"])
        L = loci[-1] if loci else None
        if L is not None and L["chrom"] == r["chrom"] and s - L["end"] <= gap:
            L["end"] = max(L["end"], e); L["n_anchors"] += 1
            if p < L["lead_p"]:
                L.update(lead_start=s, lead_end=e, lead_p=p, lead_first=f0, lead_last=f1)
        else:
            loci.append(dict(chrom=r["chrom"], start=s, end=e, n_anchors=1, lead_start=s, lead_end=e,
                             lead_p=p, lead_first=f0, lead_last=f1))
    for i, L in enumerate(loci):
        L["locus"] = "L%03d" % (i + 1)
    return loci, summ


def _logratio(a, b):
    t = np.finfo(float).tiny
    return abs(np.log(max(a, t) / max(b, t)))


def chrom_records(sc, anc, cols, targets, B, seed, pos):
    """Evaluate the target loci of one chromosome (called from cli._ms_chrom).

    The lead anchor is identified by its first and last marker index in the
    prep marker list (`cols` maps chromosome-local to genome-wide indices),
    which is unique even when markers share a bp position (0.7.1, H18)."""
    y = sc._design_matrix(None, 0)[:, 0]
    out = []
    for L in targets:
        rec = dict(L)
        hit = [i for i, (a0, e0, _) in enumerate(anc)
               if int(cols[a0]) == L["lead_first"] and int(cols[e0 - 1]) == L["lead_last"]]
        if len(hit) != 1:
            rec["error"] = "lead anchor not found in this scan (%d matches); were the ms options identical?" % len(hit)
            out.append(rec); continue
        i = hit[0]
        rr = _M.ms_scan(sc, anc, which=[i], variants=("M",), nadd=True, nadds=False)
        p_re = float(rr["P_MS"]["M"][0, 0])
        rec.update(lead_p_recomputed=p_re, reproduced=bool(_logratio(p_re, L["lead_p"]) < 1e-4))
        ev = anchor_eval(sc, anc[i], y, B, seed, pos)
        if ev is None:
            rec["error"] = "no haplotype unit with >= 2 classes"
        else:
            rec.update(ev)
        out.append(rec)
    return out


COLS = ["locus", "chrom", "start", "end", "n_anchors", "lead_start", "lead_end", "lead_p", "lead_p_recomputed",
        "reproduced", "n_units", "n_units_testable", "scale", "unit_start", "unit_end", "nk", "dfa", "nfrac_copies",
        "lrd_testable", "lrd_reason", "pA", "pDOM1", "q_DOM1", "nonadditive",
        "theta", "astar", "P", "a", "d", "k", "k_lo", "k_hi", "boot_B", "k_boot_ok", "k_stable", "k_direction",
        "mode_point_estimate", "mode_resolved",
        "k_plug", "k_plug_reason", "k_extrapolated", "n_hom_A", "n_het", "n_hom_B",
        "split_high_classes", "split_high_haplotypes", "class_haplotypes", "class_freq", "split_gap_rel",
        "split_runnerup_classes", "split_boot_agree",
        "anchor_same_unit_as_primary", "anchor_pDOM1", "anchor_k", "anchor_k_lo", "anchor_k_hi",
        "units_pDOM1_min", "error",
        # 0.7.4: size and scope of the BH family behind q_DOM1 / nonadditive
        "k_boot_frac_abs_gt5", "bh_n", "bh_scope"]

# BH family scopes (0.7.4). A run that covers only some chromosomes of the
# anchor table has a partial family: it writes no q-value, call, stability or
# mode, and the runs are combined with `hapdc dominance-merge`, which pools the
# raw pDOM1 of all loci and applies BH once.
BH_SCOPE_ALL = "all loci of the anchor table"
BH_SCOPE_PARTIAL = "partial: chromosomes of this run only; combine runs with hapdc dominance-merge"
# primary-unit fields needed to recompute q, the call, stability and the modes
RAW_KEYS = ("lrd_testable", "pDOM1", "k", "k_lo", "k_hi", "boot_B", "k_boot_ok", "k_boot_frac_abs_gt5",
            "split_boot_agree")
CALL_COLS = ("q_DOM1", "nonadditive", "k_stable", "k_direction", "mode_point_estimate", "mode_resolved",
             "bh_n", "bh_scope")


def calls(pr, B, fdr):
    """BH q over the testable primaries `pr` (list of dicts) and, per locus, the
    call-dependent fields (CALL_COLS without bh_scope)."""
    q = bh([o.get("pDOM1", np.nan) if o.get("lrd_testable") else np.nan for o in pr])
    nbh = int(np.isfinite(q).sum())
    out = []
    for o, qq in zip(pr, q):
        call = bool(np.isfinite(qq) and qq <= fdr)
        st = stable(o, B) if (o and call) else False
        out.append(dict(q_DOM1=qq, nonadditive=int(call), k_stable=int(st),
                        k_direction=k_direction(o) if st else "",
                        mode_point_estimate=(mode_label(o.get("k", np.nan)) if st else "k not stable") if call else "",
                        mode_resolved=mode_resolved(o, st) if call else "", bh_n=nbh))
    return out


def finish(records, B, fdr, joint=True):
    """joint=False (0.7.4): the run covers only part of the anchor table's loci;
    q, call, stability and modes are left empty (see BH_SCOPE_PARTIAL).
    Otherwise: BH q-values over the testable loci of the run, the non-additivity call,
    the k direction and the mode labels; returns rows in COLS order.

    nonadditive = 1: reproduced locus, lrd_testable = 1, BH q(DOM1) <= fdr.
    mode_point_estimate: category of the point estimate k (stable calls only);
    always to be described as a point-estimate label. mode_resolved: see
    mode_resolved(). Loci that are not testable get no q-value and no call."""
    pr = [r.get("primary", {}) for r in records]
    cc = calls(pr, B, fdr)
    keys = ("scale", "unit_start", "unit_end", "nk", "dfa", "nfrac_copies", "lrd_testable", "lrd_reason", "pA",
            "pDOM1", "theta", "astar", "P", "a", "d", "k", "k_lo", "k_hi", "boot_B", "k_boot_ok", "k_plug",
            "k_plug_reason", "k_extrapolated", "n_hom_A", "n_het", "n_hom_B", "split_high_classes",
            "split_high_haplotypes", "class_haplotypes", "class_freq", "split_gap_rel", "split_runnerup_classes",
            "split_boot_agree", "k_boot_frac_abs_gt5")
    rows = []
    for r, o, c_ in zip(records, pr, cc):
        an = r.get("anchor", {})
        row = dict(r, **{kk: o.get(kk) for kk in keys})
        if joint:
            row.update(c_, bh_scope=BH_SCOPE_ALL)
        else:
            row.update({k_: "" for k_ in CALL_COLS}, bh_scope=BH_SCOPE_PARTIAL)
        row.update(anchor_same_unit_as_primary=an.get("same_unit_as_primary"),
                   anchor_pDOM1=an.get("pDOM1"), anchor_k=an.get("k"), anchor_k_lo=an.get("k_lo"),
                   anchor_k_hi=an.get("k_hi"))
        rows.append([row.get(c, "") for c in COLS])
    return rows


DIAG = ("locus", "chrom", "start", "end", "n_anchors", "lead_start", "lead_end", "lead_p", "lead_p_recomputed",
        "reproduced", "error")


def diagnostic_rows(records):
    """Rows for loci whose lead p-values were not reproduced: identification and
    reproduction diagnostics only. No q-value, non-additivity call, k or mode is
    written, because these loci are not the loci of the detection table."""
    rows = []
    for r in records:
        row = {c: r.get(c, "") for c in DIAG}
        if not row.get("error"):
            row["error"] = "lead p-value not reproduced; LRD results withheld"
        row["nonadditive"] = ""
        rows.append([row.get(c, "") for c in COLS])
    return rows
