# Changelog

## 0.7.0 (2026-12-01)

Second external review of the LRD module (the corrections were first applied in
the analysis scripts, then carried into the package here; regression tests in
`tests/test_lrd_v070.py`).

- LRD is computed only when every additive haplotype contrast of the unit is
  identifiable beyond the covariates (`dfa = nk - 1`); otherwise `lrd_testable
  = 0` with `lrd_reason`, and the scan marks LRD/DOM1 invalid (L/LD/LM fall back
  to `A_joint`). dev1 tested units with partially collinear covariates, with
  results that depended on how the covariates were parameterised.
- Diplotype product columns and the `k_plug` recoding are built per haplotype
  copy (`core.copy_membership`, `core.diplotype_products`); with tied rare
  copies (fractional membership) dev1's dosage products were not indicators.
- `k_plug` is NaN unless every recoded genotype class has an expected count of
  at least 5 (`k_plug_reason`, `n_hom_A`, `n_het`, `n_hom_B`, `k_extrapolated`).
- Bootstrap: residuals resampled in symmetric whitened coordinates (invariant
  to eigenvector signs/rotations); one generator per unit seeded by the seed,
  unit coordinates and phenotype (independent of locus order); the primary and
  ANCHOR rows share one bootstrap when they are the same unit.
- `stable()` is false without a bootstrap (dev1 returned true for
  `--dominance-boot 0` and so emitted labels).
- Labels: `mode` is replaced by `mode_point_estimate` and `mode_resolved`
  (whole 95% interval in one category and split agreement >= 0.90), plus
  `k_direction`; the two-group split, its margin over the runner-up and its
  bootstrap agreement are exported. The BH family is the testable loci.

## 0.7.0.dev1 (2026-11-28; fixes from the external review of the LRD module)

- LRD orientation: when the derived additive effect `a` of the two-group split
  is negative (strong over-/under-dominance), the allele labels are swapped
  (`a -> -a`, `P -> 1 - P`) and `k = d/|a|`. dev0 returned `k = NaN` or a
  wrongly signed `k` in this regime. `k_plug` likewise uses `|a|`.
- Documentation no longer calls `k` a lower bound: under incomplete tagging the
  bias can go either way (exact counterexample in the README and tests).
- `merge`: every `sig_bonf_<V>` column is refreshed from `P_<V>` against the
  merged threshold (dev0 refreshed only the D flag, so `--dominance` on a
  merged table could select loci from per-chromosome flags). The summary gains
  `n_sig_extra`.
- `--dominance`: loci whose lead p-value is not reproduced get diagnostics only
  (no q-value, call, `k` or mode); dev0 ran them through BH labelling.
- `--dominance --chrom`: the summary counts the loci of this run (`n_loci`)
  separately from the table (`n_loci_in_table`) and lists chromosomes not run.
- README: the reproduction tolerance stated is the one the code uses
  (|log p ratio| < 1e-4); package metadata version now matches `__version__`.
- tests/test_lrd_review_20261128.py: seven regression tests; five fail on dev0.


- `ms --dominance ANCHORS_TSV`: mode-of-inheritance characterisation of
  detected loci by the latent rank-one dominance (LRD) model, in the new module
  `hapdc.lrd`. It adds no detections. Significant anchors of the detection
  statistic (default `M`) are merged into loci. The lead p-value of each locus
  is recomputed and must match the stored value. At the lead unit the command
  reports the 1-df non-additivity test `DOM1`, theta, the dominance ratio
  `k = d/a` with a bootstrap CI, a BH call over the loci, and a pre-specified
  mode label. Output files are `<trait>.dominance.tsv` and `.dominance.json`.
- README documents `--variants` (`M`, `X`, `LD`, `L`, `LM`, `Y`).
- New tests in `tests/test_lrd.py`: label boundaries, BH, recovery of the
  carrier partition, recovery of k under recessive and dominant simulation,
  DOM1 calibration under additivity, bootstrap CI and stability rule.

## 0.6.8

- `prep` records the sample identifier mode and passes it to phenotype and
  covariate alignment. Legacy/API automatic alignment rejects competing IID
  and FID_IID mappings instead of silently choosing one from a partial match.
- `merge` validates all input tables and summaries before writing outputs,
  rejects empty inputs and P values outside [0, 1], and stages both outputs
  before replacing existing files. Failed validation or staging leaves prior
  outputs intact. The two final replacements are not a crash-atomic transaction.
- Statistical components with no residual degrees of freedom are marked untestable using
  the genotype/design rank. Valid single-marker components remain available
  when a saturated haplotype-additive component is excluded.
- The direct regression-test entry point runs all 33 test definitions.
  Input-validation tests are collected separately by pytest.
- Covariates are centred and scaled before the rank check, the REML fit and the
  fixed-effect projection. Adding a constant to a covariate or changing its
  units no longer changes the rank decision, the REML estimate or any p-value.
  The REML profile and the projection use an orthogonal (QR) decomposition of
  the standardised design. A column is redundant when its residual norm, on
  unit-norm columns, is at most max(1e-8, 64 eps max|x| / sd). The mean and
  standard deviation used for each covariate are recorded in `summary.json`
  (`covariate_transform`). Results without covariates are unchanged.
- Sample identifiers must be unique in the VCF header, the GRM `.grm.id`
  (FID, IID pairs), the phenotype table and the covariate table. A repeated
  identifier stops the run with exit code 1 and names it. A GRM that uses one
  IID under several FIDs is matched on `FID_IID` when the VCF names samples
  that way, and is otherwise refused. Phenotype and covariate tables accept a
  `FID IID` header. The `.grm.bin` size is checked against the `.grm.id`.
  `io.read_grm` without `return_fid=True` refuses an IID that occurs twice.
- `ms` writes P and `P_nonadditive` with 17 significant digits, so `merge`
  reproduces the per-chromosome significance decision. `merge` warns about
  tables with P at 4 significant digits and lists them under
  `low_precision_tables`.
- `merge` derives the summary path from the real suffix of the output name
  (`NAME.tsv` gives `NAME.summary.json`) and refuses to overwrite an input. It
  finds each input table's own summary with the same rule.
- A trait with no variation, or with no residual degrees of freedom after the
  fixed effects, and any non-finite anchor statistic stop `ms` and `scan` with
  exit code 2. `ms` then writes `summary.json` with `"status": "FAILED"`, a
  `reason` and `n_sig` null, and no anchor table; a completed run records
  `"status": "completed"`. `merge` refuses FAILED shards.
- `report` reads the default LD-unit scan output (`scan_ld.npz`) as well as
  fixed-width windows, and its help states that it does not read `ms` tables.
- `--chrom` treats `1` and `chr1` as the same chromosome and stops when a
  requested chromosome is absent.
- An unphased heterozygous genotype (`0/1`) in the VCF stops `prep` with exit
  code 1 and names the marker and sample. `--skip-unphased` drops such markers
  instead and records the count.
