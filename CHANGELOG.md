# Changelog

## 0.7.14
- Added opt-in Linux `ms --anchor-jobs N` for parallel association discovery
  within a chromosome. The parent builds the full chromosome's LD blocks,
  anchors and null-model state once; workers evaluate the existing batches at
  one BLAS thread each. The original order, statistics, outputs and default
  (serial within each chromosome) are preserved. Requests exceeding available
  CPUs or batches are capped and the actual count is printed. Not compatible
  with nested chromosome parallelism or `--dominance`; use `--anchor-jobs 1`
  on Windows and macOS. Memory use can grow with worker caches.
- Fixed residual worker BLAS settings when calling the Python CLI repeatedly
  in one process.

## 0.7.13
- **`--kernel A` no longer builds, or fails on, the dominance kernel it will not
  use.** 0.7.12 always accumulated the dominance sums, so `K_D` could abort a run
  for a panel on which `K_A` is perfectly well defined: with every individual
  homozygous and allele frequency exactly 1/2, each dominance deviation is
  -2p^2 = -2q^2 = -1/2 whatever the genotype, `K_D` is constant, and `gower`
  raised "relationship kernel has no variation" from a kernel nobody asked for.
  `_contrib(..., dominance=False)` now skips the W sums entirely, `from_sums`
  returns `K_D = None` when none were accumulated, `combine` treats `None` as
  rho = 0, and the LOCO path requests per-chromosome dominance sums only when a
  dominance kernel exists. The no-variation message also names the kernel
  ("additive" or "dominance"). On the panel above, `--kernel A` keeps all 8
  markers and the scan runs; `--kernel AD` still stops, with "dominance kernel
  has no variation".
- **The dominance share is reported with a 95 % profile-likelihood interval, and
  "not estimated" now means that interval covers [0, 1].** 0.7.12 decided it from
  `span` = 2 (max - min) of the profile nll over a grid, which conflates "the
  profile is flat" with "the profile is steep but the optimum sits at a
  boundary": there the likelihood ratio at the optimum is 0 while span is large.
  On the 60-marker panel in `tests/fixture071.py` span is 3.0 -- 150x the old
  threshold -- while the likelihood ratio at the optimum is 0.00, so 0.7.12
  printed a bare `dominance share rho=...` that cannot be told from an estimate.
  `kernels.fit_rho` now finds the connected set of rho with
  2 (nll(rho) - nll(rho_hat)) <= 3.841 on a grid of step 0.02 and bisects each
  edge to about ci_step / 64, returning `ci_lo`, `ci_hi`, `ci_width`, `ci_step`,
  `level`, `flat`, `n_eval`, the profile argmin as `rho_hat`, and `rho = None`
  when `flat`. `span` is gone. The printed line is
  `dominance share rho=0.62 (95% profile-likelihood interval [0.39, 0.81])` when
  the share is estimable, and `dominance share rho=NA (95% profile-likelihood
  interval [0.00, 1.00]; profile likelihood is flat over [0, 1])` followed by a
  `warning: ... DominanceShareUnestimated ...` line otherwise, in which case the
  scan runs on the additive kernel. The summary records `null_kernel.rho` (null
  when unestimated -- not 0.0), `rho_estimated`, `rho_ci` and `rho_lrt`.
- **`kernels.identifiability` diagnoses a non-finite kernel instead of raising.**
  A NaN or infinity reached `np.linalg.matrix_rank`, whose SVD raised
  `LinAlgError: SVD did not converge` out of `ms`. Finiteness of both kernels is
  now checked before any norm or SVD: a non-finite entry returns `ok = False`
  with a reason naming the kernel that holds it, and an all-zero kernel gets its
  own message. `rank_a` / `rank_d` are `None` when they were never computed, so
  a caller cannot mistake the place-holder for a rank.
- Tests: `tests/test_v0713_fixes.py` (12 tests, 12 cases). The 0.7.12 test that
  asserted a bare `dominance share rho=` on the 60-marker fixture is corrected:
  that fixture's trait carries no dominance signal, so the honest output there is
  the unestimated form, and the estimated form is covered on phenotypes that do
  carry dominance variance (simulated rho = 0.9 recovered behind the CLI, and
  rho = 0.8 at kernel level recovered as 0.62 with interval [0.39, 0.81]).
- Tree: the source archive no longer carries four stray files that sat in the
  0.7.12 source tree (`io.py`, `pyproject.toml.tmp`, `hapdc/cli.py.orig0713`,
  `hapdc/kernels.py.orig0713`). None was imported or tested, and none was ever
  in the GitHub repository; the package file list is unchanged.

## 0.7.12
- **`ms --kernel AD` no longer reports a dominance share that the data cannot
  identify.** The guard added in 0.7.1 compared the off-diagonal correlation of
  the two kernels and refused above 0.999. That correlation is close to zero
  both when the kernels are independent and when they coincide, so the guard
  never fired in the case it was written for: a one-marker panel printed
  `dominance share rho=1.000 (LRT 0.00)` and wrote a full anchor table, and a
  five-marker panel reported a rho that moved with the random seed while the
  likelihood-ratio statistic stayed at numerical zero. The decision now uses
  `kernels.identifiability`: the two Gower-scaled kernels are compared after
  unit-norm scaling, and the run stops when the dominance kernel has no
  component outside the additive one (relative residual <= 1e-6, measured
  ~1e-16 for equal, scaled and round-off-jittered kernels and >= 0.95 on every
  real panel tried here) or when either kernel has numerical rank < 2. The
  error says which condition failed, and no anchor table is written.
- **A `rho` that the data do not estimate is now labelled as such.** Rank and
  geometry are not enough: a two-marker panel passes the test above and still
  printed `rho=1.000 (LRT 0.00)`, a value the optimiser landed on because the
  profile likelihood is flat over the whole interval. The printed line now
  carries the range of the profile over [0, 1] and says `rho is not estimated
  from these data` when that range is below 2e-2 (measured 1e-3 with two
  markers, 5e-4 with nine, 3.0 with the 60-marker panel). The computed value is
  unchanged.
- **`ms` validates the trait index.** An index past the prepared traits raised a
  bare numpy `IndexError` with a traceback; a negative index wrapped around to
  the last trait and ran a complete scan on a phenotype nobody asked for. Both
  now stop with a message listing the prepared traits.
- **Two VCF records at one position with ID `.` no longer share a marker name.**
  Names fall back to `chrom:pos` when the ID is missing, so two records that
  differ only in ALT were reported under one label. The analysis was unaffected
  (only chromosome and position feed the scan); the label is what anchor tables
  and figures show. The first record keeps `chrom:pos`, later ones are qualified
  with the ALT allele.
- Tests: `tests/test_v0712_fixes.py` (10 tests, 12 cases; 9 cases fail on 0.7.11,
  3 of them for the missing `kernels.identifiability`).

## 0.7.11
- **A directory written by hapdc 0.7.8 or earlier, re-prepped in place while
  `ms` reads it, no longer gives mislabelled results.** Such a `meta.json` has
  no file checksums, so in 0.7.10 nothing tied the data files to the
  `meta.json` that `ms` had read: a `prep` that replaced the directory between
  the two reads made `ms` scan the new phenotypes under the old trait names
  (reproduced on Linux and Windows). `ms` now keeps `meta.json` open until
  every data file is loaded and, for a directory without checksums, requires
  each path to still be the same file (device, inode, size, modification
  time) as the one it opened; otherwise it stops with an error. On Windows the
  open `meta.json` also stops the `prep`, which leaves the directory as it was.
  Directories written by 0.7.9 or later are unaffected (checksums already
  guard them).
- **A failed rollback keeps the previous files.** When a `prep` commit failed
  and putting the previous files back also failed, 0.7.10 deleted the staging
  directory that held them, and one branch reported the directory as
  unchanged. The previous files are now moved into a `.prep-backup-*`
  subdirectory, which is deleted only when every file is back in place. If
  the restore is incomplete the backup is kept, `meta.json` is removed (or, if
  that also fails, the error says so), and the error names the backup and the
  files that were not restored. The "left as it was" message is given only
  when every file was restored.
- Tests: `tests/test_v0711_legacy_and_rollback.py` (9 tests; 6 fail on 0.7.10).

## 0.7.10
- **`prep` rewriting a directory while `ms` reads it no longer reaches the
  scan.** In 0.7.9, `ms` checked the prep files against `meta.json` by path and
  then opened them by path again to load them; the fingerprint and the
  `summary.json` provenance hashed them by path a third time after the scan. A
  `prep` that replaced the directory between the check and the load made `ms`
  exit 0 with the earlier trait name on the new data. On the toy example (new
  VCF sample order, permuted and renamed phenotypes), the raced `ms` wrote
  `y.summary.json`, its anchor p-values and its `prep_md5` fingerprint
  differed from the clean run, and `meta.json` on disk then named the traits
  `y_new`, `z_new`. `ms` now reads `meta.json` once and opens each data file
  once, hashing and loading it from that handle (`hap.npy` is memory-mapped
  from it); the fingerprint and provenance use those hashes. A replacement
  before a file is opened makes its checksum disagree with `meta.json` and
  `ms` stops; one after it is opened does not reach this run, whose results
  and records then describe the earlier prep exactly. Workers started with
  `--jobs` inherit the same mapping.
- `prep` holds an exclusive lock file (`.prep.lock`) while it replaces the
  files of a directory. A second `prep` into a locked directory stops with an
  error before writing anything; `ms` names the lock when it finds `meta.json`
  missing. A lock left by a killed `prep` must be deleted by hand.
- `prep` moves the old files aside before moving the new ones in, and puts
  the old files back if either step fails. On Windows, where a file that a
  running `ms` has open cannot be renamed, 0.7.9 had by then already removed
  `meta.json` and replaced `eig.npz`, so the earlier prep was lost and the
  running `ms` stopped with an uncaught `FileNotFoundError`; 0.7.10 refuses the
  `prep` and leaves the directory as it was. Only if the restore itself fails
  is the directory left without `meta.json`, which `ms` refuses.
- Anchor tables on a clean prep are unchanged from 0.7.9.

## 0.7.9
- **A failed `prep` rerun no longer leaves a mixed prep directory.** Up to
  0.7.8, `prep` wrote `eig.npz`, `K_keep.npy` and `hap.npy` before it read the
  phenotype files, and `traits.npy`, `keep.npy`, `markers.json` and `meta.json`
  only afterwards. Rerunning `prep` into a directory that already held a
  result, with a new VCF and a phenotype file that was missing or invalid,
  stopped with an error but left the new genotypes and GRM beside the old
  phenotypes and `meta.json`. `ms` then completed on that mixture. On the toy
  example (VCF sample order shuffled, phenotype path missing), all 31 anchor
  p-values changed and the one Bonferroni-significant anchor was lost. `prep`
  now checks that every input file exists before reading anything, builds all
  outputs in memory, writes them into a staging directory, then removes the old
  `meta.json`, moves the data files in and writes `meta.json` last. A failure
  before the commit leaves the directory unchanged; an interruption during the
  commit leaves a directory without `meta.json`, which `ms` refuses.
- `meta.json` records the MD5 and size of every data file it was written with
  (`files`), plus `n_grm` and `hapdc_version`. `ms` checks them before loading,
  refuses a directory whose files do not match, and checks the shapes of all
  prep arrays against each other and against `meta.json`.
- Prep directories written by 0.7.8 and earlier carry no checksums. `ms` still
  reads them, with a warning, but refuses one in which `eig.npz`, `K_keep.npy`
  or `hap.npy` is more than 2 s newer than `meta.json`: a single old `prep`
  writes those three first, so newer genotype files mean that a later rerun
  failed after replacing them. Copying a directory without preserving file
  times can defeat this check; rebuild such directories with 0.7.9 if in doubt.
- **`prep` fails when no phenotype sample matches the genotypes.** 0.7.8
  returned success and wrote a directory with `n=0`; the error appeared only at
  `ms`. `prep` now stops with exit status 1, names the phenotype file, the
  sample-ID mode and the first VCF sample names, and writes nothing. A trait
  that is missing for every matched sample (while other traits are not) is
  reported as a warning.
- Tests: `tests/test_v079_prep_atomic.py` (9 regression tests; all fail on
  0.7.8). `run_tests.py` supports the `monkeypatch` fixture. Tests that replace
  prep files on purpose re-record the checksums (`_reseal`).

## 0.7.8
- `MANIFEST.in` contained a single stray line (`x=1`) and nothing else, so the
  source distribution had no manifest rules at all: setuptools picked up tests
  and examples only through its defaults, and any file it does not default to
  would have been silently dropped. It now lists the documentation files and
  includes `tests/` and `examples/` explicitly; the 0.7.8 sdist ships 50 files
  with both directories present.

- The dominance table writes `pDOM1` and `q_DOM1` at full precision. `%.6g`
  printed a q of 0.05000002 as `0.05` next to `nonadditive = 0`, so a row read
  as a contradiction between its own q and its own call, and q could not be
  re-derived from the printed p. Both columns now round-trip like `k`, through
  the same shortest-text rule; the remaining numeric columns keep the short
  form because the merge compares them within 1e-5 relative. Tables written by
  0.7.7 and earlier need a re-export for the printed q to match their calls.
- Version metadata is one number again: `pyproject.toml`, `hapdc.__version__`,
  `CITATION.cff` (which still said 0.7.2) and `.zenodo.json` now all read 0.7.8.

## 0.7.7 (candidate)

- The dominance table a run writes now reads back as that run's own numbers, so
  `dominance-merge` accepts every shard the scan produces. The stability and mode
  labels are re-derived from a row's *printed* cells (below), but the cells print
  `%.6g`, which rounds: a `k_boot_frac_abs_gt5` of 0.20000005 came out as `0.2`,
  crossed the `<= 0.2` stability edge, and the run was refused by its own merge
  (`k_stable` 1 in the row against 0 in the sidecar). A `k_lo`/`k_hi` endpoint just
  outside `MODE_EDGES` and a `split_boot_agree` just under `SPLIT_AGREE_MIN` failed
  the same way. The five fields the label rules read — `k`, `k_lo`, `k_hi`,
  `k_boot_frac_abs_gt5`, `split_boot_agree` — are now written with the shortest
  text that parses back to the same float (`%.6g` where that is already exact,
  `repr` otherwise); a test scans the rule functions and fails if a field they read
  ever drops out of that set. Every other column keeps `%.6g`, because the merge
  compares those only numerically, within 1e-5 relative, and exactness there would
  only widen the table.
- `report` keeps its exact `sig_bonf`-against-threshold check: anchor P cells are
  written at `%.17g`, so the cell a reader compares is the same double the flag was
  decided from, and no tolerance is needed. A test asserts that precision rather
  than the tolerance, so a future short form here fails loudly.

## 0.7.6 (candidate)

- `dominance-merge` no longer refuses the software's own untestable loci. The scan
  writes a missing statistic as `nan` in the run table and as `null` in its sidecar;
  0.7.5 compared the two as spellings, so the pair read as a disagreement and the merge
  stopped. On the formal LRD data two loci are untestable (additive haplotype effects not
  identifiable given covariates), so no run covering them could be merged at all. All
  spellings of "missing" now compare equal: empty, `nan`, `-nan`, `inf`, `-inf`, `none`
  and `null`.
- `dominance-merge` cross-checks every sidecar field its labels read, not only
  `pDOM1`: `lrd_testable`, `pDOM1`, `k`, `k_lo`, `k_hi`, `boot_B`, `k_boot_ok`,
  `k_boot_frac_abs_gt5`, `split_boot_agree`. The refusal names the shard, the locus and
  every disagreeing field with both values. Editing only `k_lo`/`k_hi` in a sidecar
  previously merged silently and left a mode label contradicting the interval printed in
  the same row.
- `dominance-merge` re-derives stability, direction, point-estimate label and resolved
  mode from the row's own printed cells and refuses a locus whose labels disagree with
  them. Rows print `%.6g`, so a full-precision value at a category edge can carry a label
  the printed interval does not support; such a locus is refused, not mislabelled.

## 0.7.5 (candidate)

- A second `merge` no longer resets the family-wise level (external review). 0.7.4
  kept the family size across a chained merge but not alpha: merging at 0.001 and
  then merging the result again recomputed the threshold at the CLI default of
  0.05, i.e. 50-fold looser, and one anchor flipped to significant on the
  reviewer's table. The level is now inherited exactly like the family size -- the
  summary records `alpha`, and every merge reads it back. An explicit `--alpha`
  still wins over the inherited level and prints a note; inputs recording
  different levels are refused unless `--alpha` merges them at one level.
- `dominance-merge` no longer mixes sidecar P values with table rows. BH ranks
  the full-precision `pDOM1` from the JSON sidecars while every output column came
  from the run tables, so editing a sidecar produced a line whose
  `P_DOM1 = 0.709355`, `q = 1e-9` and non-additivity call contradicted each other.
  Each reproduced row is now checked against its sidecar's P (relative tolerance
  1e-5) and `lrd_testable`; any disagreement, and any row marked reproduced with
  no sidecar entry, stops the merge.
- `dominance-merge` refuses an output that is one of its inputs. Writing over a
  run table (or its sidecar) destroyed the full-precision statistics the merge
  needs and left that shard unusable as an input; both output paths are now
  compared with every input before anything is written.
- The LRD level must be a level. `--dominance-fdr` accepted 2, -0.1, 0 and 1 --
  a level of 2 called every locus non-additive -- and `dominance-merge` accepted
  whatever the sidecars recorded. Both are now checked in (0, 1).
- `prep --nmax` stops the reader instead of truncating after it. The whole-VCF
  reader asked the chunk iterator for buffers no larger than the cap, then kept
  parsing into the next chunk before the cumulative count could trip, so a marker
  past the cap could still be validated -- and a marker past the cap with a second
  phase set aborted the run. The cap is now enforced inside the record loop with a
  kept-marker counter: nothing past it is parsed at all.

## 0.7.4 (candidate)

- A second `merge` no longer loses the fixed family (external review). 0.7.3
  inherited `ms --n-tests` from the shards, but merging a merged table took the
  family from that table's row count again: with a 5,000-test family, 7 rows gave
  7.1e-3 instead of 1e-5 and flipped one insignificant anchor. An input whose
  recorded `n_tests_bonf` exceeds its own row count, or whose `n_tests_source` is
  a fixed family, is now a fixed family: all inputs must agree on it and the
  result is labelled `inputs (fixed family)`. A summary that says `anchors
  scanned`/`anchors merged` with a larger family is refused as inconsistent.
  Batch-then-merge summaries keep their threshold.
- `report` verifies the table instead of trusting it. The table must match its
  summary's `anchors_sha256`, its row count must equal the summary's
  `n_anchors`, and `sig_bonf` must agree with `P` at the summary's threshold.
  Two tables with the same name in one run would overwrite each other's figures
  and are refused before anything is written (external review case: two
  `y.anchors.tsv`, one Manhattan and one QQ left; an edited P still plotted).
  `report_manifest.json` records the table SHA-256, threshold, anchor counts and
  the SHA-256 of both figures.
- `prep` no longer lets a dropped marker into the `PS` (phase set) check: a
  marker filtered for a missing call, multi-allelic, monomorphic or unphased
  skip used to record its phase sets first and made later valid markers look
  like a second phase set (external review case). Kept markers with two phase
  sets are still refused.
- `ms --dominance` does not write `q_DOM1`, the non-additivity call, `k`
  stability or the modes when it covers only some chromosomes of the anchor
  table: BH over a subset is not BH over the family (external review case:
  `P_DOM1 = 0.03` gave q = 0.03 alone and 0.06 in the full family, which flips
  the call). Such runs write `bh_scope: partial ...` and the per-locus
  statistics. New `hapdc dominance-merge OUT RUN...` recombines per-chromosome
  runs into the joint family: it requires the same anchor table (SHA-256),
  statistic, merge gap, bootstrap, seed and FDR, refuses overlapping
  chromosomes and an incomplete locus set, pools `pDOM1` at full precision from
  the runs' JSON and applies BH once.
- New columns `bh_n`, `bh_scope` in `<trait>.dominance.tsv`, and
  `raw_primary`, `bh_scope`, `bh_n`, `anchors_table_sha256`,
  `dominance_tsv_sha256`, `bad_loci` in `<trait>.dominance.json`.
- No change to `ms` M, P or the anchor-table layout; `core`, `scan`, `ms`,
  `modemax`, `nadda`, `kernels` and `report` are byte-identical to 0.7.3.

## 0.7.3 (candidate)

- `hapdc merge` keeps the genome-wide Bonferroni family of its shards. A shard
  scanned with `ms --chrom ... --n-tests N` records `n_tests_source: --n-tests`;
  0.7.2 ignored it and re-derived the family from the merged anchor count, which
  loosened the threshold (external review case: 5e-7 in the shard, 0.025
  after a default merge; test fixture: 1e-5 vs 0.0071). merge now inherits N (`n_tests_source: shards (ms --n-tests)`),
  refuses shards that record different N or that mix `--n-tests` with
  `anchors scanned`, and refuses an explicit `--n-tests` that contradicts N.
  Shard summaries without `--n-tests` keep the 0.7.2 behaviour.
- The merge summary now carries `lead_component_sig`, as the `ms` summary does.
- README: `lead_component = MODEMAX` is descriptive; the MODEMAX dictionary
  includes the additive direction, so the label alone does not establish a
  non-additive mode or that a SNP scan would miss the anchor.
- No change to `ms`, the M statistic, P or the anchor-table layout.

## 0.7.2 (candidate)

- `hapdc ms` reports which test carries each anchor. Seven columns are appended
  to the anchor table (the first thirteen are unchanged, and so are `P` and
  `sig_bonf`): `lead_component`, the smallest-p component of the lead unit
  (`SNP` for a single-marker lead unit, otherwise `A_joint`, `CELL_F`, `SACAT`,
  `NADD_F` or `MODEMAX`), and `P_SNP`, `P_A_joint`, `P_CELL_F`, `P_SACAT`,
  `P_NADD_F`, `P_MODEMAX`, the anchor p-value of each component alone (the same
  scale-weighted ACAT as M restricted to that component). These columns are
  descriptive: the minimum over components is not a valid p-value and is never
  thresholded. The summary counts significant anchors by `lead_component`
  (`lead_component_sig`).
- Tables of 0.7.1 have a different header and are refused by `merge`, `report`
  and `--dominance`; re-run `hapdc ms`.

## 0.7.1 (candidate)

- `hapdc ms` reports the M anchor statistic in `P` and its threshold call in
  `sig_bonf`. The companion summary identifies the statistic and records the
  table hash and analysis fingerprint.
- LRD follows up M loci using the threshold, table and analysis identity from
  the source scan. `merge` checks analysis fingerprints and accepts an explicit
  expected chromosome set. `report` reads M anchor tables with their summaries.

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
