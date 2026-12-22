# hapdc

Multi-scale haplotype and diplotype scan for genome-wide association.

Current release: **0.7.14** ([releases](https://github.com/YancyYang02/hapdc/releases)).
The version numbers quoted below mark when a behaviour changed, not what to
install.

Identifier alignment and implementation details are documented in
[REPRODUCTION_DETAILS.md](REPRODUCTION_DETAILS.md).

`hapdc` tests the joint effect of the haplotype and diplotype configuration of
a genomic region on a quantitative or binary trait, in a linear mixed model
that accounts for population structure through a genomic relationship matrix.
Each anchor region is tested at seven scales at once -- single markers,
sliding windows of 2 to 16 markers, LD blocks and the whole anchor -- and the
per-scale evidence is combined into the M association p-value for each
anchor. The default genome-wide threshold uses Bonferroni correction over
anchors. The latent rank-one dominance (LRD) model characterises detected loci.

## Install

```bash
git clone https://github.com/YancyYang02/hapdc.git
cd hapdc
pip install -e .
hapdc --help
```

Requires Python 3.9 or newer, numpy, scipy and threadpoolctl. No compiler,
no external binary, no R.

## Quick start

```bash
# 1. intersect a phased VCF, a GRM and a phenotype table
hapdc prep genotypes.vcf.gz auto pheno.txt out/prep

# 2. M association scan of trait column 0
hapdc ms out/prep out/ms0 0 --transform int

# 3. LRD follow-up. Replace trait with the name in the phenotype header.
hapdc ms out/prep out/lrd0 0 --transform int \
  --dominance out/ms0/trait.anchors.tsv
```

`prep` accepts only fully phased biallelic diploid markers. A marker that is
dropped (missing call, multi-allelic, monomorphic, or unphased with
`--skip-unphased`) does not enter the `PS` check: only the kept markers must
agree on one phase set per sample and chromosome (0.7.4). A marker that is
kept and carries a second phase set for a sample is still refused, because
hapdc joins haplotypes across the whole chromosome.

`prep` writes the haplotype arrays, the relationship matrix and the phenotype
matrix into one directory. `ms` reads that directory and writes, for the trait
named in the phenotype header, `<trait>.anchors.tsv` and
`<trait>.summary.json`. `--jobs N` scans N chromosomes in parallel and returns
the same result as `--jobs 1` (parallel mode uses `fork`, so Linux or macOS).
For a single large chromosome on **Linux**, use chromosome-local workers:
`hapdc ms prep ms_chr22 0 --chrom 22 --jobs 1 --threads 1 --anchor-jobs 4 --chunk 128`.
Available workers are capped by the number of anchor batches and the available
CPUs (including CPU affinity and Slurm limits); the actual count is logged.
`--anchor-jobs` defaults to one, requires `--jobs 1` and one BLAS thread, and
does not parallelize `prep`, LRD (`--dominance`), or permutation scans. Workers
inherit the complete chromosome and return the original batch results in
anchor order; thresholds and reported statistics are unchanged. Worker
caches can increase memory use. Use the same `--chunk` in timed serial and
parallel runs, and tune it rather than assuming a speedup.
`--chrom 1,2` restricts the scan; `1` and `chr1` name the same chromosome, and
a name not present in the data stops the run.

`prep` checks all inputs before it writes anything and writes `meta.json` last,
with the checksum of every file in the directory; a `prep` that fails leaves an
existing directory unchanged. `ms` refuses a prep directory whose files do not
match `meta.json`. A `prep` in which no phenotype sample matches a VCF sample
stops with exit code 1. Prep directories from hapdc 0.7.8 or earlier are read
with a warning; rebuild them with `prep` into a new directory if a `prep` into
the same directory ever failed (see `CHANGELOG.md`, 0.7.9).

Writing a new `prep` into a directory that a running `ms` is reading is safe
from 0.7.11, but writing to a new directory is still the simpler practice. `ms`
hashes and loads each prep file from one open handle, so a scan uses exactly
the files it checked; for a directory written by hapdc 0.7.8 or earlier (no
checksums in `meta.json`) it also requires every file to be unchanged when
loading ends, and stops otherwise. `prep` takes a lock (`.prep.lock`) so two
preps cannot write one directory at once, and puts the previous files back if
it cannot replace them all. If putting them back also fails, `prep` keeps them
in a `.prep-backup-*` subdirectory, names it in the error and removes
`meta.json`, so `ms` refuses the directory until the files are moved back. If
a killed `prep` leaves `.prep.lock` behind, delete it once no `prep` is
running.

Exit codes: 0 completed; 1 input error (for example a repeated or ambiguous
sample identifier); 2 the trait could not be analysed (constant phenotype, too
few samples, a non-finite statistic). On exit code 2 `ms` writes
`<trait>.summary.json` with `"status": "FAILED"`, a `reason` and `n_sig`
null, and no anchor table; a completed run has `"status": "completed"`.

## Output

`<trait>.anchors.tsv`, one row per anchor:

| column | meaning |
| --- | --- |
| `chrom`, `start_bp`, `end_bp`, `n_markers` | anchor position and size |
| `P` | anchor p-value (statistic M, combined over the seven scales), written with 17 significant digits so that it reads back as the same double |
| `lead_scale`, `lead_unit_start`, `lead_unit_end` | scale and position of the unit with the smallest p-value |
| `P_nonadditive` | scale-weighted ACAT of the `NADD_F` p-values in the anchor: departure from additivity *of the grouped haplotype classes* (after rare-haplotype reassignment), not a test against every additive SNP model (see "What is tested") |
| `sig_bonf` | 1 if M is below the Bonferroni threshold recorded in the companion summary |
| `first_marker`, `last_marker` | zero-based prep marker indices for the anchor |
| `testable` | 1 if at least one unit gives a defined test |
| `lead_component` | the test that gives the lead unit its p-value: `SNP` (single-marker lead unit), `A_joint` (haplotype-additive), `CELL_F` (diplotype cells), `SACAT` (single markers of the unit combined), `NADD_F` (departure from haplotype additivity) or `MODEMAX` (best of the prespecified modes of inheritance). The label is descriptive: the `MODEMAX` dictionary contains the additive direction as well as recessive, heterozygote and carrier directions, so `MODEMAX` does not by itself show dominance, recessiveness or that a single-marker scan would miss the anchor; use `--dominance` and an explicit SNP comparison for such claims |
| `P_SNP`, `P_A_joint`, `P_CELL_F`, `P_SACAT`, `P_NADD_F`, `P_MODEMAX` | anchor p-value of each component alone: the scale-weighted ACAT of M restricted to that component (`P_SNP`: the single-marker scale). Each is a valid p-value by itself; the smallest of them is not, so they describe a significant anchor and are never used to call one |

`<trait>.summary.json` records the sample size, number of anchors, Bonferroni
threshold, number of significant anchors, the genomic-control lambda of the
anchor p-values, the phenotype transform actually applied, the covariates used
and any covariates dropped by the rank check (with the reason), every option,
the statistic identifier `M`, a file hash and an analysis fingerprint,
and a provenance block (hapdc, Python, NumPy and SciPy versions, the command
line, and for every input file its absolute path, size, MD5 and SHA-256; inputs
are keyed by absolute path plus MD5, so files with the same name in different
directories are all recorded). `hapdc merge` also lists, per input table, the
trait, sample size, transform, covariates, hapdc version and key options read
from the table's own `summary.json`.

`hapdc merge PREFIX TABLE...` combines per-chromosome tables and recomputes the
Bonferroni threshold over all anchors. If the shards were scanned with
`ms --n-tests N` (a genome-wide family), merge keeps that N instead of the
merged anchor count; shards with different N, or a mixture of shards with and
without `--n-tests`, are refused, and an explicit `merge --n-tests` must equal N
(0.7.3). A later merge of such a merged table keeps the family too: an input
whose recorded `n_tests_bonf` exceeds its own row count (or whose
`n_tests_source` is a fixed family) is a fixed family, every input must then
agree on it, and the result is labelled `inputs (fixed family)`; a summary that
says `anchors scanned`/`anchors merged` but records a larger family is refused
as inconsistent (0.7.4). The output is `PREFIX.anchors.tsv` and
`PREFIX.summary.json`; if the name already ends in `.tsv` (for example
`all.tsv` or `all.anchors.tsv`) the table is written there and the summary
next to it with the `.tsv` or `.anchors.tsv` suffix replaced by
`.summary.json`. Each shard needs a completed M summary with the table hash
and matching analysis fingerprint. Use `--expect-chroms` to check the exact
chromosome set. The summary of each input table is looked up with the same
naming rule (`a.anchors.tsv`, `a.tsv` and `a` all use `a.summary.json`;
`a.b.tsv` uses `a.b.summary.json`).

`hapdc report TABLE... --out FIGURES` draws Manhattan and QQ SVGs from the
anchor tables produced by `ms` or `merge` and reads the Bonferroni threshold
from each companion summary. The QQ plot uses testable anchors. Since 0.7.4 a
figure is only drawn from a table that passes the same checks as `merge` and
`--dominance`: the table must match its summary's `anchors_sha256`, its row
count must equal the summary's `n_anchors`, and its `sig_bonf` column must
agree with `P` at the summary's threshold. Figures are named after the table,
so two tables with the same name in one run would overwrite each other's
figures and are refused. `FIGURES/report_manifest.json` records, per table, the
absolute paths, the table's SHA-256, the number of anchors and significant
anchors, the threshold and the SHA-256 of both written figures.

### Reading lambda_gc

The lambda of anchor p-values is printed and stored as a description of the
scan, not as a calibration test. Under the null it is below 1, because the
Cauchy combination is conservative away from the tail, and how far below 1
depends on the reference panel, marker density, anchor count and phenotype
transform; a low lambda neither shows nor rules out a miscalibrated tail. No
generic reference range is built in. If you have a condition-matched null range
(lambda over null phenotypes scanned with the same panel and options), pass it
as `--lambda-ref LO,HI` and the scan reports whether the observed value lies in
it; this never changes the threshold. Use a design-matched null simulation
or permutation study to evaluate the scan-level error rate.

## Inputs

* **Genotypes** -- a phased, biallelic VCF (`0|1`). A marker is dropped, and
  counted under its reason in the `prep` log and `meta.json`, if any sample has
  a missing call, a haploid call, or an allele index other than 0/1 (split
  multi-allelic sites with `bcftools norm -m-` first), or if it does not vary.
  An unphased heterozygote (`0/1`, `1/0`) stops `prep` with exit code 1 and
  names the marker and sample, because its haplotypes are unknown; phase the
  VCF before `prep`, or pass `--skip-unphased` to drop every such marker (counted under
  `unphased`; `meta.json` records `unphased_policy`). Unphased homozygotes
  (`0/0`, `1/1`) are unambiguous and are accepted. Genotypes are read as 0/1 haplotypes, two rows per individual.
* **Relationship matrix** -- either a GCTA `.grm` prefix, or `auto` to compute
  a VanRaden GRM from the VCF itself (`--grm-thin` markers are used).
* **Sample identifiers** -- samples are matched by IID. Every identifier must
  occur once in the VCF header, in the GRM `.grm.id` file (as an FID, IID pair),
  in the phenotype table and in the covariate table; a repeated identifier stops
  `prep` or `ms` with exit code 1 and names it. If a GRM uses the same IID under
  different FIDs, name the VCF samples `FID_IID` and give the phenotype and
  covariate tables a `FID IID` header; samples are then matched on the composite
  key. Without that, the run stops rather than guess. The `.grm.bin` size must
  equal n(n+1)/2 values.
* **Phenotypes** -- a table whose first column is the individual ID (or FID,
  IID with a `FID IID` header) and whose remaining columns are traits, one
  column per trait, missing values coded `-9` by default (`--miss`). Numeric
  covariates, for example leading principal components or batch indicators, go
  in a separate file passed to `hapdc ms --covar`, one header line, IID (or FID,
  IID) followed by numeric columns. The intercept is
  always added; do not include a column of ones. For a categorical covariate
  with L levels supply L - 1 indicator columns.
* **Covariate rank check** -- before the variance components are fitted, the
  design [intercept, covariates] is checked on the samples actually analysed
  (after removing samples with a missing phenotype or covariate). Columns are
  examined in file order after each is centred and divided by its standard
  deviation, so adding a constant to a covariate or changing its units changes
  neither the rank decision nor any p-value. A column that is constant,
  duplicates an earlier column up to location and scale, or is a linear
  combination of the intercept and earlier columns (residual norm at most
  max(1e-8, 64 eps max|x| / sd) on unit-norm columns, the second term being the
  precision of a column stored with a large offset) is dropped and logged
  (`--covar-rank drop`, default) or stops the run with the offending column
  names (`--covar-rank error`). Dropped columns, and the mean and standard
  deviation used for each kept column (`covariate_transform`), are listed in
  `summary.json`. A covariate that is nearly, but not exactly, collinear is
  kept; the REML fit and the fixed-effect projection use the standardised
  design with an orthogonal (QR) decomposition. A phenotype with no variation,
  or with no residual degrees of freedom after the fixed effects, is refused
  (exit code 2).

## What is tested

Markers are grouped into LD blocks, and consecutive blocks are merged into
anchors of at least `--anchor-min` markers (default 16). Blocks are never cut
and anchors never cross a chromosome boundary. Inside each anchor seven scales
are tested:

| scale | units |
| --- | --- |
| SNP | single markers |
| W2, W4, W8, W16 | sliding windows of 2, 4, 8 and 16 markers, 50% overlap |
| LD | the LD blocks inside the anchor |
| ANCHOR | the anchor itself |

Inside one unit the haplotypes present above `--minf` are retained; rarer
haplotypes are reassigned to the nearest retained haplotype by Hamming
distance (the more frequent one when several are equally near). Individuals are
grouped into diplotype cells; individuals in cells below `--minc` are moved to
the most frequent retained cell sharing one of their haplotypes (else to the
most frequent retained cell). Exact ties (equal distance and equal frequency,
or equally frequent target cells) are not broken by allele coding but shared
equally: a haplotype copy tied between t classes adds 1/t to each class dosage,
and an individual tied between t target cells has membership 1/t in each. Each
individual's class dosages therefore sum to 2 and its cell memberships to 1,
but with ties they are fractional rather than one class pair and one cell.
Without ties the design is 0/1. The results do not change when the alleles of
any marker are recoded, the signs of GRM eigenvectors are flipped, or the
samples are reordered. A unit or marker that admits no test (for example a
monomorphic marker, or one explained by the covariates) is left out of the
combination; this is decided from the genotypes and covariates alone, so a
phenotype gets the same p-value whether it is scanned alone or together with
other traits. Five components are computed per unit from the same mixed-model
fit (variance ratio estimated once per trait by REML under the null model):

* `A_joint` -- joint F test of the haplotype-class dosages against the null
  model (intercept and covariates);
* `CELL_F` -- joint F test of the diplotype-cell memberships against the null
  model (dominance, overdominance, recessive and compound-heterozygous effects);
* `SACAT` -- Cauchy combination of the single-marker additive t tests in the unit;
* `NADD_F` -- F test of the diplotype cells conditional on the haplotype-class
  dosages: departure from additivity of the grouped haplotype classes. A small
  `NADD_F` does not by itself exclude an additive effect of a marker that the
  grouping merges or splits; the scan can also compute `NADD_FS`, which
  conditions on the class dosages and on every single-marker dosage of the unit;
* `MODEMAX` -- largest absolute t-statistic over prespecified inheritance
  directions, with a Hunter–Worsley union-bound p-value.

Degrees of freedom are the actual rank differences of the nested designs, from a
column-pivoted QR with relative tolerance 1e-8: for `A_joint` the numerator df
is rank([X0, dosages]) - rank(X0), where X0 is the null design, and similarly
for `CELL_F` and `NADD_F`; the denominator df is n - rank of the larger design.
With nk retained classes and no further dependency `A_joint` has nk - 1 df, but
that is not assumed.

The M unit p-value is the equal-weight ACAT of its defined components. The anchor p-value is
the ACAT of all unit p-values, with every scale given total weight 1 split
equally among its units, so that no scale dominates because it has many
units. Every anchor contributes exactly one p-value, which is what the
Bonferroni correction below counts.

### MODEMAX directions

`MODEMAX` is the largest |t| over a prespecified dictionary of
one-degree-of-freedom mode-of-inheritance directions (additive, recessive,
heterozygote and carrier indicators of each retained haplotype, and recessive
action of pairs of haplotypes). Its p-value is the Hunter-Worsley union bound,
which is never below the exact p-value, so the test is valid under any
dependence among the directions.

## Mode of inheritance of detected loci (`--dominance`)

```bash
hapdc ms out/prep out/ms0 0 --transform int
hapdc ms out/prep out/lrd0 0 --transform int \
  --dominance out/ms0/trait.anchors.tsv
```

Use the same prep, phenotype, covariates and scan options as in the source
analysis. The LRD command verifies the source table hash and analysis
fingerprint. Its locus list comes from significant M anchors under the
source summary's threshold. Nearby anchors are joined with `--dominance-gap`
(default 1 Mb), and the smallest M p-value in each locus is reproduced at
its lead anchor. Loci that fail reproduction are excluded from inference.
With `--chrom`, only loci on the listed chromosomes are analysed; the summary
records `n_loci` (loci of this run), `n_loci_in_table` and the chromosomes not run.

At the lead anchor, the haplotype unit with the smallest additive p-value
(`pA`; this choice uses only the additive fit) is examined with the latent
rank-one dominance (LRD) model:

* Theory. A single untyped biallelic causal variant carried by a subset of the
  haplotype classes, with additive value `a` and dominance deviation `d`,
  produces diplotype dominance deviations that are all proportional to the
  product of the additive haplotype effects:
  `delta_ij = theta * alpha_i * alpha_j`, with `theta = -2 d / alpha*^2`. The
  carrier set does not need to be known.
* `pDOM1`: one-degree-of-freedom F test of the column
  `alpha_hat[h1] * alpha_hat[h2]` added to the additive haplotype model (the
  Tukey non-additivity test applied to the two haplotypes of a diploid). It
  uses the same kinship, covariates and phenotype transform as the scan.
* `theta`, `astar`, `P`: the fitted coefficient, the additive effect and the
  carrier frequency of the best frequency-weighted two-group split of
  `alpha_hat`. From these, `d = -theta * astar^2 / 2`, `a = astar - d (1 - 2P)`
  and `k = d / |a|`. The higher-mean group of the split need not carry the
  trait-increasing allele (under strong over- or under-dominance it does not);
  when the derived `a` is negative the labels are swapped (`a -> -a`,
  `P -> 1 - P`, `d` unchanged), so `k` and `P` refer to the trait-increasing
  allele. `k` is undefined only when `a = 0`.
* `k_lo`, `k_hi`: 2.5% and 97.5% percentiles of `k` over `--dominance-boot`
  residual bootstrap replicates (default 500). Residuals are resampled by
  individual in symmetric whitened coordinates, so the interval does not depend
  on the signs or rotation of the kinship eigenvectors. Each unit has its own
  generator seeded by `--seed`, the unit coordinates and the phenotype, so the
  result does not depend on the order of loci; a unit that is both the primary
  and the ANCHOR unit is bootstrapped once (`anchor_same_unit_as_primary`).
* `k_plug` is `d/|a|` from regressing on the recoded two-group genotype
  (descriptive). It is NaN, with `k_plug_reason`, unless each recoded genotype
  class (`n_hom_A`, `n_het`, `n_hom_B`) has an expected count of at least 5 and
  the recoded columns are identifiable beyond the covariates.
* Diplotype product columns are built per haplotype copy. A rare haplotype
  copy whose nearest retained classes are exactly tied is shared between them
  (see the haplotype design); the product columns are then its expected
  diplotype indicators (`nfrac_copies` counts such copies).
* LRD is defined only when every additive haplotype contrast of the unit is
  identifiable beyond the covariates (`dfa = nk - 1`). Otherwise `lrd_testable`
  is 0, `lrd_reason` gives the reason, and inferential results for that
  unit are unavailable.

`k` is the dominance ratio of the best two-group haplotype partition, not of
the causal variant. Under incomplete tagging it is biased, and the bias can go
in either direction: it is NOT a bound on the causal `k` (for example, marker
classes at frequency 0.8 and 0.2 that carry the causal allele with probability
0.4 and 1.0, and a causal `k = 2`, give an expected `k` of 6).

Non-additivity is called (`nonadditive = 1`) when the Benjamini-Hochberg
q-value of `pDOM1`, taken over the reproduced and testable loci of the run, is
at most `--dominance-fdr` (default 0.05). The categories of `k` are:

| k | label |
| --- | --- |
| below -1.25 | under-dominance-like |
| -1.25 to below -0.5 | recessive-like |
| -0.5 to 0.5 | partial/intermediate |
| above 0.5 to 1.25 | dominant-like |
| above 1.25 | over-dominance-like |

For a called locus:

* `k_stable` is 1 when a bootstrap was run, at least 50% of replicates are
  finite and at most 20% have |k| > 5. Without a bootstrap (`--dominance-boot 0`)
  `k` is never stable.
* `k_direction` (stable calls only): `k>0` if `k_lo > 0`, `k<0` if `k_hi < 0`,
  otherwise `interval includes 0`.
* `mode_point_estimate`: the category of the point estimate `k` (stable calls
  only). It is a point-estimate label and should be described as such.
* `mode_resolved`: the category only if `k` is stable, the whole 95% interval
  lies inside one category and the two-group split is chosen in at least 90%
  of bootstrap replicates (`split_boot_agree`); otherwise
  `unresolved: <reason>`. The split itself is reported as
  `split_high_haplotypes` (allele strings of the high group), with the
  retained classes, their frequencies, and the relative margin over the
  runner-up split (`split_gap_rel`).

The ANCHOR-scale unit is reported in the `anchor_*` columns as a sensitivity
result.

Output: `<trait>.dominance.tsv`, one row per locus, with columns `locus`,
`chrom`, `start`, `end`, `n_anchors`, `lead_start`, `lead_end`, `lead_p`,
`lead_p_recomputed`, `reproduced`, the unit (`scale`, `unit_start`,
`unit_end`, `nk`, `dfa`), the statistics above, `q_DOM1`, `nonadditive`,
`k_stable`, `k_direction`, `mode_point_estimate`, `mode_resolved`, the split
columns and the `anchor_*` columns, plus `bh_n` and `bh_scope`. `q_DOM1` is a
Benjamini-Hochberg q-value whose family is the testable loci of the run, so it
is only comparable across runs when every run has the whole family.

A run that covers only some chromosomes of the anchor table (`--chrom`) has a
partial family: it writes the per-locus LRD statistics but no `q_DOM1`, no
`nonadditive` call, no stability and no modes, and `bh_scope` says so. Combine
such runs with

```bash
hapdc dominance-merge out/lrd_all out/lrd_chr*.dominance.tsv
```

which requires the runs to share the anchor table (SHA-256), statistic, merge
gap, bootstrap count, seed and FDR level, refuses overlapping chromosomes and
an incomplete set of loci, pools the raw `pDOM1` at full precision from the
runs' JSON and applies BH once over all loci of the anchor table. The output
`OUT.dominance.tsv` is laid out as a single-run file. Do not concatenate
per-chromosome `.dominance.tsv` files: the q-values of a subset are smaller
than those of the full family. Each reproduced row is checked against its
sidecar's full-precision `pDOM1` and `lrd_testable` before it is ranked, so a
sidecar edited away from its table stops the merge instead of producing a row
whose P, q and non-additivity call disagree; an output path that coincides with
one of the inputs is refused, and the FDR level must lie in (0, 1).

`<trait>.dominance.json` records the counts, the label rule, the BH scope, the
raw primary LRD keys of every reproduced locus (so that `dominance-merge` can
recompute the family), the SHA-256 of the table and the provenance of the
anchor table.

## Thresholds

The default is Bonferroni over the number of anchors. For a genome-wide
empirical threshold, permute the phenotype, rescan, and take the 5% quantile of
the per-permutation minimum anchor p-value.

`merge` takes the family size and the level from its inputs, so a chained merge
keeps the threshold it was given; `--alpha` overrides the inherited level (with a
note) and `--n-tests` must equal the recorded family. Passing neither is the
plain case: the family is the number of merged anchors and the level is 0.05.

## Options worth knowing

| option | meaning |
| --- | --- |
| `--transform {int,none}` | rank-based inverse normal transform of the phenotype; on by default, skipped for binary traits |
| `--anchor-min` | minimum markers per anchor; controls the anchor count and thus the correction |
| `--ld-dmin`, `--ld-maxspan` | LD block definition (D-prime cut, maximum span in bp) |
| `--minf`, `--minc` | haplotype frequency and diplotype cell size floors |
| `--kernel-power {1,auto}` | `1` (default) is the standard GRM; `auto` selects a spectral power of the GRM by REML and is a sensitivity analysis, not a default |

## Self-test

```bash
hapdc selftest
```

Runs the same path as `hapdc ms` (LD blocks, anchors, the combined statistic M)
on founder haplotypes with a known architecture and checks that (1) an additive
and (2) a diplotype-specific effect are each detected at the causal anchor
below the Bonferroni level; (3) over 200 null phenotypes the family-wise rate at
that level is at most 0.10 (expected 0.05); (4) a phenotype gets the same
p-values scanned alone or in a batch; (5) recoding the alleles of every marker
and (6) reordering the samples leave every anchor p-value unchanged. It exits
non-zero if any check fails. Takes about ten seconds. The test suite in `tests/`
covers the remaining code paths (`pytest tests`).

## Example

```bash
cd examples
bash run_example.sh
```

`make_toy.py` writes a deterministic toy panel (400 individuals, two
chromosomes of 300 phased markers) with one planted recessive haplotype effect
on chromosome 1 (`toy/truth.txt`); the script then runs `prep` and `ms` and
prints the top anchors.

## Citation

If you use hapdc, please cite the accompanying paper (in preparation; see
`CITATION.cff`).

## License

MIT. See `LICENSE`.
