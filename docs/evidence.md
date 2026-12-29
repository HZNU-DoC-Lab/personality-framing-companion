# Results and reproduction limits

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Reproduction guide](reproduction.md) · [Figure map](results-map.md) · [Drawing the figures](figure-guide.md) · **Evidence** · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

The manuscript *Do vocabulary readouts identify effective interventions in language models? Evidence from personality framing* reports effects of the framing manipulation, tests of intervention direction and a prediction comparison. These are separate outcomes. The following checks use the reconstructed study materials. The five-condition imaging results belong to an earlier, exploratory analysis.

## Results from the distributed files

Run `python run.py statistics --out build/statistics` with [the public dependencies](../requirements.txt). The [calculation](../src/ipm/statistics/public.py) writes eight tables. Each comparison below starts from an aggregate measurement or an existing unadjusted probability. The public CSVs do not contain independent question rows.

| Output | Calculation | Check against the reference |
| --- | --- | --- |
| behavior.csv and accuracy.csv | Five target tests per model, detection combined with the reliability flag, accuracy difference × 100 | Five detections in 20 cells. Two also met reliability. None met specificity. |
| readout.csv | Combine adjusted readout, semantic controls and development selectivity | Two readout effects, four selective cells, no eligible cell |
| edits.csv and joint.csv | Adjust signed, absolute, removal and oriented-transfer families separately. Joint evidence requires reliability, the larger of the two raw probabilities and a positive signed estimate. | No positive signed advantage passed for the primary 4B BF16 contrast. |
| precision.csv | Pair the same model, task and endpoint across implementations | The strength contrast was negative in all ten model–task cells in both implementations. An unavailable sign has no paired decision. |
| basis.csv | Recompute BH across all 30 planned alternatives, retaining ten missing estimates with unit probability | No adjusted result among the 20 estimable comparisons |
| prediction.csv | Subtract gradient error from readout error. Divide by readout error for a relative reduction. Apply Holm across the two primary tests. | 22.72% for 4B and 45.98% for 0.8B. The outcome is intervention strength on held-out questions. |

### Full prediction audit

The [M7 audit](m7.md) uses six aggregate rows and all 30 contrast estimates. In the 4B endpoint sensitivity analysis, the adjusted p value was 0.07878. The primary results in Figure 4 are unchanged.

### Manuscript tables

Use [the figure map](results-map.md) for the image inputs and [the reproduction guide](reproduction.md) for the commands below. S numbers follow the manuscript cross-references. The map identifies numerical counterparts and does not typeset the authors’ tables.

| Location | Data and implementation | Command and output |
| --- | --- | --- |
| Table 1 | [Task and prompt construction](../src/ipm/experiments/materials.py) and [keyed scoring](../src/ipm/statistics/inference.py) | `python run.py check-inputs --inputs ../authorised-study` verifies the bank and reports counts. Item wording is omitted. |
| Table 2 | [Allocation](../src/ipm/experiments/eligibility.py), [stage graph](../src/ipm/workflow.py) and [model versions](../configs/models.yaml) | `python run.py plan` lists stages. The input check validates the separate splits. |
| S1 | [Behavior](../data/aggregates/behavior.csv), [accuracy](../data/aggregates/accuracy.csv), [wording](../data/aggregates/wording.csv) | Public statistics and refitted M234/H1, H3, accuracy and wording |
| S2 | [Readout](../data/aggregates/readout.csv) and [derivative tests](../src/ipm/statistics/estimates.py) | Public eligibility checks. Refit M5L/H4 and M5G/H5 from authorised measurements. |
| S3–S4 | [Slopes](../data/aggregates/edits.csv), [doses](../data/aggregates/doses.csv), [length checks](../data/aggregates/norms.csv) | Public statistics plus refitted M6E and M6F tests, joint and precision tables |
| S5 | [Basis comparisons](../data/aggregates/basis.csv) | Public statistics plus M8B0 tests from authorised records |
| S6 | [Prediction](../data/aggregates/prediction.csv) and [grouped regression](../src/ipm/statistics/inference.py) | Public errors and Holm results. Refit M7 for per-question losses and intervals. |
| S7 | [Model and lens identifiers](../configs/models.yaml) | Match revisions and checksums with the authorised bundle using check-inputs. |
| S8 | [Group distances](../data/aggregates/group_distances.csv) · [Estimates](../data/aggregates/similarity.csv) · [Exact test](../src/ipm/statistics/similarity.py) | From the repository root, `python run.py statistics` enumerates all 120 permutations for each of eight comparisons. |

## Interpreting a replication

The registered question was the resampling unit. The 60 reference questions per task had indices 21–80. Edits used 1–20 and 81–120. Prediction used 1–10, with both mappings, three layers and two modes in one fold. The integer question suffix modulo five determines the fold. Each of the 25 task-by-fold strata contains two parents. Scaling and regression use training rows only. The standard inference seed was 20261219. For random basis controls, the generator seed uses the first 15 hexadecimal digits of the digest of the authorised registration key and control index.

The [tests](../tests) exercise individual calculations, including failure cases. A complete public archive check compares every distributed file to the release manifest. Individual figure and statistical commands check only the source tables and artwork used in that calculation. Rebuilt tables can differ at the plotted rounding precision. Treat M8B0 in [the length audit](../data/panels/norms.csv) as a reported count of 73 out of 16,800. Public inputs cannot recover that count independently. With the original dose records the [audit](../src/ipm/statistics/audit.py) counts delivered pairs.

The original measurement records support a separate numerical replay. We checked paired scores, eligibility, precision, basis tests, held-out prediction and the historical comparison against the archived analyses. Recalculation from recorded measurements does not regenerate model activations. The two ridge-based sensitivity analyses lacked valid axes throughout the required design and therefore have no joint estimates. The proposed ten-condition imaging test remains unestimated.
