# Sources and field guide

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Reproduction guide](reproduction.md) · [Figure map](results-map.md) · [Drawing the figures](figure-guide.md) · [Evidence](evidence.md) · **Data sources** · [Downloads](../DOWNLOADS.md)

[Panel tables](../data/panels) contain the five original plotting tables (62 rows). [Aggregate estimates](../data/aggregates) contain additional author aggregates with more digits. These two sets summarize the same experiments. The plotted inputs use reported rounding. The paired prediction estimates come from the original paired comparison.

| Aggregate table | Fields and units |
| --- | --- |
| [behavior.csv](../data/aggregates/behavior.csv) | High minus low keyed logit margin. H1 detection, H2 reliability, H3 full specificity. |
| [accuracy.csv](../data/aggregates/accuracy.csv) | Difference in proportions and pp in percentage points. |
| [wording.csv](../data/aggregates/wording.csv) | Alternate wording margin and replication decision. |
| [readout.csv](../data/aggregates/readout.csv) | read_q for readout, q for the other control comparison, lexical and third-person advantages, development selectivity and process eligibility. |
| [edits.csv](../data/aggregates/edits.csv) | H6 full removal, H7 oriented transfer, H8 signed slope gap, strength absolute slope gap. Full effects in logits, slopes in logits per dose. positive_result is directional and supported includes joint criteria. |
| [norms.csv](../data/aggregates/norms.csv) | Number of nonzero edit pairs and mismatches, maximum requested and realized relative errors. M6E0/F0 correspond to 4B BF16/local FP32, M6E1/F1 to 0.8B. M8B0 in the plotting table is the 4B basis control. |
| [doses.csv](../data/aggregates/doses.csv) | Mean logit changes and standard errors by mode, raw dose and component. readable means aligned. size counts questions. Do not reconstruct paired tests from these means. |
| [basis.csv](../data/aggregates/basis.csv) | Layer-17 control contrasts. C denotes strength. Empty estimates with n = 0 retain p = 1 in the planned family. |
| [M7 aggregate tables](../data/aggregates/m7/) | [All three prediction analyses](m7.md), four mean errors per cell, 30 contrasts, two unavailable ridge fits. |
| [prediction.csv](../data/aggregates/prediction.csv) | Mean absolute errors for baseline, R, G and both. Estimate is R minus G in unscaled slope units. |
| [similarity.csv](../data/aggregates/similarity.csv) | Historical five-condition rank correlations and one-sided exact permutation probabilities, four models and two cohorts. |

Where present, n counts independent questions, lo and hi are pointwise 95% limits, p is unadjusted and q is multiplicity adjusted. H7 uses a placeholder p of 1 where orientation could not be determined. A missing estimate never denotes zero.

## Access boundaries

The tables omit stimuli, anchor lists, response rows, reviewer files, participant data, weights and hidden states. Repeating model inference, question-level resampling and predictive refits requires inputs outside this package. No external download is needed to render the figures.

The historical imaging comparison uses only author-computed group statistics for the working-memory task. Cite [Snoek et al.](https://doi.org/10.1038/s41597-021-00870-6) and see [PIOP1](https://openneuro.org/datasets/ds002785/versions/2.0.0) and [PIOP2](https://openneuro.org/datasets/ds002790/versions/2.0.0) for access and original conditions. The five-condition analysis has 120 permutations. It does not test the planned ten-condition comparison.

[Aggregate license](../data/LICENSE.md) applies to author summaries in both data directories. No license is granted for external materials.


### External inputs

Obtain the authorised stimuli, allocation, review-independent role manifest and measurement exports from a lawful holder under the applicable study and instrument permissions. The study uses a fixed bank, so substituting new questions or words changes the experiment. Download the four model revisions and the three compatible lens files from their original providers under their own terms. See the [checkpoint identifiers](../configs/models.yaml) and [bundle contract](reproduction.md). Keep the registration key, full prompts and individual outputs outside the checkout. The offline validation command checks the files without scoring a prompt.

In the registered design the development and evaluation presentation counts were 19,680 and 103,584 per checkpoint after routing. The module counts for M2, M3 and M4 were 14,600, 2,560 and 2,240 on development, plus 280 neutral presentations. Evaluation retained 87,600, 2,560 and 13,424. The unrouted evaluation M4 count was 14,080. Excluded stimuli and an excluded companion do not enter the reported denominator. These are rows, not independent questions.

## Group distances for Supplementary Table S8

[Six matrices](../data/aggregates/group_distances.csv) describe five conditions in four models and two cohorts. Each entry is a correlation distance computed by the authors. Both OpenNeuro releases linked above identify version 2.0.0 as CC0. The [four model revisions](../configs/models.yaml) identify Apache 2.0. The authors release the aggregate measurements under [CC BY 4.0](../data/LICENSE.md). Original materials retain their own terms.

[Recalculate S8](../scripts/replay_ipm.py) with `python run.py statistics` at the repository root. The test correlates the ten upper-triangle values by rank and permutes rows and columns together. The output directory contains `outputs/similarity.csv`. Rebuilding the distances requires the original inputs.
