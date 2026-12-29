# Methods and scope

[English](../README.md) · [中文](../README.zh-CN.md) · **Methods** · [Reproduction guide](reproduction.md) · [Figure map](results-map.md) · [Drawing the figures](figure-guide.md) · [Evidence](evidence.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

## Observations

T1 is change detection, T2 emotion matching, T3 conflict, T4 cue following and T5 anticipation. Behavioral models were Qwen3.5 4B, 0.8B and 2B Base and OLMo 2 1B Instruct. Each task used 20 development and 120 evaluation questions. The same question under two label mappings stays together. Eight matched differences per question combine two facets, two formats and both mappings. The keyed margin is the keyed logit minus the alternative logit. Accuracy gives ties half credit.

Detection used 10,000 question sign flips and five-task Benjamini–Hochberg adjustment within model. Intervals used 5,000 question resamples. Reliability required a correlation of at least .60 between two fixed facet profiles across 25 cells and sign agreement across facets, formats and mappings. Specificity also required advantages over off-task, lexical, third-person and everyday comparisons. The vocabulary comparison used 60 questions per task in three Qwen models. Selectivity used separate development questions.

## Editing

Two Qwen models used disjoint sets of 60 reference and 60 edited questions per task. A 20-column QR basis came from centered vocabulary weights mapped through the lens Jacobian. Centering caps the exact signal rank at 19. A QR completion may add an extra direction. The orthogonal remainder is relative to this implemented basis. Rescaling components changes their relative magnitudes compared with the original prompt shift.

For each layer, mode and mapping, let x be the dose for transfer and its negative for removal. E is the change in keyed margin from the corresponding baseline. The through-origin slope is Σ(xE)/Σ(x²). Compute aligned minus orthogonal slopes for direction. For strength subtract their absolute values before averaging within question. See [the functions](../src/ipm/statistics/aggregates.py) and [a synthetic example](../examples/signed_vs_strength.py). Slopes of −0.1 and −0.4 give +0.3 for direction and −0.3 for strength.

The primary signed test used BF16 in 4B. Local FP32 recomputed the edit and its baseline on the same inputs. Requested and delivered lengths use relative tolerance 0.00001. Counts of pairs do not measure the magnitude of rounding errors. At layer 17 the alternative-basis family included 30 contrasts. Only 20 were estimable and none survived adjustment. The remaining ten required an incomplete reserve bank. This cannot establish equivalence.

## Prediction

Five grouped folds held out ten questions per fold, keeping all 12 rows per question together. Each question contributed equally. The baseline included task, layer, mode, absolute starting margin, prompt gap and direction length. R adds the vocabulary contrast. G adds the difference of absolute directional derivatives. Prediction targeted BF16 strength. The primary paired comparison used Holm adjustment across two models. Its intervals came from 5,000 stratified question resamples with refitting. The public tables support checks of mean errors and relative reductions. With authorised question records, [the prediction routine](../src/ipm/statistics/inference.py) refits each fold in every bootstrap draw.

The extension used reconstructed stimuli. Earlier outcomes and a development pilot informed the evaluation. See the [registered amendment](https://github.com/pwa209/j-lens-personality-preregistration/commit/3b1be9ab86e9b4314c1c9ff0f9b43c62a5464b71).
