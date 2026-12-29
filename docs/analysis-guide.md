# Study details and original commands

[Home](../README.md) · [Runtime paths](runtime.md)

Run the original commands below in the directory created by `python run.py prepare --out outputs/native`. The links open the corresponding files in this release.

## Main findings

**Reading Figure 3** · Panel A shows how we decomposed the change in activity. Panels B and D compare signed slopes. Panels C and E compare their absolute magnitudes. Both comparisons subtract the orthogonal value from the aligned value. For change detection in the 0.8B model, the difference was +0.00260 in D and −0.00344 in E. The aligned slope was higher, but the orthogonal edit changed the score more.

[![Figure 3. Signed and absolute slope contrasts in two Qwen models](../figures/main/Figure_3.png)](../figures/main/Figure_3.svg)

For each task, we used 60 questions to define the intervention directions and a separate set of 60 to test them. We measured how quickly the score of the correct answer relative to the alternative changed with the intervention dose. The example above uses BF16. When we recomputed each edit and its baseline locally in FP32, the strength difference remained negative in all ten model–task combinations.

[Editable SVG](../figures/main/Figure_3.svg) · [Plotting data](../data/panels/interventions.csv) · [Full estimates](../data/aggregates/edits.csv) · [Worked example](../examples/signed_vs_strength.py)

| Research question | Comparison | Findings and scope |
| --- | --- | --- |
| Did personality prompts change answers? | [Figure 1](../figures/main/Figure_1.png) compares scores for the same question under two prompts and tests whether the differences were reliable. | We detected differences in 5 of 20 comparisons. Two also met the reliability criterion. None passed all controls for personality specificity. |
| Were the readouts selective? | [Figure 2](../figures/main/Figure_2.png) tests vocabulary readouts in three Qwen models and assesses selectivity on separate development questions. | Two of 15 comparisons passed the readout test. Neither passed the selectivity test. |
| Which component changed scores more? | [Figure 3](../figures/main/Figure_3.png) compares signed slopes and their absolute magnitudes separately. | The primary signed test in 4B found no advantage for the aligned component. Absolute slopes were larger for the orthogonal component in both models. |
| Could we predict the strength difference on new questions? | [Figure 4](../figures/main/Figure_4.png) adds either a vocabulary readout or a directional gradient to the same baseline and compares errors in five folds grouped by question. | Switching from the readout to the gradient reduced mean absolute prediction error by 22.72% in 4B and 45.98% in 0.8B. |

We used 50 questions per model and kept all 12 observations for each question in the same fold. The gradient used both the intervention direction and the correct answer. The forecasts concern new questions within the same five tasks. The two Qwen models provide limited evidence about other architectures or model sizes. These comparisons cannot establish stable personality traits or show that the chosen basis is unique.

## Getting started

### Environment and commands

Use Python 3.12 from the repository root in a clean environment.

```bash
python -m pip install -r requirements.txt
python run.py verify
python run.py statistics
python run.py figures --artwork
python run.py plan
```

### Expected output

The verification command checks file hashes and reported contrasts. The statistics command produces eight tables. The renderer writes six figures as PDF, editable SVG and 600 dpi PNG to `build/paper/`. The plan lists the dependencies of the model analyses. These commands run on CPU without model downloads.

## Figures and analyses

| Comparison | Source | Implementation |
| --- | --- | --- |
| Prompt effects and specificity · [Figure 1](../figures/main/Figure_1.png), [Figure S1](../figures/supplementary/Figure_S1.png) | [Margins](../data/aggregates/behavior.csv) · [Accuracy](../data/aggregates/accuracy.csv) | [Paired inference](../src/ipm/statistics/inference.py) · [Controls](../src/ipm/statistics/controls.py) |
| Readout and selectivity · [Figure 2](../figures/main/Figure_2.png) | [Readouts](../data/aggregates/readout.csv) | [Lens](../src/ipm/experiments/readout.py) · [Criteria](../src/ipm/statistics/criteria.py) |
| Strength and precision · [Figure 3](../figures/main/Figure_3.png), [Figure S2](../figures/supplementary/Figure_S2.png) | [Dose curves](../data/aggregates/doses.csv) · [Norms](../data/aggregates/norms.csv) | [Directions](../src/ipm/experiments/directions.py) · [Precision](../src/ipm/experiments/precision.py) |
| Prediction · [Figure 4](../figures/main/Figure_4.png) | [Paired prediction errors](../data/aggregates/prediction.csv) | [Gradients](../src/ipm/experiments/gradients.py) · [Grouped refits](../src/ipm/statistics/inference.py) |

## Reproduction scope

| Goal | Available materials | Additional requirements |
| --- | --- | --- |
| Figures 1–4 and S1–S2 | The [plotting tables](../data/panels) and [original artwork](../figures/artwork) cover all 28 panels. | The [plotting dependencies](../requirements.txt) support CPU rendering. |
| Statistical tests and prediction | The [aggregate estimates](../data/aggregates) yield eight tables for checking multiplicity adjustments and error reductions. | Resampling, estimating intervals and refitting each fold require authorised question-level records. |
| Model experiments | The [experimental code](../src/ipm/experiments) constructs prompts, computes vocabulary readouts and directional gradients, and applies interventions. | The original questions, anchor words, vocabulary, model checkpoints and Jacobian lenses are required. |

With the alternative basis, 73 of 16,800 intervention pairs met the length-matching criterion. Only the total is available for this check. The public files do not contain the individual lengths.
[Methods](methods.md) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

[Statistical results and manuscript tables](evidence.md) · [Drawing the figures](figure-guide.md)
