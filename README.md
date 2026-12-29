# Personality Framing and Intervention Strength

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat)](#getting-started)
[![Release](https://img.shields.io/badge/release-v0.1.0-286090?style=flat)](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/tag/v0.1.0)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-007C83?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/HZNU-DoC-Lab/personality-framing-companion?style=flat)](https://github.com/HZNU-DoC-Lab/personality-framing-companion)
[![Stars](https://img.shields.io/github/stars/HZNU-DoC-Lab/personality-framing-companion?style=flat)](https://github.com/HZNU-DoC-Lab/personality-framing-companion/stargazers)
[![Forks](https://img.shields.io/github/forks/HZNU-DoC-Lab/personality-framing-companion?style=flat)](https://github.com/HZNU-DoC-Lab/personality-framing-companion/forks)

[中文](README.zh-CN.md) · [Main findings](#main-findings) · [Getting started](#getting-started) · [Figures and analyses](#figures-and-analyses) · [Reproduction scope](#reproduction-scope) · [Data availability](#data-availability)

**Manuscript** · *Do vocabulary readouts identify effective interventions in language models? Evidence from personality framing*

## Overview

A language model answers the same question under two personality prompts. Its preference for one answer changes. If we can read that change from the model’s internal activity, can we also identify where an intervention would have the strongest effect?

We compared four language models on five tasks and intervened in two of the Qwen models. We split the change in internal activity induced by the prompt into a component aligned with the vocabulary readout and a component orthogonal to it. When we edited each component separately, **the orthogonal component had the larger effect on answer scores in all five tasks in both models**.

Why might a readout and an intervention tell us different things? A vocabulary readout measures how internal activity relates to a set of words. A directional gradient estimates how a small change in that activity would affect the score of the correct answer relative to the alternative. We compared how well each measure predicted sensitivity to intervention on held-out questions.

## Main findings

**Reading Figure 3** · Panel A shows how we decomposed the change in activity. Panels B and D compare signed slopes. Panels C and E compare their absolute magnitudes. Both comparisons subtract the orthogonal value from the aligned value. For change detection in the 0.8B model, the difference was +0.00260 in D and −0.00344 in E. The aligned slope was higher, but the orthogonal edit changed the score more.

[![Figure 3. Signed and absolute slope contrasts in two Qwen models](figures/main/Figure_3.png)](figures/main/Figure_3.svg)

**Source data** · [Editable SVG](figures/main/Figure_3.svg) · [Plotting data](data/panels/interventions.csv) · [Full estimates](data/aggregates/edits.csv) · [Worked example](examples/signed_vs_strength.py)

For each task, we used 60 questions to define the intervention directions and a separate set of 60 to test them. We measured how quickly the score of the correct answer relative to the alternative changed with the intervention dose. The example above uses BF16. When we recomputed each edit and its baseline locally in FP32, the strength difference remained negative in all ten model–task combinations.

| Question | Comparison | Findings and scope |
| --- | --- | --- |
| Did personality prompts change answers? | [Figure 1](figures/main/Figure_1.png) compares scores for the same question under two prompts and tests whether the differences were reliable. | We detected differences in 5 of 20 comparisons. Two also met the reliability criterion. None passed all controls for personality specificity. |
| Were the readouts selective? | [Figure 2](figures/main/Figure_2.png) tests vocabulary readouts in three Qwen models and assesses selectivity on separate development questions. | Two of 15 comparisons passed the readout test. Neither passed the selectivity test. |
| Which component changed scores more? | [Figure 3](figures/main/Figure_3.png) compares signed slopes and their absolute magnitudes separately. | The primary signed test in 4B found no advantage for the aligned component. Absolute slopes were larger for the orthogonal component in both models. |
| Could we predict the strength difference on new questions? | [Figure 4](figures/main/Figure_4.png) adds either a vocabulary readout or a directional gradient to the same baseline and compares errors in five folds grouped by question. | Switching from the readout to the gradient reduced mean absolute prediction error by 22.72% in 4B and 45.98% in 0.8B. |

We used 50 questions per model and kept all 12 observations for each question in the same fold. The gradient used both the intervention direction and the correct answer. The forecasts concern new questions within the same five tasks. The two Qwen models provide limited evidence about other architectures or model sizes. These comparisons cannot establish stable personality traits or show that the chosen basis is unique.

[Study details and supplementary results](docs/analysis-guide.md)

## Getting started

### Environment and commands

From the repository root, use a clean Python 3.12 environment. Run the archive check and recalculate the public statistics.

~~~bash
python -m pip install -r requirements.txt
python run.py verify
python run.py statistics
~~~

### Expected output

The commands verify the file manifest, recalculate eight summary tables and write the [M7 prediction audit](docs/m7.md) to `outputs/m7_checked.csv` inside the printed run directory.

For M7 alone, run `python scripts/check_m7.py` with Python 3.11 or later. It recalculates 30 error differences and adjusted probabilities from [six sets of mean errors](data/aggregates/m7/mean_errors.csv) and the original [Holm](data/aggregates/m7/M7_Holm.csv) and [BH](data/aggregates/m7/M7_BH.csv) tables. Figure 4 covers the primary analysis. The endpoint and held-out task checks are separate. Raw p values and intervals require question-level refits to regenerate.

### Redraw the manuscript figures

The command uses the supplied artwork for the diagram panels.

~~~bash
python run.py figures
~~~

Find the 4 main and 2 supplementary figures in `build/paper/` inside the printed directory.

To run all three steps together, use `python run.py reproduce`. See the [command guide](docs/runtime.md) for the original workflows.

## Figures and analyses

| Figure | Analysis | Source data | Code |
| --- | --- | --- | --- |
| [Figure 1](figures/main/Figure_1.png) | Prompt effects and specificity | [Panel data](docs/figure-inputs.md#figure-1) | [Plot script](src/ipm/visualization/figures.py) |
| [Figure 2](figures/main/Figure_2.png) | Vocabulary readouts and selectivity | [Panel data](docs/figure-inputs.md#figure-2) | [Plot script](src/ipm/visualization/figures.py) |
| [Figure 3](figures/main/Figure_3.png) | Signed slopes and intervention strength | [Panel data](docs/figure-inputs.md#figure-3) | [Plot script](src/ipm/visualization/figures.py) |
| [Figure 4](figures/main/Figure_4.png) | Prediction on held-out questions | [Panel data](docs/figure-inputs.md#figure-4) | [Plot script](src/ipm/visualization/figures.py) |
| [Figure S1](figures/supplementary/Figure_S1.png) | Changes in task accuracy | [Panel data](docs/figure-inputs.md#figure-s1) | [Plot script](src/ipm/visualization/figures.py) |
| [Figure S2](figures/supplementary/Figure_S2.png) | Direction controls and edit lengths | [Panel data](docs/figure-inputs.md#figure-s2) | [Plot script](src/ipm/visualization/figures.py) |

### Supplementary tables

[Tables S1–S8 and comparison scope](data/supplementary/README.md) list the numerical sources. Run `python -B scripts/check_supplement.py` to check displayed values against aggregates and model revisions. S8 reports Monte Carlo P values separately from the exact five-condition permutation test.

## Reproduction scope

| Reproduction task | Included materials | Additional requirements |
| --- | --- | --- |
| L1 · Redraw figures | [Panel tables](data/panels) · [Plotting code](src/ipm/visualization/figures.py) | Python plotting environment |
| L2 · Check statistics | [Behaviour, vocabulary readouts, interventions and gradients](docs/analysis-guide.md) | Recompute summary contrasts and eight permutation comparisons. Question-level refits require separate inputs. |
| L3 · Rerun experiments | [Methods and input requirements](docs/data-availability.md) | Questions, anchor words and model weights |

[Detailed methods, results and limitations](docs/analysis-guide.md)

## Repository structure

| Path | Contents |
| --- | --- |
| [run.py](run.py) | Command line |
| [configs](configs) | Commands, dependencies and original paths |
| [src/ipm](src/ipm) | Research and plotting code |
| [scripts](scripts) | Workflow utilities |
| [data/aggregates](data/aggregates) | Aggregate inputs |
| [data/panels](data/panels) | Figure tables and panel index |
| [figures/main](figures/main) | Main figures |
| [figures/supplementary](figures/supplementary) | Supplementary figures |
| [figures/artwork](figures/artwork) | Original artwork |
| [examples](examples) | Worked examples |
| [tests](tests) | Software checks |
| [docs](docs) | Methods and reproduction guides |

## Data availability

We provide aggregate estimates, five plotting tables and [six group distance matrices](data/aggregates/group_distances.csv). The statistics command reproduces the eight correlations and exact one-sided probabilities in Table S8 by enumerating 120 permutations per comparison. For the exploratory imaging comparison, we used group summaries from [PIOP1](https://openneuro.org/datasets/ds002785/versions/2.0.0) and [PIOP2](https://openneuro.org/datasets/ds002790/versions/2.0.0). The public files exclude the original questions, anchor words, individual responses and model weights.

[Download Source Data](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/download/v0.1.0/IPM-Source-Data.zip) · [Data sources and terms](docs/data-availability.md) · [All downloads](DOWNLOADS.md)

## Citation

For the software, cite HZNU-DoC-Lab, [v0.1.0](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/tag/v0.1.0), using [CITATION.cff](CITATION.cff). When using the exploratory imaging comparison, also cite [Snoek et al. (2021)](https://doi.org/10.1038/s41597-021-00870-6) and the [two data releases](docs/data-availability.md).

First release · 2026-12-27 UTC

## License

The authors’ code is available under the [MIT License](LICENSE). Their original aggregate data and figures are available under [CC BY 4.0](data/LICENSE.md). Third-party data, models and other materials retain their original terms.

## Contact

For questions about reproduction, please open an [issue](https://github.com/HZNU-DoC-Lab/personality-framing-companion/issues) with the software version, command, relevant figure or analysis and observed output. Please omit personal data and restricted materials.
