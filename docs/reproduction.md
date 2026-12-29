[Original command paths / 原始命令路径](runtime.md)

# Reproduction guide

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · **Reproduction guide** · [Figure map](results-map.md) · [Drawing the figures](figure-guide.md) · [Evidence](evidence.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

## Choose an entry point

| Available inputs | Command | Scope |
| --- | --- | --- |
| [M7 aggregates](m7.md) | `python scripts/check_m7.py` | Verify 30 differences and adjustments with the Python standard library |
| Published CSVs | `python run.py verify` | Check byte counts, SHA-256, numerical contrasts, multiplicity and denominators |
| Published CSVs | `python run.py statistics` | Recompute eight summary tables and write the 30 M7 comparisons to outputs/m7_checked.csv |
| Published CSVs and diagrams | `python run.py figures --artwork` | Draw the six figures from the rounded manuscript tables |
| Higher-precision tables | `python run.py panels --out build/panels` | Assemble five plotting tables, preserving the published alternate-basis length audit |
| Authorised question records | `python run.py refit` | Refit the principal behaviour, readout, intervention and prediction comparisons |
| Authorised bank, model files and lenses | `python run.py run` | Run the study model workflow from local inputs |
| [Public group distances](../data/aggregates/group_distances.csv) | `python run.py statistics` at repository root | Enumerate all 120 permutations of the five conditions |

### Public checks

Use Python 3.12 and an isolated environment. Run in the repository root.

```bash
python -m pip install -r requirements.txt
python run.py verify
python run.py statistics
python -m unittest discover -s tests
python -m examples.signed_vs_strength
python run.py panels --out build/panels
python run.py figures --artwork --out build/paper
python run.py figures --data build/panels --out build/rebuilt --formats svg
python run.py plan --target M7
```

The manuscript render uses the five original CSVs and the H3 flags in the aggregate table. The rebuilt tables keep more digits, which can shift some coordinates slightly. The alternate-basis row M8B0 in the norms table comes directly from the published plotting table. The other four rows come from task-level audits. A run with the corresponding edit records can calculate all five.

The tests use independent toy numbers and a small synthetic decoder for software checks. Statistics and tensor tests are skipped if their optional dependencies are absent. Install [statistics dependencies](../configs/statistics.txt) to exercise the resampling and prediction checks. For decoder tests also install PyTorch and use CPU only.

### Authorised statistical refits

```bash
python -m pip install -r configs/statistics.txt
python run.py refit --inputs ../authorised-records --out ../reanalysis
python run.py panels --results ../reanalysis/refitted --out ../derived-panels
python run.py figures --artwork --data ../derived-panels --out ../redrawn
```

An authorised study run can build the index with `python run.py index --inputs ../analysis --registration "$REGISTRATION"`. Supply the original identifier. This checks 61 measurement files against the producer receipts and creates refit.json once. Then use ../analysis as the input of refit with a separate destination. The earlier 58-file subset omits all three gradient tables and can reproduce M7 from existing predictors but skips H5. A partial set of gradient tables fails validation.

Use a checksum-indexed export from the same study version. The root contains `refit.json` with the study's registration identifier and a `files` object mapping each relative path below to the SHA-256 of its exact bytes. Each file retains its original task, model, parent and mapping identifiers. The [refit code](../src/ipm/reanalysis.py) verifies these inputs before estimation.

| Directories | Files within each | Purpose |
| --- | --- | --- |
| M1D0–3 and M2340–3 | behavior.parquet | Development and evaluation contrasts, specificity and accuracy |
| M1L0–2 and M5L0–2 | standard.parquet | Development selectivity and evaluation readout tests |
| M6E0–1, M6F0–1 and M8B0 | shard-000-of-008.parquet through shard-007-of-008.parquet | Matched doses, effective edit lengths and basis controls |
| M6E0–1 | common.parquet | Response, readout and gradient predictors, measured strength and endpoints |
| M5G0, M5G1 and M5G3 | gradient.parquet | Decision-axis derivative tests and depth profiles |
| M5G0–1 | validation.parquet | Matched ridge estimates and axis validity |

The [analysis code](../src/ipm/statistics) expects the native row schemas produced by the [measurement routines](../src/ipm/experiments/inference.py). The two mappings stay together during resampling. The prediction model holds out ten parents per fold. Unestimable planned hypotheses retain their place in corrected families. The refit starts after measurement. It uses existing hidden-state summaries and derivatives.

### Full model workflow

Use a separate Linux environment with the [experiment versions](../configs/experiments.txt). Install the Jacobian Lens library from the revision in the [model specification](../configs/models.yaml). Supply an authorised offline bundle under a separate directory. The code reads only local model files. Select one visible GPU externally and allocate CPU and memory through the host scheduler.

```bash
python run.py plan
python run.py check-inputs --inputs ../authorised-study
python run.py run --inputs ../authorised-study --out ../analysis --target M2340
python run.py run --inputs ../authorised-study --out ../analysis
python run.py panels --results ../analysis --out ../analysis-panels
python run.py figures --artwork --data ../analysis-panels --out ../analysis-figures
```

The numeric suffix selects Qwen3.5 4B (0), 0.8B (1), 2B Base (2) or OLMo 2 1B Instruct (3). M7 and M9 combine models. Use repeated `--target` flags to select a subset with dependencies.

| Stage | Operation | Primary outputs |
| --- | --- | --- |
| M1D, M234 | Construct both answer mappings, measure keyed margins and audit controls | Behaviour rows, H1, H2, H3, accuracy and wording |
| M1L, M5L | Standardise by development responses and evaluate readouts | Scores, H4 and eligibility |
| M5G | Derivatives and grouped evidence directions | H5, depth and validation records |
| M6E, M6F | BF16 and local FP32 edits at matched doses | H6–H8, signed and absolute contrasts, length audits |
| M8B0 | Rank-matched basis controls | Planned primary and unavailable contrasts |
| M7 | Compare predictors with grouped refitting | Per-parent losses and Holm and BH results |
| M9 | Compare patterns across model families | Cross-model estimates |

#### Offline bundle

Supply the original manifests from a trusted source. Hashes verify file identity. They do not confer access rights.

- `manifest.json` contains `registration` (the exact registered key used for random bases), `freeze_sha256`, `model_files_sha256` and `models` keyed by the four model identifiers. Each of the three readout models needs `vocab_sha256` and `lens_sha256`. Optional calibration files require their own `calibration_sha256`.
- `data/r2/` contains Questions, Checks, Presentations, Prompts and Anchors in TSV format plus SHA256SUMS.txt. [Material checks](../src/ipm/experiments/materials.py) and [role routing](../src/ipm/experiments/eligibility.py) retain the fixed splits, exclusions and core-only treatment of the held pair.
- `manifests/r2/` contains freeze.json with the reviewed roles, one model-keyed vocabulary JSON per readout model and any corresponding calibration CSV. `manifests/model-files.json` contains each model's repository, revision and file hashes.
- `data/raw/public_resources/models/<model>/` holds local tokenizer and safetensors snapshots. `lenses/<model>.pt` holds the matching, checksum-verified Jacobian lens. The loader also recognises the original data/raw/public_resources/lenses directory with a model subdirectory and the path in [models.yaml](../configs/models.yaml). Use trusted files only.

#### Recovery and interpretation

[Workflow code](../src/ipm/workflow.py) checks inputs and dependency receipts. A successful stage publishes an output directory and receipt together. Rerunning the same command verifies completed outputs and reuses intact chunks. A changed identity requires a different output directory. Concurrent writers are rejected. After an abrupt host failure, confirm the recorded process has exited before removing its stale lock. Keep the cache. A failed dependency holds its descendants while independent branches continue. Check separate unavailable-result records before interpreting a completed stage.

### Exploratory imaging comparison

```bash
# Optional external matrices in the prepared workflow
python run.py similarity --inputs ../authorised/matrices.csv --out ../analysis/similarity.csv
```

Supply a full symmetric matrix per system with system, row_condition, column_condition and correlation_distance. Use the system labels in [similarity.csv](../data/aggregates/similarity.csv). The [permutation test](../src/ipm/statistics/similarity.py) moves rows and columns together. This comparison uses five historical conditions. The ten-condition analysis remains unestimated.

### Access

The public download omits the question bank, prompt text, anchor words, participant data, responses, hidden states, individual gradients and model files. Keep authorised records, caches and outputs outside the repository. See [data availability](data-availability.md) and the [version guide](../DOWNLOADS.md).


See the [results and manuscript tables](evidence.md) for the calculations available at each level.
