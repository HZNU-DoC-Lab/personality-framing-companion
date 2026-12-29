# Downloads

[English](README.md) · [中文](README.zh-CN.md) · [Methods](docs/methods.md) · [Figures and analyses](docs/results-map.md) · [Reproduction guide](docs/reproduction.md) · [Data sources](docs/data-availability.md) · **Downloads**

## [v0.1.0](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/tag/v0.1.0)

[Complete ZIP](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/download/v0.1.0/personality-framing-companion-v0.1.0.zip) · [SHA-256](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/download/v0.1.0/SHA256SUMS.txt) · [Data terms](data/LICENSE.md)

Source files · [IPM-Source-Data.zip](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/download/v0.1.0/IPM-Source-Data.zip)

Extract the named ZIP and run `python -B run.py verify` from its root. SHA256SUMS.txt covers the uploaded files, excluding itself. GitHub also generates separate source archives.

解压本版完整 ZIP，在根目录运行 `python -B run.py verify`。摘要清单覆盖上传附件，不含自身。GitHub 自动生成的源码包单独提供。

The data ZIP includes [M7](docs/m7.md), its standalone checker, the licence and file checksums. Extract the ZIP and run `python scripts/check_m7.py`.

数据包包含 M7 汇总统计、独立复核脚本、数据许可和文件摘要。解压后可直接运行 `python scripts/check_m7.py`。

## Manuscript archive

[Version 0.1.0](https://github.com/HZNU-DoC-Lab/personality-framing-companion/releases/tag/v0.1.0) · [Download the tagged ZIP](https://github.com/HZNU-DoC-Lab/personality-framing-companion/archive/refs/tags/v0.1.0.zip)

This release includes the experimental workflow, statistical analyses and figure scripts. Use the manifest distributed with this version.

## This checkout

Run `python run.py figures` at the repository root to render the manuscript figures with the bundled artwork. To request a different format or inspect the model workflow, first restore the original layout.

```bash
python run.py prepare --out ../native
cd ../native
python run.py figures --formats svg
python run.py plan
```

Return to the checkout root for the unified commands. [Figures](figures) · [Plotting tables](data/panels) · [Input terms](docs/data-availability.md)

The [file manifest](MANIFEST.csv) lists every distributed file except itself. Run verification before editing. Files in the local build directory are outside the manifest.


The legacy [verification command](scripts/verify.py), [analysis imports](src/ipm/analysis/analysis.py) and [figure command](scripts/IPM_All_Figures.py) delegate to the same package. The [original artwork entry](scripts/legacy/figures.py) now writes to build/Figures to avoid mixing new renders with the supplied figures on case-insensitive systems. Use the entire checkout for these adapters.

Use `python run.py statistics` to calculate from the source estimates. Editing a guide or README invalidates the original archive checksum but leaves numerical reproduction available.

[Code license](LICENSE) · [Aggregate data and figures](data/LICENSE.md)
