# FlashCellGemma: Single-Pass Logit Readout and Conformal Calibration

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24902490.svg)](https://doi.org/10.5281/zenodo.24902490)

Reproducible software package, cross-assay decoder checkpoints, benchmark tables, vector figures, and preprint manuscript for **FlashCellGemma** (*FlashCellGemma: Single-Pass Logit Readout and Conformal Calibration for Autoregressive Virtual-Cell Models*; Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902490`, `v1.0.0` DOI `https://doi.org/10.5281/zenodo.24902491`).

> **Companion & Related Repositories:** For the systematic audit of statistical benchmark shortcuts, STRING/ChEMBL/chromatin biases, demographic/clinical confounding (`EquiCalib`), and target-safety gating in `CellGemma`, see [`jonugos/virtual-cell-audit`](https://github.com/jonugos/virtual-cell-audit) (Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902487`; `v1.0.0` `https://doi.org/10.5281/zenodo.24902488`). For the related multi-format CRISPR screen-ontology and donor-overlap benchmark, see [`jonugos/crispr-screen-hygiene-case-study`](https://github.com/jonugos/crispr-screen-hygiene-case-study). Author ORCID: `https://orcid.org/0000-0002-8306-4952`.

## Repository Contents

- [`manuscript/main.md`](manuscript/main.md) & [`manuscript/supplementary.md`](manuscript/supplementary.md): Main manuscript and Supplementary Information, compiled into [`submissions/Manuscript_B_FlashCellGemma.pdf`](submissions/Manuscript_B_FlashCellGemma.pdf) and [`submissions/Supplementary_B_FlashCellGemma.pdf`](submissions/Supplementary_B_FlashCellGemma.pdf).
- [`src/flash_cellgemma/`](src/flash_cellgemma/__init__.py): Core Python package implementing single-pass KV-cached directional logit extraction (`logit_extractor.py`), covariate-conditioned `UnifiedAssayDecoder` (`unified_decoder.py`), full-gene `MondrianConformalCalibrator` / `MondrianRiskControlCalibrator` / `PerturbationNullCalibrator` (`conformal.py`), and statistical metrics (`metrics.py`).
- [`src/`](src/run_gpu_cellgemma_benchmark.py): Training-disjoint evaluation split builder (`prepare_real_eval_splits.py`), 13-domain cross-assay transfer benchmark (`run_lodo_decoder_benchmark.py`), paired 200-condition GPU evaluation (`run_gpu_cellgemma_benchmark.py`), table exporter (`export_master_tables.py`), and publication figure builder (`generate_figures.py`).
- [`results/`](results/master_statistical_tables.md): Verified cross-assay transfer tables, paired GPU evaluation summaries, conformal calibration curves, and safe `weights_only=True` LPO `UnifiedAssayDecoder` checkpoints (`results/unified_checkpoints/`).
- [`figures/`](figures/fig1_architecture_pareto.png): All 5 publication figures (`fig1`–`fig5`) in lossless vector `.pdf` (`Type3 = 0`) and `300 DPI` `.png`.

## Environment Setup & Reproduction

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
pip install -e ".[core,llm]"
```

```powershell
.\.venv\Scripts\python.exe src\prepare_real_eval_splits.py
.\.venv\Scripts\python.exe src\run_lodo_decoder_benchmark.py
.\.venv\Scripts\python.exe src\run_gpu_cellgemma_benchmark.py
.\.venv\Scripts\python.exe src\export_master_tables.py
.\.venv\Scripts\python.exe src\generate_figures.py
.\.venv\Scripts\python.exe scripts\build_submission_pdfs.py
```

Raw perturbation datasets and `google/cellgemma-e4b` weights are loaded dynamically from Hugging Face / primary repositories or `shared/data_cache/` via configurable paths with zero embedded credentials.

## License

Code, checkpoints, tables, and manuscript artifacts are released under the [MIT License](LICENSE). Third-party `ExpressionDecoder` configurations under `shared/hf_assets/` remain subject to their upstream Apache 2.0 license (`google/cellgemma-e4b`).
