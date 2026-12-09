# FlashCellGemma: Single-Pass Logit Readout and Conformal Calibration

[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.12.06.771728-B31B1B.svg)](https://doi.org/10.64898/2026.12.06.771728) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24902490.svg)](https://doi.org/10.5281/zenodo.24902490)

Reproducible software package, cross-assay decoder checkpoints, benchmark tables, vector figures, and preprint manuscript for **FlashCellGemma** (*FlashCellGemma: Single-Pass Logit Readout and Conformal Calibration for Autoregressive Virtual-Cell Models*; bioRxiv DOI `https://doi.org/10.64898/2026.12.06.771728`, Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902490`, `v1.0.0` DOI `https://doi.org/10.5281/zenodo.24902491`).

> **Author:** João Rocha-Gomes, MD, MSc (RISE-Health, Faculty of Medicine, University of Porto · ORCID `https://orcid.org/0000-0002-8306-4952`).

## Repository Contents

- [`manuscript/main.md`](manuscript/main.md) & [`manuscript/supplementary.md`](manuscript/supplementary.md): Main manuscript and Supplementary Information, compiled into [`submissions/Manuscript_B_FlashCellGemma.pdf`](submissions/Manuscript_B_FlashCellGemma.pdf) and [`submissions/Supplementary_B_FlashCellGemma.pdf`](submissions/Supplementary_B_FlashCellGemma.pdf).
- [`src/flash_cellgemma/`](src/flash_cellgemma/__init__.py): Core Python package implementing single-pass KV-cached directional logit extraction (`logit_extractor.py`), covariate-conditioned `UnifiedAssayDecoder` (`unified_decoder.py`), full-gene `MondrianConformalCalibrator` / `MondrianRiskControlCalibrator` / `PerturbationNullCalibrator` (`conformal.py`), and statistical metrics (`metrics.py`).
- [`src/`](src/run_gpu_cellgemma_benchmark.py): Training-disjoint evaluation split builder (`prepare_real_eval_splits.py`), 13-domain cross-assay transfer benchmark (`run_lodo_decoder_benchmark.py`), paired 200-condition GPU evaluation (`run_gpu_cellgemma_benchmark.py`), table exporter (`export_master_tables.py`), and publication figure builder (`generate_figures.py`).
- [`results/`](results/master_statistical_tables.md): Verified cross-assay transfer tables, paired GPU evaluation summaries, conformal calibration curves, and safe `weights_only=True` LPO `UnifiedAssayDecoder` checkpoints (`results/unified_checkpoints/`).
- [`figures/`](figures/fig1_architecture_pareto.png): All 5 publication figures (`fig1`–`fig5`) in lossless vector `.pdf` (`Type3 = 0`) and `300 DPI` `.png`.

## System Requirements, Installation & Reproduction

### System & Hardware Requirements
- **Operating System:** Tested on Windows 11 (64-bit) and Linux (`x86_64`) with Python `>= 3.11` (verified on Python `3.13`).
- **Software Dependencies:** Core dependencies pinned in [`pyproject.toml`](pyproject.toml) (`numpy>=1.26`, `scipy>=1.13`, `pandas>=2.2`, `scikit-learn>=1.5`, `anndata>=0.10`, `scanpy>=1.10`, `statsmodels>=0.14`, `matplotlib>=3.9`, `seaborn>=0.13`, `safetensors>=0.4`, `huggingface-hub>=0.25`, `typst>=0.15`; optional `[llm]` stack `torch>=2.5`, `transformers>=4.49`, `accelerate>=1.0`, `bitsandbytes>=0.45`, `peft>=0.13`).
- **Hardware:** Any standard CPU desktop (`>= 8 GB` RAM) reproduces all statistical tables, figure assets, and submission PDFs from archived evaluation outputs; live 4-bit NF4 `google/cellgemma-e4b` inference and `10`-rollout comparison benchmarks require an `8 GB` VRAM CUDA GPU with `>= 32 GB` host RAM.

### Installation (Typical time: ~2–3 minutes)
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
pip install -e ".[core,pdf]"
# Optional, for live 4-bit GPU extraction and AR baselines:
# pip install -e ".[core,pdf,llm]"
```

### Quick Demo (Expected runtime: < 30 seconds on CPU)
```powershell
.\.venv\Scripts\python.exe src\export_master_tables.py
.\.venv\Scripts\python.exe src\generate_figures.py
.\.venv\Scripts\python.exe scripts\build_submission_pdfs.py
```
- **Expected Output:** Generates [`results/master_statistical_tables.md`](results/master_statistical_tables.md), lossless vector/300-DPI figures (`figures/fig1`–`fig5`), and compiles [`submissions/Manuscript_B_FlashCellGemma.pdf`](submissions/Manuscript_B_FlashCellGemma.pdf) alongside [`submissions/Supplementary_B_FlashCellGemma.pdf`](submissions/Supplementary_B_FlashCellGemma.pdf).

### Full Reproduction Instructions (End-to-End Pipeline)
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
