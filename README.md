# COMP3419 Assignment 2 – Option 8: Multimodal tumour classification

Student: Maddalena Candosin (SID 550370811)

The final model is the supplied multimodal baseline (gated ABMIL for the WSI, an RNA MLP,
concatenation and a linear head) with **gene dropout**: during training, 30% of the RNA
genes of each patient are randomly masked before the RNA encoder. It has the same
7,039,491 parameters as the baseline. The package also contains the WSI-only and RNA-only
models, the supplied baseline and an explored alternative (RNA-guided cross-attention).

## Tested environment

| Item | Value |
| --- | --- |
| Operating system | Ubuntu 24.04.4 LTS (Google Colab) |
| Python | 3.12 (installed by uv) |
| Package manager | uv 0.13.4 |
| PyTorch / CUDA | 2.10.0 / 12.8 |
| GPU | NVIDIA Tesla T4, 16 GB |
| Random seeds | 42 for training (`configs/baseline.yaml`); 42 for the bootstrap in `analysis.py` |

## Setup

Run all commands from the package directory.

```bash
uv sync --locked
```

On Google Colab (GPU runtime), extract the package under `/content/` and run:

```python
%pip install "uv>=0.12.5"
%cd /content/COMP3419-A2-Opt8-Code
!uv sync --locked
```

and add `!` before each `uv` command below.

## Input directory

The supplied `input/` folder is not included in the submission because of the 2 GB limit.
Place it in the package directory:

```text
input/
  master_index.parquet
  slides/shard_0000.bin
  rna.bin
  splits_0.csv
  labels.csv
  val_labels.csv
```

## Inference (entry point)

```bash
uv run --locked python evaluation.py --data_dir input --weights output/gene_dropout/model_best.pth.tar --out_dir output/test
```

This writes `output/test/predictions.csv` with the columns
`patient_id,p_luad,p_lusc,predicted_label` (one row per test patient). On one T4 GPU the
command took 10.5 s, including data and model loading.

## Training

Each run takes about 20 minutes on one T4 GPU and uses the settings of
`configs/baseline.yaml` (Adam, learning rate 2e-3, batch size 16, 100 epochs, seed 42,
checkpoint with the highest validation AUROC).

```bash
# Final model (gene dropout)
uv run --locked python train_subtyping.py --config configs/baseline.yaml --model gene_dropout_classifier --experiment gene_dropout
# Supplied multimodal baseline
uv run --locked python train_subtyping.py --config configs/baseline.yaml --experiment baseline
# Single-modality models
uv run --locked python train_subtyping.py --config configs/baseline.yaml --model wsi_only_classifier --experiment wsi_only
uv run --locked python train_subtyping.py --config configs/baseline.yaml --model rna_only_classifier --experiment rna_only
# Explored alternative (RNA-guided cross-attention, version 2)
uv run --locked python train_subtyping.py --config configs/baseline.yaml --model cross_attention_classifier --experiment cross_attention_v2
```

Each run writes `model_best.pth.tar`, `predictions.csv` (validation patients) and
`validation_metrics.json` to `output/<experiment>/`.

The first version of the cross-attention model (v1) was later replaced by v2 in
`models/cross_attention.py`; its code is kept in `colab_notebook.ipynb` (the first
`%%writefile` cell for `cross_attention.py`), and its training log and validation results
are in `output/cross_attention/`.

## Analysis

```bash
uv run --locked python analysis.py
```

Reads the saved validation predictions and `input/val_labels.csv`, and prints the metrics
of all models, the confusion matrix of the final model, the misclassified patients, the
number of uncertain predictions and bootstrap intervals for the AUROC.

## Validation results (141 patients)

| Model | AUROC | Macro-F1 | Balanced acc. | Accuracy |
| --- | --- | --- | --- | --- |
| WSI-only | 0.9765 | 0.9076 | 0.9075 | 0.9078 |
| RNA-only | 0.9944 | 0.9574 | 0.9575 | 0.9574 |
| Supplied baseline | 0.9946 | 0.9504 | 0.9504 | 0.9504 |
| **Gene dropout (final)** | **0.9974** | **0.9716** | **0.9717** | **0.9716** |

## Output directory (submitted)

```text
output/
  gene_dropout/        final checkpoint (model_best.pth.tar), validation predictions, metrics, log
  baseline/            validation predictions, metrics, log
  wsi_only/            validation predictions, metrics, log
  rna_only/            validation predictions, metrics, log
  cross_attention/     explored alternative v1: validation results and log
  cross_attention_v2/  explored alternative v2: validation results and log
  test/predictions.csv final test predictions
```

## Changes to the supplied package

- `models/single_modality.py`: WSI-only and RNA-only models (reuse the baseline encoders).
- `models/cross_attention.py`: RNA-guided cross-attention (explored alternative, v2).
- `models/gene_dropout.py`: final model (baseline + gene dropout).
- `models/__init__.py`: registers the new models.
- `analysis.py`: validation analysis for the report.

All other files are the supplied code, unchanged.

## Licence and acknowledgements

The supplied code is released under the GNU General Public License v3.0 (see `LICENSE`).
I used Claude Opus 5.5 (Anthropic) during this project to explain concepts, to help write and debug the code for the additional models, the analysis script and the figures, to set up the Colab workflow, and to help me edit the text of the readme and report.