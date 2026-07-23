# ECG Image Classifier Research

Research code for multi-label classification of rendered 12-lead ECG images.
The repository was reconstructed from several local experiments and deliberately
excludes datasets, patient photographs, credentials and build artifacts. It
includes one reviewed, versioned research checkpoint in a safe weights-only
format.

> **Research use only.** This software has not been clinically validated and
> must not be used to diagnose, triage, treat, or reassure a patient. Scores are
> model outputs, not diagnoses.

## What is included

- reproducible manifest validation and group-aware train/validation/test splits;
- MobileNetV2 training at a configurable image size, with a 512×512 example;
- image/photo augmentations without changing the ECG label;
- checkpoint loading, command-line prediction and fixed-test evaluation;
- a PySide6 desktop research viewer with single-image and batch processing;
- local PDF and CSV exports containing transparent scores, without treatment advice;
- the reviewed research checkpoint used by the viewer, with a pinned checksum;
- documentation of the recovered dataset and the three existing checkpoints.

The old Telegram bot is intentionally excluded. The old GUI's treatment advice
and several incorrect class descriptions are also excluded.

## Repository layout

```text
apps/                   desktop research viewer
configs/                training and inference configuration
data/                   schema only; no ECG images
models/                 released checkpoint, checksum and model license
reports/                non-identifying aggregate audit information
scripts/                prepare, split, train, evaluate and predict
src/ecg_image_classifier/
tests/
```

## Installation

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,desktop,photo,render]"
```

For CPU-only PyTorch, follow the current command from the official PyTorch
installer if the default package is unsuitable for the machine.

## Prepare a leakage-aware manifest

The model expects a CSV with at least:

```text
filename,labels,group_id,source,group_kind
```

`labels` is a comma-separated list of codes. `group_id` must identify a patient
where the source provides patient IDs. Never derive train and validation rows by
randomly splitting rendered copies of the same source record.

To rebuild provenance for the existing 75,184-image collection:

```powershell
python scripts/rebuild_legacy_manifest.py `
  --image-manifest ..\sr_png\all_multilabel_mapped.csv `
  --ptbxl-metadata "C:\path\to\ptbxl_database.csv" `
  --output data\local\manifest.csv
```

Then create source-aware splits:

```powershell
python scripts/split_manifest.py `
  --manifest data\local\manifest.csv `
  --output-dir data\local\splits
```

The command refuses to call record-only groups “patient-level”. See
[DATASET.md](DATASET.md) for the remaining provenance gap.

## Train a new 512×512 model

Edit `configs/train_512.yaml`, then run:

```powershell
python scripts/train.py --config configs/train_512.yaml
```

Thresholds are selected on the validation set. The test set is not used during
training or threshold selection.

## Evaluate and compare checkpoints

The published checkpoint can be evaluated directly. A custom safe weights-only
checkpoint can also be used without a trust override. Legacy PyTorch files may
contain unsafe pickle objects and must not be opened unless their origin and
hash have been verified.

```powershell
python scripts/evaluate.py `
  --checkpoint models\best_model_wo_aggr_errors.pth `
  --manifest data\local\splits\test.csv `
  --images-root C:\path\to\images

python scripts/compare_models.py `
  --checkpoints models\model_a.pth models\model_b.pth models\model_c.pth `
  --manifest data\local\splits\test.csv `
  --images-root C:\path\to\images `
  --trust-checkpoint
```

Use `--trust-checkpoint` only for verified legacy checkpoints that cannot be
loaded through PyTorch's safe `weights_only=True` path.

A real-photo test manifest should be evaluated separately from the synthetic
test manifest. The two results must not be merged into one score.

## Render layouts and inspect photo augmentation

Render one trusted WFDB record in several layouts:

```powershell
python scripts/render_wfdb.py `
  --record C:\path\to\record_without_extension `
  --output data\local\rendered.png `
  --layout standard-3x4-rhythm `
  --image-size 512
```

Generate a preview sheet of random training-time photo effects:

```powershell
python scripts/augment_preview.py `
  --image data\local\rendered.png `
  --output-dir data\local\augmentation-preview `
  --texture-dir data\local\textures `
  --count 12 `
  --image-size 512
```

Rendered/augmented versions must retain the source record's `group_id` and stay
in the same data split.

## Predict one image

```powershell
python scripts/predict.py `
  --checkpoint models\best_model_wo_aggr_errors.pth `
  --image C:\path\to\ecg.png
```

Or launch the desktop research viewer:

```powershell
python apps\desktop_app.py
```

The release viewer verifies the published checkpoint's pinned SHA-256 and loads
it through the safe weights-only path. A custom safe checkpoint requires an
explicit `--checkpoint`; a legacy pickle additionally requires
`--trust-checkpoint`.

The desktop viewer provides:

- a scalable image preview and a table of all model codes, scores and thresholds;
- sequential batch processing using the same verified model;
- a local PDF report for one image;
- a detailed CSV export with one row per image and model class.

The interface deliberately has no patient fields, diagnosis text, urgency
classification or treatment recommendations. PDF reports may contain the
selected ECG image, and CSV files contain source filenames. De-identify these
exports before sharing them.

## Build the Windows EXE

The reviewed model is versioned in Git but remains outside the executable.
Install the build requirements and run:

```powershell
python -m pip install -r requirements-build.txt
.\scripts\build_windows.ps1
```

The build script accepts only the pinned released model hash. `-ModelPath` can
be used to point to another copy of that exact file. The resulting portable
folder is:

```text
dist/
  ECGImageClassifier/
    ECGImageClassifier.exe
    _internal/
    models/
      best_model_wo_aggr_errors.pth
    MODEL_SHA256.txt
```

Keep the entire `ECGImageClassifier` folder together. The application locates
the model relative to the executable, verifies SHA-256 before deserializing it,
and then opens normally by double-clicking the EXE. Generated EXE files remain
ignored by Git.

## Current status

The best recovered checkpoint reports internal macro-F1 `0.5575`; this score
was produced on synthetic/rendered data and is not an independent clinical or
real-photo validation. See [MODEL_CARD.md](MODEL_CARD.md).

## Publication safeguards

- revoke the Telegram token found in the old local bot;
- keep all named/patient photographs outside Git;
- keep legacy pickle checkpoints private unless their provenance is verified.

## License

The source code is released under the [MIT License](LICENSE). The published
checkpoint is separately offered under
[CC BY 4.0](models/MODEL_LICENSE.md), with training-data attribution and
provenance notes. Dataset files are not included.

## Кратко по-русски

Это исследовательский проект, а не медицинский диагност. В Git должны попасть
код, конфигурации, документация и один проверенный безопасный чекпоинт.
Исходные PNG, фотографии пациентов, EXE, логи, токены и локальные пути в
репозиторий не входят.
