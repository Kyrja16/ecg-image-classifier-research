# Model card

## Intended use

The model predicts 32 dataset-specific labels from a rendered 12-lead ECG
image. It is intended for software research, reproducibility experiments and
domain-shift analysis.

It is not intended for diagnosis, triage, treatment decisions, emergency
screening, or reassurance that an ECG is normal.

## Architecture and input

- Architecture: MobileNetV2
- Task: multi-label image classification
- Existing checkpoint input used during training: 256×256 RGB
- Normalization: mean `(0.5, 0.5, 0.5)`, standard deviation
  `(0.5, 0.5, 0.5)`
- Outputs: 32 sigmoid scores with per-class thresholds stored in the checkpoint

## Recovered legacy checkpoints

| Checkpoint | Internal macro-F1 | Internal macro-AUROC | Epoch | SHA-256 |
|---|---:|---:|---:|---|
| `best_model.pth` | 0.531382 | 0.933988 | 8 | `B3B29F06B53639CF4F54FC757DCAE1B421125900687276396E2F215974D75A54` |
| `best_model_filtered.pth` | 0.514595 | 0.929062 | 10 | `937F67EDDAFD744FE13E3E275B6EE59FEADB3C464C34FB612FF33809BE6AB664` |
| `best_model_wo_aggr_errors.pth` | 0.557509 | 0.942789 | 10 | `C437AE2837B8060CE48909A1C8E27859F11BE0D6155129953B545140F700DB8A` |

These values were read from checkpoint metadata. They are not independently
recomputed results.

## Published release checkpoint

The repository publishes `models/best_model_wo_aggr_errors.pth` as a safe
weights-only checkpoint:

- release SHA-256:
  `0E3D2314744CA61E44CA45E399F0134639FE343826BC896B69BBF8ED7AC56FE5`;
- source legacy SHA-256:
  `C437AE2837B8060CE48909A1C8E27859F11BE0D6155129953B545140F700DB8A`;
- checkpoint format version: 2;
- deserialization: PyTorch `weights_only=True`, with no pickle trust override.

The conversion preserved all 314 state tensors, thresholds, class names and
temperature. A local equivalence check on three heterogeneous images found a
maximum absolute score difference of `0.0` between the legacy and release
files. This verifies conversion fidelity, not diagnostic performance.

## Major limitations

- The reported macro-F1 is internal and based on synthetic/rendered images.
- The recovered training code tuned per-class thresholds on the same validation
  predictions used to report validation macro-F1, so the score may be
  optimistic.
- The old split CSVs contain no patient/group identifier.
- The latest training entry point had paper texture overlay disabled, although
  other image augmentations could still be active.
- There is no versioned, independently labelled real-photo test set.
- A pulmonary-embolism example with RBBB morphology was not recognized as RBBB,
  demonstrating substantial domain/layout shift.
- High sigmoid scores are not calibrated clinical probabilities.

## Required evaluation before any stronger claim

1. Rebuild provenance and patient/group-aware splits.
2. Freeze a validation set for thresholds and a separate untouched test set.
3. Compare all checkpoints on exactly the same manifests.
4. Report per-class precision, recall, F1, support and confidence intervals.
5. Test separately on real photographs from different devices and layouts.
6. Have label definitions and outputs reviewed by qualified ECG specialists.

## Distribution

The reviewed release checkpoint is committed with this model card, a pinned
checksum, a conversion script, and a separate
[CC BY 4.0 model notice](models/MODEL_LICENSE.md). The recovered dataset
families and record counts are documented, but the exact historical version of
every original download remains uncertain. Do not interpret distribution of
the checkpoint as clinical validation.
