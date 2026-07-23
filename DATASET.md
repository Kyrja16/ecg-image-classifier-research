# Dataset card

## Recovered local collection

The inspected image directory contains 75,184 unique PNG files:

| Source family | Filename pattern | Images | Recoverable grouping |
|---|---:|---:|---|
| PTB-XL | `<ecg_id>.png` | 21,836 | patient ID from PTB-XL metadata |
| Chapman/Shaoxing | `chapman_<patient_id>.png` | 10,247 | patient ID in filename |
| PhysioNet/CinC 2020 bundle | `physionet2020_<record_id>.png` | 43,101 | record ID only in the recovered manifest |

The `by_class` directories are copies of these multi-label images and must not
be counted as additional independent samples.

No ECG images or source metadata are included in this repository.

The full label manifest has 75,185 rows, while 75,184 unique PNG files were
found. The later 32-class filtered manifest contains 71,850 rows, and the
retraining manifest with aggregated error exclusions contains 63,300 rows.
These are different dataset versions and must never be reported as one split.

## Label manifest

The recovered image manifest contains `filename` and comma-separated `labels`.
It does not contain patient IDs. `scripts/rebuild_legacy_manifest.py` restores
the source and the strongest available grouping key from filenames and PTB-XL
metadata.

The 32 recovered output codes are:

```text
SR NORM LVH AFIB ALS MISW TWC SARRH NDT 1AVB ABQRS STTC STACH STD_
IMI RBBB ST ASMI SB APB LAFB STDD PVC QTIE STE IRBBB ISC_ IVCD SA
TWO LFBBB AQW
```

These are dataset-specific codes, not a unified clinical ontology. Some codes
were merged from different source dictionaries. Human-readable descriptions
must be verified against the exact original dataset dictionaries before they
are displayed.

Known corrections from the recovered source dictionary:

- `ALS` means **Axis left shift**, not amyotrophic lateral sclerosis.
- `ST` is used as **Sinus Tachycardia** in the recovered SNOMED mapping.
- `SA` is used as **Sinus Irregularity** in the recovered SNOMED mapping.

The research viewer therefore displays codes and scores without treatment
recommendations.

## Split policy

1. Split by patient/group before any augmentation.
2. Keep all rendered or augmented versions of a record in the same split.
3. Prefer official source folds when available; PTB-XL `strat_fold` should be
   retained if it can be joined to the image manifest.
4. Select thresholds on validation only.
5. Evaluate once on an untouched synthetic test set.
6. Evaluate separately on a versioned, independently labelled real-photo set.

For the recovered PhysioNet/CinC 2020 filenames only a record ID is currently
available. That prevents duplicate-record leakage but is not proof of
patient-level separation. Results must disclose this limitation.

## Photo augmentation

Training augmentation may include:

- small perspective and affine transforms;
- brightness, contrast and colour changes;
- mild blur, sensor noise and JPEG degradation;
- paper/grid textures with randomized opacity;
- shadows and partial occlusion that do not cover the whole tracing.

External texture images are cleaned of very dark blocks before overlay. A
procedural grid is preferred because one fixed sheet, watermark or black patch
can become a shortcut feature.

The untouched validation/test images must never receive random augmentation.
Synthetic photo effects improve robustness testing but do not replace a real
photo test set.

## Sources and licensing

The local scripts reference PTB-XL, the Chapman/Shaoxing 12-lead database and
the PhysioNet/Computing in Cardiology Challenge 2020 training data. Before
redistributing derived PNGs:

- record the exact source version for every image;
- retain required citations and attribution;
- confirm that each component's license permits redistribution of derivatives;
- publish a machine-readable provenance table.

Useful source pages:

- PTB-XL: https://physionet.org/content/ptb-xl/
- Chapman/Shaoxing database: https://physionet.org/content/ecg-arrhythmia/
- Challenge 2020: https://physionet.org/content/challenge-2020/
