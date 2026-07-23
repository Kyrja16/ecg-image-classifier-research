# Model license and attribution

This notice applies only to:

`models/best_model_wo_aggr_errors.pth`

The model checkpoint is made available under the
[Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).
The repository source code is licensed separately under MIT.

## Attribution

When redistributing or adapting this checkpoint, credit:

> ECG Image Classifier Research model, Kyrja16, version 0.3.0,
> https://github.com/Kyrja16/ecg-image-classifier-research

Retain this notice, identify changes, and include a link to the CC BY 4.0
license.

## Training-data provenance

The recovered training collection was derived from digital ECG records with
labels from these PhysioNet dataset families:

- PTB-XL, DOI `10.13026/kfzx-aw45`:
  https://physionet.org/content/ptb-xl/
- Chapman-Shaoxing ECG database, DOI `10.13026/wgex-er52`:
  https://physionet.org/content/ecg-arrhythmia/1.0.0/
- PhysioNet/Computing in Cardiology Challenge 2020 training data,
  DOI `10.13026/dvyd-kd57`:
  https://physionet.org/content/challenge-2020/1.0.2/

These sources are distributed under CC BY 4.0. The recovered local audit
identified the dataset families and record counts, but did not establish the
exact historical version of every downloaded source file. Consult the linked
dataset pages for their required citations and attribution details.

The source waveforms were rendered into labelled PNG images, labels were
normalized/merged, and MobileNetV2 was fine-tuned for 32 multi-label outputs.
For this release, the original legacy pickle checkpoint was converted to a
tensor-and-primitive-only format; model parameters and inference values were
not changed.

## Limitations

This is a research artifact trained and internally evaluated on rendered or
synthetic ECG images. It has not been clinically validated and must not be used
for diagnosis, triage, treatment, or reassurance. It is provided without
warranties; see the CC BY 4.0 license and the repository model card.
