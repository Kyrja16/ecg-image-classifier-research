# Local model directory

Model binaries are ignored by Git.

For local testing, copy a trusted checkpoint here and verify its SHA-256. The
recovered best internal checkpoint is expected to have:

```text
Filename: best_model_wo_aggr_errors.pth
SHA-256:
C437AE2837B8060CE48909A1C8E27859F11BE0D6155129953B545140F700DB8A
```

Do not rename an unverified model to match this filename. Check the file hash.
The packaged Windows application expects this same `models/` directory beside
`ECGImageClassifier.exe`; the checkpoint is not embedded in the executable.
