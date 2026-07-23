# Published model

This directory contains the reviewed research checkpoint used by the desktop
application:

```text
Filename: best_model_wo_aggr_errors.pth
Size: 9,297,706 bytes
SHA-256: 0E3D2314744CA61E44CA45E399F0134639FE343826BC896B69BBF8ED7AC56FE5
Format: safe PyTorch weights-only checkpoint, format version 2
```

It was exported from the recovered legacy checkpoint with SHA-256
`C437AE2837B8060CE48909A1C8E27859F11BE0D6155129953B545140F700DB8A`.
All 314 state tensors, thresholds, class names and temperature were preserved.
The released file can be opened through PyTorch's `weights_only=True` path and
does not require the legacy pickle trust override.

Verify it on Windows with:

```powershell
Get-FileHash -Algorithm SHA256 models\best_model_wo_aggr_errors.pth
```

Do not rename an unverified model to this filename. The application verifies
the pinned hash before loading it. See [MODEL_LICENSE.md](MODEL_LICENSE.md) for
the model-specific license and attribution notice.
