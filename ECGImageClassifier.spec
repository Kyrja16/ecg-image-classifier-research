# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path


project_root = Path(SPECPATH)

a = Analysis(
    [str(project_root / "apps" / "desktop_app.py")],
    pathex=[str(project_root / "src")],
    binaries=[],
    datas=[],
    hiddenimports=["ecg_image_classifier.qt_desktop"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "IPython",
        "anyio",
        "cv2",
        "fsspec",
        "grpc",
        "h5py",
        "imageio",
        "jedi",
        "keras",
        "librosa",
        "llvmlite",
        "lxml",
        "matplotlib",
        "numba",
        "onnx",
        "onnxruntime",
        "orjson",
        "pandas",
        "pydantic",
        "pytest",
        "scipy",
        "sentry_sdk",
        "sklearn",
        "soundfile",
        "sqlalchemy",
        "tensorboard",
        "tensorflow",
        "tkinter",
        "_tkinter",
        "timm",
        "torchaudio",
        "torchtext",
        "transformers",
        "openpyxl",
        "reportlab",
        "PyQt5",
        "PyQt6",
        "yaml",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ECGImageClassifier",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ECGImageClassifier",
)
