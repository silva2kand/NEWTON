#!/usr/bin/env python3
"""Check the local speech fallback without opening the microphone.

Prints one JSON object. The API route uses this to show why local speech is
not ready. It does not install packages or download the model.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import sys

from voice_model import MODEL_CACHE, MODEL_NAME, MODEL_REVISION

PACKAGES = (
    "faster-whisper",
    "sounddevice",
    "numpy",
    "av",
    "ctranslate2",
    "huggingface-hub",
    "onnxruntime",
    "tokenizers",
    "tqdm",
)
RUNTIME_MODULES = ("numpy", "sounddevice", "faster_whisper", "av")


def main() -> int:
    packages: dict[str, str | None] = {}
    missing: list[str] = []
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
            missing.append(name)

    import_errors: dict[str, str] = {}
    for module in RUNTIME_MODULES:
        try:
            importlib.import_module(module)
        except Exception as error:
            import_errors[module] = f"{type(error).__name__}: {error}"

    ref = MODEL_CACHE / "refs" / "main"
    snapshot = MODEL_CACHE / "snapshots" / MODEL_REVISION
    revision = ref.read_text(encoding="utf-8").strip() if ref.is_file() else None
    model_ready = revision == MODEL_REVISION and snapshot.is_dir()
    dependencies_ready = not missing and not import_errors

    result = {
        "ok": dependencies_ready,
        "ready": dependencies_ready and model_ready,
        "python": sys.version.split()[0],
        "packages": packages,
        "missing_packages": missing,
        "import_errors": import_errors,
        "model": {
            "name": MODEL_NAME,
            "revision": MODEL_REVISION,
            "cached_revision": revision,
            "ready": model_ready,
        },
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
