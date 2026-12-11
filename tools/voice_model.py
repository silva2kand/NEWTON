"""Shared settings for the local speech fallback.

The revision is pinned so a cache refresh cannot silently change the model.
Run tools/voice_check.py to verify the local cache before use.
"""

from pathlib import Path

MODEL_NAME = "tiny.en"
MODEL_REVISION = "0d3d19a32d3338f10357c0889762bd8d64bbdeba"
MODEL_ROOT = Path(__file__).resolve().parents[1] / "data" / "voice"
MODEL_CACHE = MODEL_ROOT / f"models--Systran--faster-whisper-{MODEL_NAME}"
