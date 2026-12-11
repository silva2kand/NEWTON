#!/usr/bin/env python3
"""Record one short dictation and print its text.

This is the fallback for systems without a Windows speech recognizer. The
model lives under data/voice and is loaded on first use. Errors go to stderr;
the caller reads only stdout as the transcript.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from voice_model import MODEL_NAME, MODEL_REVISION, MODEL_ROOT

RATE = 16000
BLOCK_SECONDS = 0.1
MAX_SECONDS = 12.0
WAIT_SECONDS = 8.0
SILENCE_SECONDS = 1.0
SPEECH_RMS = 0.01


def load_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        MODEL_NAME,
        device="cpu",
        compute_type="int8",
        download_root=str(MODEL_ROOT),
        revision=MODEL_REVISION,
    )


def text_from_audio(model, audio: np.ndarray) -> str:
    segments, _ = model.transcribe(
        audio,
        language="en",
        beam_size=1,
        vad_filter=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def text_from_file(model, path: Path) -> str:
    segments, _ = model.transcribe(
        str(path),
        language="en",
        beam_size=1,
        vad_filter=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def record(model) -> str:
    import sounddevice as sd

    block = int(RATE * BLOCK_SECONDS)
    chunks: list[np.ndarray] = []
    waited = 0.0
    silence = 0.0
    heard = False

    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32") as stream:
        while len(chunks) * BLOCK_SECONDS < MAX_SECONDS:
            data, _ = stream.read(block)
            samples = np.asarray(data, dtype=np.float32).reshape(-1)
            rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
            if rms >= SPEECH_RMS:
                heard = True
                silence = 0.0
                chunks.append(samples.copy())
            elif heard:
                silence += BLOCK_SECONDS
                chunks.append(samples.copy())
                if silence >= SILENCE_SECONDS:
                    break
            else:
                waited += BLOCK_SECONDS
                if waited >= WAIT_SECONDS:
                    break

    if not heard or not chunks:
        return ""
    return text_from_audio(model, np.concatenate(chunks))


def main() -> int:
    try:
        model = load_model()
        if len(sys.argv) == 3 and sys.argv[1] == "--file":
            text = text_from_file(model, Path(sys.argv[2]))
        else:
            text = record(model)
        sys.stdout.write(text)
        return 0
    except Exception as error:  # The caller shows this text in the UI.
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
