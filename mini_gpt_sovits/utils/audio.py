# SPDX-License-Identifier: Apache-2.0
"""Read PCM16 WAV directly and use torchaudio for other reference audio formats."""

from __future__ import annotations

import io
import wave

import numpy as np
import torch
import torchaudio


def load_audio(source: str | bytes) -> tuple[torch.Tensor, int]:
    """A file path or encoded bytes to float32 [channels, samples] and the sample rate."""
    try:
        wav = wave.open(io.BytesIO(source) if isinstance(source, bytes) else source, "rb")
    except wave.Error, EOFError, OSError, RuntimeError:
        # The wave reader can raise RuntimeError when a chunk extends past the RIFF boundary.
        pass
    else:
        with wav:
            if wav.getformat() == wave.WAVE_FORMAT_PCM and wav.getsampwidth() == 2:
                frames, channels = wav.getnframes(), wav.getnchannels()
                raw = wav.readframes(frames)
                if frames and len(raw) == frames * channels * 2:
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                    pcm *= 1 / 32768
                    return torch.from_numpy(pcm.reshape(frames, channels).T), wav.getframerate()

    try:
        return torchaudio.load(io.BytesIO(source) if isinstance(source, bytes) else source)
    except MemoryError, torch.OutOfMemoryError:
        raise
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Could not decode the reference audio: {error}") from error
