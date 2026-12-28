# SPDX-License-Identifier: Apache-2.0
import base64
import io
import wave

import numpy as np

from mini_gpt_sovits.server import error_response, warmup_body, wav_header
from mini_gpt_sovits.sovits.config import SEMANTIC_FRAME_STRIDE, V5_FEATURE_FRAME_STRIDE
from mini_gpt_sovits.sovits.decoder import GENERATOR_FRAME_BUCKET


def test_wav_header_reads_back() -> None:
    samples = (np.arange(100, dtype=np.int16) * 3).astype("<i2").tobytes()
    with wave.open(io.BytesIO(wav_header(32000, len(samples)) + samples)) as reader:
        assert (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) == (32000, 1, 2)
        assert reader.readframes(reader.getnframes()) == samples


def test_streaming_header_marks_unknown_length() -> None:
    header = wav_header(48000, 0xFFFFFFFF)
    assert len(header) == 44 and header[4:8] == b"\xff\xff\xff\xff" and header[40:44] == b"\xff\xff\xff\xff"


def test_warmup_reference_is_three_seconds() -> None:
    body = warmup_body()
    data = base64.b64decode(str(body["ref_audio"]).partition(",")[2])
    with wave.open(io.BytesIO(data)) as reader:
        assert reader.getnframes() == 3 * reader.getframerate()


def test_warmup_token_limit_keeps_only_v2_below_the_waveform_graph_threshold() -> None:
    tokens = warmup_body()["max_new_tokens"]
    assert isinstance(tokens, int)
    frames = tokens * SEMANTIC_FRAME_STRIDE
    assert frames < 2 * GENERATOR_FRAME_BUCKET <= frames * V5_FEATURE_FRAME_STRIDE


def test_error_status() -> None:
    assert error_response(ValueError("bad")).status_code == 400
    assert error_response(RuntimeError("oops")).status_code == 500
