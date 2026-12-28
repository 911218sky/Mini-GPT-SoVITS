# SPDX-License-Identifier: Apache-2.0
import base64
import io
import wave

import numpy as np

from mini_gpt_sovits.server import error_response, warmup_body, wav_header
from mini_gpt_sovits.sovits.config import SEMANTIC_FRAME_STRIDE, V5_FEATURE_FRAME_STRIDE
from mini_gpt_sovits.sovits.decoder import GENERATOR_FRAME_BUCKET
from mini_gpt_sovits.utils import audio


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


def test_pcm16_reference_bytes_and_path(tmp_path, monkeypatch) -> None:
    def unexpected(*args):
        raise AssertionError("PCM16 WAV should not need TorchCodec")

    monkeypatch.setattr(audio.torchaudio, "load", unexpected)
    samples = np.array([[-32768, 32767], [-1, 0], [1, -16384]], dtype="<i2")
    for channels in (1, 2):
        path = tmp_path / "ref.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((channels, 2, 24000, 0, "NONE", ""))
            wav.writeframes(samples[:, :channels].tobytes())
        for source in (str(path), path.read_bytes()):
            decoded, rate = audio.load_audio(source)
            assert rate == 24000
            np.testing.assert_array_equal(decoded.numpy(), samples[:, :channels].T.astype(np.float32) / 32768)


def test_other_audio_reaches_decoder_intact(monkeypatch) -> None:
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 3, 44100, 0, "NONE", ""))
        wav.writeframes(bytes(12))
    received = []

    def decode(stream):
        received.append(stream.read())
        return np.zeros((1, 2), dtype=np.float32), 44100

    monkeypatch.setattr(audio.torchaudio, "load", decode)
    invalid_chunk = b"RIFF\x0c\0\0\0WAVEJUNK\x10\0\0\0"
    sources = [data.getvalue(), b"fLaC", invalid_chunk, wav_header(32000, 12) + bytes(2)]
    for source in sources:
        audio.load_audio(source)
    assert received == sources
