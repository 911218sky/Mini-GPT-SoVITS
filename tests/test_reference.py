# SPDX-License-Identifier: Apache-2.0
"""Reference graphs must not change frame counts or overwrite earlier results."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mini_gpt_sovits.encoders import speaker_verification
from mini_gpt_sovits.encoders.reference import HubertGraph, ReferenceEncoder
from mini_gpt_sovits.encoders.speaker_verification import ERes2NetV2, ERes2NetV2Config


def test_hubert_replays_only_exact_lengths_and_keeps_outputs() -> None:
    ref: Any = object.__new__(ReferenceEncoder)
    calls = []

    def eager(x):
        calls.append(x.shape[1])
        return SimpleNamespace(last_hidden_state=x + 1)

    ref.hubert = SimpleNamespace(
        feature_extractor=lambda x: x.unsqueeze(1), feature_projection=lambda x: x, encoder=eager
    )
    inputs = torch.empty(1, 200, 1)
    hidden = torch.empty_like(inputs)
    graph: Any = SimpleNamespace(replay=lambda: hidden.copy_(inputs + 1))
    ref.hubert_graphs = {200: HubertGraph(inputs=inputs, hidden_states=hidden, graph=graph)}
    first = ref.hubert_features(torch.ones(1, 200))
    for frames in (199, 201, 200):
        actual = ref.hubert_features(torch.zeros(1, frames))
        torch.testing.assert_close(actual, torch.ones(1, frames, 1))
    assert calls == [199, 201]
    torch.testing.assert_close(first, torch.full_like(first, 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="speaker graphs require CUDA")
@torch.inference_mode()
def test_speaker_graphs_pool_only_real_frames(monkeypatch) -> None:
    config = ERes2NetV2Config(
        base_width=64, scale=2, expansion=2, blocks_per_stage=[1] * 4, stem_channels=4, mel_bins=16
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        model = ERes2NetV2(config).eval()
        model.fold_batch_norms()
        model.cuda()
        model.capture_graphs(stream, torch.cuda.graph_pool_handle())
        assert model.layer3_ds.weight.is_contiguous(memory_format=torch.channels_last)
        assert [g.features.shape[1] for g in model.graphs] == [448, 512, 640, 768, 1000]
        monkeypatch.setattr(speaker_verification, "cached_fbank", lambda waveform, **kwargs: waveform)
        for frames in (448, 449, 513, 641, 769, 398):
            features = torch.randn(frames, config.mel_bins, device="cuda")
            torch.testing.assert_close(model.embed(features), model(features[None]), atol=1e-4, rtol=1e-4)
