# SPDX-License-Identifier: Apache-2.0
"""Whole-file requests must not delay the audio of streams."""

import queue
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest

from mini_gpt_sovits.pipeline import FrontendWork, Pipeline
from mini_gpt_sovits.t2s.engine import TextToSemanticEngine


def test_streams_and_resumed_documents_do_not_wait_for_the_texts_of_later_requests() -> None:
    pipeline: Any = object.__new__(Pipeline)
    pipeline.frontend_inbox = queue.SimpleQueue()
    groups: list[list[str]] = []
    pipeline.prepare_waiting = lambda waiting: groups.append([item.request_id for item in waiting])
    for name in ("wav 0", "cancelled", "wav 1", "stream", "wav 2", "document", "wav 3"):
        request: Any = SimpleNamespace(stream=name in ("stream", "document"))
        sink: Any = SimpleNamespace(cancelled=name == "cancelled")
        work = iter(()) if name == "document" else None
        pipeline.frontend_inbox.put(FrontendWork(request, sink, name, work))
    pipeline.frontend_inbox.put(None)
    pipeline.device = SimpleNamespace(type="cpu")
    pipeline.frontend_loop()
    assert groups == [["wav 0", "wav 1"], ["stream"], ["wav 2"], ["document"], ["wav 3"]]


@pytest.mark.parametrize("place", ["running", "waiting"])
def test_the_engine_rests_behind_the_vocoder_only_without_streams(place: str) -> None:
    engine: Any = object.__new__(TextToSemanticEngine)
    wav, stream = SimpleNamespace(streaming=False), SimpleNamespace(streaming=True)
    engine.max_rows, engine.running, engine.waiting = 3, [wav], deque([wav])
    engine.is_backlogged = lambda: False
    assert not engine.should_rest()
    engine.is_backlogged = lambda: True
    assert engine.should_rest()
    getattr(engine, place)[0] = stream
    assert not engine.should_rest()
    getattr(engine, place)[0] = wav
    engine.running.append(wav)
    assert not engine.should_rest()
