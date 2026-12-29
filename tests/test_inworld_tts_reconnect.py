#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Connection handling of Inworld WebSocket TTS against a local fake Inworld server.

The server can drop or drain a connection, delay a cancellation acknowledgement,
and delay or reject a handshake. Tests exercise both LLM replies and speak frames.
"""

import asyncio
import base64
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from unittest.mock import AsyncMock

import pytest
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, ConnectionClosedError

from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.services.inworld.tts import InworldTTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.workers.runner import WorkerRunner

TURNS = ["Hello there.", "How are you?", "Goodbye."]


@dataclass
class _FakeInworld:
    # Abort the first connection once this many of its contexts have closed.
    drop_after_turns: int | None = None
    # Delay every handshake after the first.
    handshake_delay: float = 0.0
    drain_on: str | None = None
    cancel_received: asyncio.Event = field(default_factory=asyncio.Event)
    release_cancel: asyncio.Event | None = None
    reject_first_reconnect: bool = False
    tail_after_keepalive: bool = False
    missing_on_close: bool = False
    handshakes: int = 0
    messages_per_connection: list[list[dict]] = field(default_factory=list)

    async def process_request(self, connection, request):
        self.handshakes += 1
        if self.reject_first_reconnect and self.handshakes == 2:
            return connection.respond(503, "Service unavailable")
        if self.handshakes > 1:
            await asyncio.sleep(self.handshake_delay)

    async def handle(self, websocket):
        index = len(self.messages_per_connection)
        messages: list[dict] = []
        self.messages_per_connection.append(messages)
        contexts: set[str] = set()
        try:
            await self._serve(websocket, index, messages, contexts)
        except ConnectionClosed:
            pass

    async def _serve(self, websocket, index: int, messages: list[dict], contexts: set[str]):
        closed = 0
        drain_on_text = index == 0 and self.drain_on == "send_text"
        pending_close = None
        async for raw in websocket:
            message = json.loads(raw)
            messages.append(message)
            context_id = message.get("contextId")
            if "create" in message:
                if index == 0 and self.drain_on == "rejected_create":
                    await self._send_status(websocket, context_id, 3, "Invalid context")
                    await self._send_drain(websocket)
                    await asyncio.wait_for(websocket.wait_closed(), timeout=2)
                    return
                contexts.add(context_id)
                await self._send(websocket, context_id, contextCreated={})
            elif "send_text" in message:
                if drain_on_text:
                    await self._send_drain(websocket)
                    drain_on_text = False
                if context_id is None:
                    await self._send_status(websocket, None, 3, "context_id is required")
                elif context_id not in contexts:
                    await self._send_status(websocket, context_id, 5, "Context not found")
                elif len(message["send_text"]["text"]) > 1000:
                    await self._send_status(websocket, context_id, 3, "Text too long")
                elif message["send_text"]["text"]:
                    audio = base64.b64encode(b"\x00\x00" * 480).decode()
                    await self._send(websocket, context_id, audioChunk={"audioContent": audio})
                if pending_close:
                    tail = base64.b64encode(b"\x00\x00" * 480).decode()
                    await self._send(websocket, pending_close, audioChunk={"audioContent": tail})
                    await self._send(websocket, pending_close, contextClosed={})
                    pending_close = None
            elif "flush_context" in message:
                await self._send(websocket, context_id, flushCompleted={})
            elif "close_context" in message or "cancel_context" in message:
                if "cancel_context" in message and self.release_cancel is not None:
                    self.cancel_received.set()
                    await asyncio.wait_for(self.release_cancel.wait(), 5)
                contexts.discard(context_id)
                if index == 0 and self.missing_on_close:
                    await self._send_status(websocket, context_id, 5, "Context not found")
                    continue
                if index == 0 and self.tail_after_keepalive:
                    # The server stops accepting text before its last audio is ready.
                    pending_close = context_id
                    continue
                await self._send(websocket, context_id, contextClosed={})
                if index == 0 and self.drain_on == "idle":
                    await self._send_drain(websocket)
                closed += 1
                if index == 0 and closed == self.drop_after_turns:
                    websocket.transport.abort()
                    return

    async def _send_drain(self, websocket):
        for deadline in ("2030-01-02T03:04:05Z", "2030-01-02T03:03:05Z"):
            detail = {
                "errorType": "SERVER_DRAINING",
                "reconnectType": "UNDEFINED",
                "reconnectTime": None,
                "serverDraining": {"closeTime": deadline},
            }
            await self._send(websocket, "", status={"code": 0, "details": [detail]})

    @staticmethod
    async def _send(websocket, context_id: str | None, **result):
        await websocket.send(json.dumps({"result": {"contextId": context_id, **result}}))

    @staticmethod
    async def _send_status(websocket, context_id: str | None, code: int, message: str):
        await _FakeInworld._send(websocket, context_id, status={"code": code, "message": message})

    def texts_sent(self, index: int) -> list[str]:
        return [
            m["send_text"]["text"].strip()
            for m in self.messages_per_connection[index]
            if "send_text" in m and m["send_text"]["text"]
        ]


def _stall_sends(monkeypatch, should_stall: Callable[[dict], bool]):
    """Make matching sends wait as they do once the peer stops reading."""
    send = ClientConnection.send
    stalled = []

    async def stalling_send(self, message, *args, **kwargs):
        if isinstance(message, str) and not stalled and should_stall(json.loads(message)):
            stalled.append(message)
            await asyncio.Event().wait()
        await send(self, message, *args, **kwargs)

    monkeypatch.setattr(ClientConnection, "send", stalling_send)


def _sends_text(text: str) -> Callable[[dict], bool]:
    return lambda m: m.get("send_text", {}).get("text", "").strip() == text


def _fast_failures(service: InworldTTSService):
    service._ws_send_timeout = 0.1
    service._reconnect_backoff_min_wait = 0.05
    service._reconnect_backoff_max_wait = 0.05


async def _run(server: _FakeInworld, turns: list[str], configure=None):
    async with serve(server.handle, "127.0.0.1", 0, process_request=server.process_request) as s:
        service = InworldTTSService(
            api_key="test-key", url=f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
        )
        if configure:
            configure(service)
        frames = []
        for text in turns:
            frames += [TTSSpeakFrame(text), SleepFrame(sleep=0.5)]
        down, up = await run_test(service, frames_to_send=frames)
    return service, down, up


def _turns_with_audio(down) -> int:
    return len({f.context_id for f in down if isinstance(f, TTSAudioRawFrame)})


@pytest.mark.asyncio
async def test_a_dropped_connection_is_replaced_before_the_next_turn():
    server = _FakeInworld(drop_after_turns=1)

    _, down, _ = await _run(server, TURNS[:2])

    assert server.handshakes == 2
    assert server.texts_sent(1) == [TURNS[1]]
    assert _turns_with_audio(down) == 2


@pytest.mark.asyncio
async def test_a_stalled_send_fails_its_turn_and_the_next_turn_is_spoken(monkeypatch):
    _stall_sends(monkeypatch, _sends_text(TURNS[1]))
    server = _FakeInworld()

    service, down, up = await _run(server, TURNS, configure=_fast_failures)

    assert server.handshakes == 2
    assert server.texts_sent(1) == [TURNS[2]]
    assert _turns_with_audio(down) == 2
    assert any(isinstance(f, ErrorFrame) for f in up)
    assert service.is_usable


@pytest.mark.asyncio
async def test_a_turn_starting_while_reconnecting_does_not_open_a_second_connection(
    monkeypatch,
):
    # The second turn's create stalls and drops the connection. The slow
    # handshake keeps the receive loop reconnecting when the third turn starts.
    sent_creates = []

    def second_create(message):
        if "create" in message:
            sent_creates.append(message)
        return len(sent_creates) == 2

    _stall_sends(monkeypatch, second_create)
    server = _FakeInworld(handshake_delay=1.0)

    async with serve(server.handle, "127.0.0.1", 0, process_request=server.process_request) as s:
        service = InworldTTSService(
            api_key="test-key", url=f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
        )
        _fast_failures(service)
        frames = []
        for text in TURNS:
            frames += [TTSSpeakFrame(text), SleepFrame(sleep=0.5)]
        down, up = await run_test(service, frames_to_send=frames)

    assert server.handshakes == 2
    assert _turns_with_audio(down) == 1
    assert any(isinstance(f, ErrorFrame) and "reconnecting" in f.error for f in up)


@pytest.mark.asyncio
@pytest.mark.parametrize("drain_on", ["send_text", "idle"])
async def test_drain_preserves_audio_and_reconnects_before_next_turn(drain_on):
    server = _FakeInworld(drain_on=drain_on, handshake_delay=0.65)
    _, down, up = await _run(server, TURNS, configure=_fast_failures)

    assert server.handshakes == 2
    assert server.texts_sent(0) == TURNS[:1]
    assert server.texts_sent(1) == TURNS[1:]
    assert _turns_with_audio(down) == 3
    assert not any(isinstance(f, ErrorFrame) for f in up)


@pytest.mark.asyncio
async def test_drain_after_rejected_create_does_not_wait_for_context_closed():
    server = _FakeInworld(drain_on="rejected_create")
    _, down, up = await _run(server, TURNS[:2], configure=_fast_failures)

    assert any(isinstance(f, ErrorFrame) and "Invalid context" in f.error for f in up)
    assert server.texts_sent(1) == TURNS[1:2]
    assert _turns_with_audio(down) == 1


async def _run_during_drain(server: _FakeInworld, frames, *, interrupt=False):
    """Start the remaining frames only once audio sent after the notice has played."""
    async with serve(server.handle, "127.0.0.1", 0, process_request=server.process_request) as s:
        service = InworldTTSService(
            api_key="test-key",
            url=f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}",
            text_aggregation_mode=TextAggregationMode.TOKEN,
        )
        first_audio = asyncio.Event()
        audio = []
        errors = []

        @service.event_handler("on_after_push_frame")
        async def capture(_, frame):
            if isinstance(frame, TTSAudioRawFrame):
                audio.append(frame.context_id)
                first_audio.set()
            elif isinstance(frame, ErrorFrame):
                errors.append(frame.error)

        processed = asyncio.Event()

        @service.event_handler("on_after_process_frame")
        async def processed_last_frame(_, frame):
            if frame is frames[-1]:
                processed.set()

        worker = PipelineWorker(Pipeline([service]), enable_rtvi=False)
        runner = WorkerRunner()
        await runner.add_workers(worker)
        task = asyncio.create_task(runner.run())
        try:
            await worker.queue_frames([LLMFullResponseStartFrame(), LLMTextFrame("Checking.")])
            await asyncio.wait_for(first_audio.wait(), 5)
            if server.tail_after_keepalive:
                await service._send_keepalive()
            if interrupt:
                # Hold contextClosed until the next turn starts synthesis.
                release_cancel = asyncio.Event()
                server.release_cancel = release_cancel
                await worker.queue_frame(InterruptionFrame())
                await asyncio.wait_for(server.cancel_received.wait(), 5)

                @service.event_handler("on_tts_request")
                async def on_request(*_):
                    release_cancel.set()

            await worker.queue_frames(frames)
            await asyncio.wait_for(processed.wait(), 5)
            await worker.stop_when_done()
            await asyncio.wait_for(asyncio.shield(task), 5)
        finally:
            if server.release_cancel is not None:
                server.release_cancel.set()
            if not task.done():
                await worker.cancel()
                await task
    return audio, errors


@pytest.mark.asyncio
async def test_nested_speak_during_drain_does_not_block_the_outer_reply():
    server = _FakeInworld(drain_on="send_text")
    audio, errors = await _run_during_drain(
        server,
        [
            TTSSpeakFrame("One moment."),
            LLMTextFrame("Done."),
            LLMFullResponseEndFrame(),
            TTSSpeakFrame("Next turn."),
        ],
    )

    assert not errors
    assert server.texts_sent(0) == ["Checking.", "One moment.", "Done."]
    assert server.texts_sent(1) == ["Next turn."]
    outer, nested, resumed = [
        m["contextId"] for m in server.messages_per_connection[0] if "send_text" in m
    ]
    assert outer == resumed != nested
    assert audio.count(outer) == 2
    assert nested in audio


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_interrupted_drain_keeps_one_context_for_the_waiting_turn(retry):
    server = _FakeInworld(drain_on="send_text", reject_first_reconnect=retry)
    audio, errors = await _run_during_drain(
        server,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("First sentence."),
            LLMTextFrame("Second sentence."),
            LLMFullResponseEndFrame(),
        ],
        interrupt=True,
    )

    if retry:
        assert any("503" in error for error in errors)
    else:
        assert not errors
    assert server.texts_sent(1) == ["First sentence.", "Second sentence."]
    messages = server.messages_per_connection[1]
    assert len({m["contextId"] for m in messages}) == 1
    assert sum("create" in m for m in messages) == 1
    assert "close_context" in messages[-1]
    assert messages[0]["contextId"] in audio


@pytest.mark.asyncio
async def test_rejected_text_during_drain_keeps_the_context_open():
    server = _FakeInworld(drain_on="send_text")
    audio, errors = await _run_during_drain(
        server,
        [
            LLMTextFrame("x" * 1001),
            LLMTextFrame("Still here."),
            LLMFullResponseEndFrame(),
            TTSSpeakFrame("Next turn."),
        ],
    )

    assert any("Text too long" in error for error in errors)
    assert audio.count(server.messages_per_connection[0][0]["contextId"]) == 2
    assert server.texts_sent(1) == ["Next turn."]


@pytest.mark.asyncio
async def test_keepalive_during_drain_preserves_final_audio(monkeypatch):
    server = _FakeInworld(drain_on="send_text", tail_after_keepalive=True)
    send_close = InworldTTSService._send_close_context

    async def close_with_keepalive(service, context_id):
        await send_close(service, context_id)
        # A keepalive can run while the close write is still awaiting flow control.
        if server.handshakes == 1:
            await service._send_keepalive()

    monkeypatch.setattr(InworldTTSService, "_send_close_context", close_with_keepalive)
    audio, errors = await _run_during_drain(
        server, [LLMFullResponseEndFrame(), TTSSpeakFrame("Next turn.")]
    )

    assert not errors
    first = server.messages_per_connection[0]
    assert audio.count(first[0]["contextId"]) == 2
    keepalives = [m for m in first if m.get("send_text") == {"text": ""}]
    assert keepalives == [
        {"send_text": {"text": ""}, "contextId": first[0]["contextId"]},
        {"send_text": {"text": ""}},
    ]
    assert server.texts_sent(1) == ["Next turn."]


@pytest.mark.asyncio
async def test_missing_context_on_close_releases_draining_socket():
    server = _FakeInworld(drain_on="send_text", missing_on_close=True)
    _, errors = await _run_during_drain(
        server, [LLMFullResponseEndFrame(), TTSSpeakFrame("Next turn.")]
    )

    assert not errors
    assert server.texts_sent(1) == ["Next turn."]
