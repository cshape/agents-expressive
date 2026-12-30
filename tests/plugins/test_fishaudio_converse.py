"""Fish Audio ConverseModel: a duplex session against a local Duplex API peer speaking msgpack."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import msgpack
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import (
    Agent,
    APIConnectOptions,
    VoiceSession,
    function_tool,
    http,
    llm,
)
from livekit.plugins.fishaudio.realtime import ConverseModel, ConverseSession
from livekit.plugins.fishaudio.realtime.converse_model import (
    _FRAME_BYTES,
    _split_utf8,
    _text_rules_prompt,
)
from tests.fakes import FakeAudioOutput, FakeLLM, Hang, Reply, tool_call, until

SAMPLE_RATE = 24000
_QUESTION = "What is the weather?"


class _Fish:
    """A Duplex API endpoint: answers each session.start, keeps the caller audio and every other
    frame each connection sent."""

    def __init__(self, *, error: dict[str, Any] | None = None) -> None:
        # sent instead of session.started, and the socket closed after it
        self.error = error
        self.connections: list[list[dict[str, Any]]] = []
        self.audio: list[bytes] = []
        self.sockets: list[web.WebSocketResponse] = []

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        self.sockets.append(socket)
        sent: list[dict[str, Any]] = []
        self.connections.append(sent)
        async for message in socket:
            event = msgpack.unpackb(message.data)
            if event["type"] == "audio":
                self.audio.append(event["data"])
                continue
            sent.append(event)
            if event["type"] != "session.start":
                continue
            if self.error is not None:
                await self._send(socket, {"type": "error", **self.error})
                await socket.close(code=4400)
                break
            await self._send(
                socket,
                {
                    "type": "session.started",
                    "session_id": f"sess_{len(self.connections)}",
                    "limits": {"max_text_bytes": 4096},
                    "text_rules": {"numbers": "spoken"},
                },
            )
        return socket

    @staticmethod
    async def _send(socket: web.WebSocketResponse, event: dict[str, Any]) -> None:
        await socket.send_bytes(msgpack.packb(event, use_bin_type=True))

    async def send(self, type: str, **fields: Any) -> None:
        await self._send(self.sockets[-1], {"type": type, **fields})

    def sent(self, type: str, connection: int = -1) -> list[dict[str, Any]]:
        return [e for e in self.connections[connection] if e["type"] == type]

    def reply_text(self, reply_id: str) -> str:
        return "".join(e["text"] for e in self.sent("reply.text") if e["reply_id"] == reply_id)

    def replies(self) -> list[str]:
        """The reply ids in the order their first text came."""
        ids: list[str] = []
        for e in self.sent("reply.text"):
            if e["reply_id"] not in ids:
                ids.append(e["reply_id"])
        return ids

    async def wait_reply(self, count: int = 1, *, last: bool = True) -> str:
        """The id of the ``count``th reply, once all its text came."""

        def ready() -> bool:
            ids = self.replies()
            if len(ids) < count:
                return False
            done = [e for e in self.sent("reply.text") if e["reply_id"] == ids[count - 1]]
            return not last or any(e.get("last") for e in done)

        await until(ready, f"reply {count} was not written")
        return self.replies()[count - 1]

    async def speak(
        self, reply_id: str, text: str, *, heard_lag_ms: int = 300, tail_ms: int = 1000
    ) -> None:
        """Say a reply as Fish Audio does: its sound, the heard text a playback delay behind it,
        the silence after it, then reply.done."""
        await self.send("reply.started", reply_id=reply_id)
        words = text.split(" ")
        frame_ms = 40
        timeline: list[tuple[int, Callable[[], Any]]] = []
        sound_ms = 0
        for i, _ in enumerate(words):
            for _ in range(5):
                timeline.append((sound_ms, lambda: self.send("audio", data=_sound(frame_ms))))
                sound_ms += frame_ms
            spoken = len(" ".join(words[: i + 1]))
            timeline.append(
                (
                    sound_ms + heard_lag_ms,
                    lambda n=spoken: self.send("reply.progress", reply_id=reply_id, spoken_chars=n),
                )
            )
        for at in range(sound_ms, sound_ms + tail_ms, frame_ms):
            timeline.append((at, lambda: self.send("audio", data=bytes(_ms_bytes(frame_ms)))))
        done_at = sound_ms + heard_lag_ms
        timeline.append(
            (
                done_at,
                lambda: self.send(
                    "reply.done",
                    reply_id=reply_id,
                    status="completed",
                    heard_text=text,
                    unheard_text="",
                ),
            )
        )
        # in timeline order, the audio of a moment ahead of the text Fish reports for it
        for _, send in sorted(timeline, key=lambda t: t[0]):
            await send()

    async def commit(self, text: str = _QUESTION, turn_id: str = "t0", **fields: Any) -> None:
        await self.send("turn.committed", turn_id=turn_id, text=text, **fields)

    async def eager(self, text: str = _QUESTION, eager_id: str = "e1") -> None:
        await self.send("turn.eager", eager_id=eager_id, text=text, turn_id="t0")

    async def done(self, reply_id: str, heard: str, unheard: str = "", **fields: Any) -> None:
        fields.setdefault("status", "interrupted" if unheard else "completed")
        await self.send(
            "reply.done", reply_id=reply_id, heard_text=heard, unheard_text=unheard, **fields
        )


def _ms_bytes(ms: int) -> int:
    return SAMPLE_RATE * 2 * ms // 1000


def _sound(ms: int) -> bytes:
    n = _ms_bytes(ms) // 2
    return (np.where(np.arange(n) % 2 == 0, 1, -1) * 8000).astype(np.int16).tobytes()


class _Recorder:
    """What a session reported."""

    def __init__(self, session: ConverseSession) -> None:
        self.transcripts: list[llm.DuplexOutputTranscriptDelta] = []
        self.calls: list[llm.FunctionCall] = []
        self.user: list[llm.InputTranscriptionCompleted] = []
        self.errors: list[llm.RealtimeModelError] = []
        self.reconnects = 0
        self.frames: list[llm.DuplexAudioFrame] = []
        session.on("transcript_delta", self.transcripts.append)
        session.on("function_call", self.calls.append)
        session.on("input_audio_transcription_completed", self.user.append)
        session.on("error", self.errors.append)
        session.on("session_reconnected", lambda _: self._reconnected())
        self._task = asyncio.create_task(self._read(session))

    def _reconnected(self) -> None:
        self.reconnects += 1

    async def _read(self, session: ConverseSession) -> None:
        async for frame in session.audio_stream:
            self.frames.append(frame)

    @property
    def text(self) -> str:
        return "".join(t.text for t in self.transcripts)

    def audible(self) -> list[llm.DuplexAudioFrame]:
        return [f for f in self.frames if any(f.frame.data)]


@asynccontextmanager
async def _server(fish: _Fish) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_get("/v1/duplex/converse", fish.handle)
    async with TestServer(app) as server, http.open():
        yield str(server.make_url("")).rstrip("/")


@asynccontextmanager
async def _session(
    fish: _Fish,
    replies: Reply | list[Reply] | Callable[[llm.ChatContext], Reply] = (),
    *,
    tools: list[llm.Tool] | None = None,
    **options: Any,
) -> AsyncIterator[tuple[ConverseSession, _Recorder, FakeLLM]]:
    writer = FakeLLM(replies if callable(replies) or isinstance(replies, list) else [replies])
    async with _server(fish) as base_url:
        model = ConverseModel(llm=writer, api_key="fish-test", base_url=base_url, **options)
        session = model.session()
        recorder = _Recorder(session)
        await session._update_session(instructions="Answer.", tools=tools or [])
        await until(lambda: fish.connections and fish.sent("session.start"), "no session.start")
        await until(lambda: session._connected, "the session did not start")
        try:
            yield session, recorder, writer
        finally:
            await session.aclose()
            await model.aclose()
            recorder._task.cancel()


def _said(writer: FakeLLM, request: int = -1) -> list[tuple[str, str]]:
    """The conversation the LLM was given for a request, as (role, text), instructions aside."""
    return [
        (item.role, item.text_content or "")
        for item in writer.requests[request].items
        if isinstance(item, llm.ChatMessage) and item.role != "system"
    ]


@function_tool
async def lookup(city: str) -> str:
    """Look up the weather of a city."""
    return f"sunny in {city}"


# -- the session -------------------------------------------------------------------------


async def test_session_start_carries_the_options() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(
        fish,
        voice="voice_1",
        language="de",
        backchannel_strength=3,
        own_speech="quiet",
        playback_delay_ms=150,
        eager_turns=False,
        noise_cancellation=False,
    ):
        [start] = fish.sent("session.start")

    assert start == {
        "type": "session.start",
        "audio": {"encoding": "pcm_s16le", "sample_rate": 24000, "noise_cancellation": False},
        "turns": {"eager": False, "backchannel": True, "interim": True, "speech_started": True},
        "own_speech": "quiet",
        "playback": {"delay_ms": 150},
        "backchannel": {"strength": 3},
        "voice": {"reference_id": "voice_1"},
        "language": "de",
    }


async def test_session_start_leaves_unset_options_to_fish_audio() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish):
        [start] = fish.sent("session.start")

    assert "voice" not in start and "language" not in start and "backchannel" not in start


async def test_the_session_authenticates_with_the_api_key() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    seen: list[str] = []
    handle = fish.handle

    async def _handle(request: web.Request) -> web.WebSocketResponse:
        seen.append(request.headers.get("Authorization", ""))
        return await handle(request)

    fish.handle = _handle  # type: ignore[method-assign]
    async with _session(fish) as (session, _, _):
        assert session.session_id == "sess_1"

    assert seen == ["Bearer fish-test"]


async def test_a_refused_session_fails_for_good() -> None:
    """A session.start Fish Audio refuses would be refused again: it is not retried.

    https://github.com/livekit/agents/pull/9062
    """
    fish = _Fish(error={"code": "invalid_session_start", "message": "bad", "recoverable": False})
    async with _server(fish) as base_url:
        model = ConverseModel(
            llm=FakeLLM(),
            api_key="fish-test",
            base_url=base_url,
            conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
        )
        session = model.session()
        recorder = _Recorder(session)
        await session._update_session(instructions="Answer.")
        await until(lambda: any(not e.recoverable for e in recorder.errors), "no final error")
        await asyncio.sleep(0.1)

        assert len(fish.connections) == 1
        with pytest.raises(llm.RealtimeError):
            session._generate_reply()
        await session.aclose()
        await model.aclose()


async def test_a_lost_connection_is_replaced_and_its_replies_dropped() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    hang = Hang()
    async with _session(fish, [["Sure", hang]]) as (session, recorder, writer):
        session._generate_reply()
        await until(lambda: fish.replies(), "no reply")

        await fish.sockets[0].close()
        await until(lambda: len(fish.connections) == 2, "no reconnect")
        await until(lambda: session._connected, "the new session did not start")

        assert recorder.reconnects == 1
        assert hang.ended.is_set(), "the reply being written died with the connection"
        assert fish.sent("reply.text", connection=1) == []


async def test_a_recoverable_error_is_reported_and_the_session_goes_on() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, "Hello") as (session, recorder, _):
        await fish.send("error", code="text_refused", message="too long", recoverable=True)
        await until(lambda: recorder.errors, "no error")
        session._generate_reply()
        await fish.wait_reply()

    assert [e.recoverable for e in recorder.errors] == [True]


# -- caller audio ------------------------------------------------------------------------


def _caller(ms: int, sample: int) -> rtc.AudioFrame:
    n = SAMPLE_RATE * ms // 1000
    return rtc.AudioFrame(np.full(n, sample, dtype=np.int16).tobytes(), SAMPLE_RATE, 1, n)


async def test_caller_audio_goes_on_a_20_ms_clock_silence_included() -> None:
    """Fish Audio's session clock is the caller audio: silence fills in while none comes.

    https://github.com/livekit/agents/pull/9062
    """
    fish = _Fish()
    async with _session(fish) as (session, _, _):
        await until(lambda: len(fish.audio) >= 5, "no caller audio")
        assert all(chunk == bytes(_FRAME_BYTES) for chunk in fish.audio)

        session.push_audio(_caller(100, 7))
        await until(lambda: any(any(chunk) for chunk in fish.audio), "the caller was not sent")

    assert {len(chunk) for chunk in fish.audio} == {_FRAME_BYTES}


async def test_caller_audio_is_never_held_for_long() -> None:
    """Audio that piles up while nothing takes it is cut to its newest 300 ms.

    https://github.com/livekit/agents/pull/9062
    """
    fish = _Fish()
    async with _session(fish) as (session, _, _):
        session._connected = False
        for _ in range(10):
            session.encode(_caller(100, 3))

        assert len(session._input_buf) == SAMPLE_RATE * 2 * 300 // 1000


async def test_caller_audio_is_resampled_to_the_session_rate() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish) as (session, _, _):
        n = 4800
        session.push_audio(rtc.AudioFrame(np.full(n, 9, np.int16).tobytes(), 48000, 1, n))
        await until(lambda: any(any(chunk) for chunk in fish.audio), "the caller was not sent")

    # 100 ms at 48 kHz is 100 ms at 24 kHz; the resampler may hold back a little of it
    sent = b"".join(chunk for chunk in fish.audio if any(chunk))
    assert 0 < len(sent) <= _ms_bytes(100) + _FRAME_BYTES


async def test_late_caller_audio_does_not_delay_the_caller_for_good() -> None:
    """Audio that arrived late is sent one frame faster until it caught up.

    https://github.com/livekit/agents/pull/9062
    """
    fish = _Fish()
    async with _session(fish) as (session, _, _):
        session._input_buf.extend(bytes(_FRAME_BYTES) * 2 + b"\x01\x00" * (_FRAME_BYTES // 2) * 8)
        await until(lambda: len(session._input_buf) < _FRAME_BYTES, "the backlog stayed")


class _Sent:
    """What a session sends when its ticks come on time, against what the caller said.

    The loop's clock is set by hand while it is in use, so nothing may be awaited meanwhile.
    """

    def __init__(self, session: ConverseSession, monkeypatch: pytest.MonkeyPatch) -> None:
        self.session = session
        self.said = bytearray()
        self.heard = bytearray()
        self.most_ahead_ms = 0
        self._now_ms = 0
        self._sent_frames = 0
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        monkeypatch.setattr(loop, "time", lambda: started_at + self._now_ms / 1000)
        # the pump sends nothing while the clock is held, and the session starts sending now
        session._connected = False
        session._input_buf.clear()
        session._input_sent_until = started_at

    def say(self, duration_ms: int, word: int) -> None:
        frame = _caller(duration_ms, word % 32767 + 1)
        self.said += frame.data.tobytes()
        self.session.encode(frame)

    def tick(self) -> list[bytes]:
        frames = self.session._take_caller_audio()
        for data in frames:
            self._sent_frames += 1
            if data != bytes(_FRAME_BYTES):
                self.heard += data
        # at the moment of sending, before the time of this tick passes
        self.most_ahead_ms = max(self.most_ahead_ms, self._sent_frames * 20 - self._now_ms)
        self._now_ms += 20
        return frames

    def stall(self, ms: int) -> None:
        """The event loop is busy: time passes without a tick."""
        self._now_ms += ms


async def test_caller_audio_on_time_is_sent_one_frame_every_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """https://github.com/livekit/agents/pull/9556"""
    async with _session(_Fish()) as (session, _, _):
        with monkeypatch.context() as patch:
            sent = _Sent(session, patch)
            for word in range(500):
                sent.say(20, word)
                assert sent.tick() == [_caller(20, word + 1).data.tobytes()]


async def test_time_the_sent_audio_reaches_does_not_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """https://github.com/livekit/agents/pull/9556"""
    async with _session(_Fish()) as (session, _, _):
        with monkeypatch.context() as patch:
            sent = _Sent(session, patch)
            started_at = session._input_sent_until
            for word in range(500):
                sent.say(20, word)
                sent.tick()
            # over a long call the smallest error in each frame adds up
            assert session._input_sent_until - started_at == pytest.approx(10.0, abs=1e-6)


async def test_silence_sent_for_late_audio_is_taken_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence sent in place of late audio is taken back from the ticks after it caught up.

    https://github.com/livekit/agents/pull/9556
    """
    silence = bytes(_FRAME_BYTES)
    async with _session(_Fish()) as (session, _, _):
        with monkeypatch.context() as patch:
            sent = _Sent(session, patch)
            # three frames come late: silence goes out in their place, then they do as well
            assert [sent.tick() for _ in range(3)] == [[silence]] * 3
            sent.say(60, 0)
            frames = 0
            for _ in range(100):
                sent.say(20, 0)
                frames += len(sent.tick())
            assert frames == 102

            # the next late frames need no silence: the two extra frames cover them
            last = _caller(20, 1).data.tobytes()
            assert [sent.tick() for _ in range(4)] == [[last], [], [], [silence]]


async def test_a_caller_after_a_busy_event_loop_is_heard_whole_then_silence_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """https://github.com/livekit/agents/pull/9556"""
    silence = bytes(_FRAME_BYTES)
    async with _session(_Fish()) as (session, _, _):
        with monkeypatch.context() as patch:
            sent = _Sent(session, patch)
            for word in range(350):
                sent.say(20, word)
                if word % 125 == 124:
                    # nothing runs for 240 ms: what the caller says meanwhile arrives at once
                    sent.stall(240)
                    for later in range(12):
                        sent.say(20, word * 100 + later)
                sent.tick()
            # the caller goes quiet: what waits goes out, then silence, on every tick
            tail = [sent.tick() for _ in range(40)]

    assert sent.heard + session._input_buf == sent.said
    assert all(len(frames) == 1 for frames in tail[-20:])
    assert tail[-1] == [silence]
    assert sent.most_ahead_ms <= 300


# When two LiveKit rooms delivered their 50 ms frames: a digit (base 36) for the 20 ms ticks from
# one frame to the next, recorded where the plugin gets them. 15 s of a 10 minute call each, the
# part that puts as much audio ahead of the clock as the whole call does.
_ROOM_ARRIVALS = [
    # fmt: off
    "2503233313403254035014304132324340333032f0000123414125032322334032323413403"
    "344035031350340334033402323416013232423403331234230323424033340603402440241"
    "332403250323232323403341505040323440332240333350143140323234213241324132323"
    "343041423403323403323240344034034050323232603403313232323232424032323232323",
    "412232333124503124403350312440350224503240412450314231243232314304404304403"
    "323234122242322234304403505050241e00003034240421343034240423124403350314231"
    "245031245031245040323325040324503142403341234123312422341421340342314240341"
    "232245032403404404402245031424044023422404134045040342133325032403422340404",
    # fmt: on
]


@pytest.mark.parametrize("gaps", _ROOM_ARRIVALS, ids=["room0", "room1"])
async def test_caller_audio_of_a_real_room_is_sent_whole_and_in_time(
    monkeypatch: pytest.MonkeyPatch, gaps: str
) -> None:
    """Fish Audio reads at the pace of speech: what is ahead of it for good is delay for good.

    https://github.com/livekit/agents/pull/9556
    """
    async with _session(_Fish()) as (session, _, _):
        with monkeypatch.context() as patch:
            sent = _Sent(session, patch)
            # again and again, so that what is ahead has time to add up
            for word, ticks in enumerate(gaps * 3):
                sent.say(50, word)
                for _ in range(int(ticks, 36)):
                    sent.tick()

    assert sent.most_ahead_ms <= 300
    # every word once and in order
    assert sent.heard + session._input_buf == sent.said


# -- turns and replies -------------------------------------------------------------------


async def test_an_eager_turn_writes_a_reply_fish_audio_holds() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, "It is sunny.") as (_, recorder, writer):
        await fish.eager()
        reply_id = await fish.wait_reply()

        [first, *_] = [e for e in fish.sent("reply.text") if e["reply_id"] == reply_id]
        assert first["for"] == "e1"
        assert _said(writer) == [("user", _QUESTION)]

        await fish.commit(approved_eager_id="e1")
        await until(lambda: [u for u in recorder.user if u.is_final], "no user turn")

    assert len(writer.requests) == 1, "the committed turn reuses the held reply"
    assert recorder.user[-1].transcript == _QUESTION


async def test_a_committed_turn_without_its_eager_gets_a_new_reply() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, ["Held.", "Fresh."]) as (_, _, writer):
        await fish.eager(text="What is")
        await fish.wait_reply()
        await fish.commit(text="What is the time?")
        second = await fish.wait_reply(2)

        assert fish.reply_text(second) == "Fresh."
        assert {"type": "reply.cancel", "reply_id": fish.replies()[0]} in fish.sent("reply.cancel")
        assert _said(writer) == [("user", "What is the time?")]


async def test_a_resumed_turn_cancels_the_held_reply() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, "Held.") as (_, _, _):
        await fish.eager()
        reply_id = await fish.wait_reply()
        await fish.send("turn.resumed", eager_id="e1")
        await until(lambda: fish.sent("reply.cancel"), "the held reply was not cancelled")

    assert fish.sent("reply.cancel") == [{"type": "reply.cancel", "reply_id": reply_id}]


async def test_the_user_turn_carries_when_the_user_started_speaking() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, "Hi.") as (_, recorder, _):
        await fish.send("turn.speech_started", turn_id="t0")
        await fish.send("turn.interim", turn_id="t0", text="What is")
        await fish.commit()
        await until(lambda: [u for u in recorder.user if u.is_final], "no user turn")

    interim, final = recorder.user
    assert not interim.is_final and interim.transcript == "What is"
    assert final.item_id == interim.item_id
    assert final.turn_started_at is not None and final.turn_started_at == interim.turn_started_at


async def test_the_words_of_a_reply_are_placed_on_its_sound() -> None:
    """The heard text comes a playback delay behind the audio; it is placed on the reply's
    sound, so even its last words, reported after the sound ended, belong to it.

    https://github.com/livekit/agents/pull/9062
    """
    fish = _Fish()
    async with _session(fish, "It is sunny today.") as (_, recorder, _):
        await fish.commit()
        reply_id = await fish.wait_reply()
        await fish.speak(reply_id, "It is sunny today.")
        await until(lambda: recorder.text == "It is sunny today.", "the words were not reported")

    sound = [f.start_ms for f in recorder.audible() if f.start_ms is not None]
    starts = [t.start_ms for t in recorder.transcripts]
    assert starts[0] == sound[0]
    assert all(s is not None and sound[0] <= s <= sound[-1] + 40 for s in starts)
    assert starts == sorted(starts)


async def test_an_interrupted_reply_keeps_only_what_was_heard() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    replies = ["It is sunny, warm and dry.", "Sure."]
    async with _session(fish, replies) as (_, recorder, writer):
        await fish.commit()
        reply_id = await fish.wait_reply()
        await fish.send("reply.started", reply_id=reply_id)
        await fish.send("audio", data=_sound(40))
        await fish.send("reply.interrupted", reply_id=reply_id, by="caller", heard_text="It is")
        await fish.done(reply_id, "It is", " sunny, warm and dry.", by="caller")
        await fish.commit(text="Thanks.", turn_id="t1")
        await fish.wait_reply(2)

    assert recorder.text == "It is"
    assert _said(writer) == [("user", _QUESTION), ("assistant", "It is"), ("user", "Thanks.")]


async def test_a_reply_cut_by_noise_is_picked_up_again() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, "It is sunny, warm and dry.") as (_, _, _):
        await fish.commit()
        reply_id = await fish.wait_reply()
        await fish.send("reply.started", reply_id=reply_id)
        await fish.done(reply_id, "It is", " sunny, warm and dry.", by="caller")
        await fish.send("turn.dropped", turn_id="t1")
        rest = await fish.wait_reply(2)

        assert fish.reply_text(rest) == " sunny, warm and dry."


async def test_a_reply_cut_by_a_real_turn_is_not_picked_up_again() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, ["It is sunny, warm and dry.", "Bye."]) as (_, _, writer):
        await fish.commit()
        reply_id = await fish.wait_reply()
        await fish.done(reply_id, "It is", " sunny, warm and dry.", by="caller")
        await fish.commit(text="Never mind.", turn_id="t1")
        second = await fish.wait_reply(2)

        assert fish.reply_text(second) == "Bye."
        assert len(writer.requests) == 2


async def test_a_cut_reply_is_picked_up_before_the_llm_finishes_writing() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    hang = Hang()
    async with _session(fish, [["It is sunny,", hang, " and dry."]]) as (_, _, _):
        await fish.commit()
        await hang.started.wait()
        reply_id = await fish.wait_reply(last=False)
        await fish.done(reply_id, "It is", " sunny,", by="caller")
        await fish.send("turn.dropped", turn_id="t1")
        rest = await fish.wait_reply(2, last=False)
        hang.release()
        await fish.wait_reply(2)

        assert fish.reply_text(rest) == " sunny, and dry."


async def test_a_new_turn_cancels_a_reply_not_yet_spoken() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, ["First.", "Second."]) as (_, _, _):
        await fish.commit()
        first = await fish.wait_reply()
        await fish.commit(text="Actually...", turn_id="t1")
        await fish.wait_reply(2)

    assert {"type": "reply.cancel", "reply_id": first} in fish.sent("reply.cancel")


async def test_the_sound_of_a_cancelled_reply_is_not_played() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, ["First.", "Second."]) as (_, recorder, _):
        await fish.commit()
        first = await fish.wait_reply()
        await fish.send("reply.started", reply_id=first)
        await fish.commit(text="Actually...", turn_id="t1")
        await until(lambda: fish.sent("reply.cancel"), "not cancelled")
        await fish.send("audio", data=_sound(40))
        await until(lambda: recorder.frames, "no audio")

    assert recorder.audible() == []


# -- tools -------------------------------------------------------------------------------


async def test_a_tool_call_waits_for_the_turn_to_be_committed() -> None:
    """A reply written for an eager turn must not run tools before Fish commits the turn.

    https://github.com/livekit/agents/pull/9062
    """
    fish = _Fish()
    call = tool_call("lookup", city="Paris")
    async with _session(fish, [call], tools=[lookup]) as (_, recorder, writer):
        await fish.eager()
        await until(lambda: writer.requests, "the reply was not written")
        await asyncio.sleep(0.05)
        assert recorder.calls == []

        await fish.commit(approved_eager_id="e1")
        await until(lambda: recorder.calls, "the call did not run")

    assert recorder.calls[0].name == "lookup"
    assert [t.id for t in writer.tools[0]] == ["lookup"]


async def test_a_tool_call_of_a_dropped_turn_never_runs() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, [tool_call("lookup", city="Paris")], tools=[lookup]) as (
        _,
        recorder,
        writer,
    ):
        await fish.eager()
        await until(lambda: writer.requests, "the reply was not written")
        await fish.send("turn.dropped", turn_id="t0")
        await asyncio.sleep(0.05)

    assert recorder.calls == []


async def test_words_said_before_a_tool_call_come_before_it() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    replies: list[Reply] = [["Let me check.", tool_call("lookup", city="Paris")], "Sunny."]
    async with _session(fish, replies, tools=[lookup]) as (session, recorder, writer):
        await fish.commit()
        reply_id = await fish.wait_reply()
        await until(lambda: recorder.calls, "the call did not run")
        flushes = [e for e in fish.sent("reply.text") if e.get("flush")]
        assert flushes == [{"type": "reply.text", "reply_id": reply_id, "text": "", "flush": True}]
        await fish.done(reply_id, "Let me check.")
        await until(lambda: reply_id not in session._replies, "the reply did not end")

        [call] = recorder.calls
        output = llm.FunctionCallOutput(
            call_id=call.call_id, name=call.name, output="sunny", is_error=False
        )
        await session._append_items([output])
        session._generate_reply()
        await fish.wait_reply(2)

    kinds = [item.type for item in writer.requests[-1].items if item.type != "message"]
    assert kinds == ["function_call", "function_call_output"]
    said = [i for i in writer.requests[-1].items if i.type != "message" or i.role != "system"]
    assert [i.type for i in said] == ["message", "message", "function_call", "function_call_output"]
    assert said[1].text_content == "Let me check."  # type: ignore[union-attr]


async def test_generate_reply_follows_its_instructions() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, "Hello!") as (session, _, writer):
        session._generate_reply(instructions="Greet the user.")
        await fish.wait_reply()

    last = writer.requests[0].items[-1]
    assert isinstance(last, llm.ChatMessage) and last.role == "system"
    assert last.text_content == "Greet the user."


async def test_the_llm_is_told_the_instructions_and_fish_audio_text_rules() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, "Hello!") as (session, _, writer):
        session._generate_reply()
        await fish.wait_reply()

    system = writer.requests[0].items[0]
    assert isinstance(system, llm.ChatMessage) and system.role == "system"
    assert (system.text_content or "").startswith("Answer.\n\nYour replies are spoken aloud")
    assert "twenty five" in (system.text_content or "")


async def test_a_context_update_cancels_a_held_reply() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, ["Held.", "Fresh."]) as (session, _, _):
        await fish.eager()
        await fish.wait_reply()
        await session._append_items([llm.ChatMessage(role="user", content=["typed"])])
        await until(lambda: fish.sent("reply.cancel"), "the held reply was not cancelled")


# -- asides ------------------------------------------------------------------------------


async def test_an_aside_is_not_answered() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, ["Held."]) as (_, recorder, writer):
        await fish.eager(text="hold on")
        await fish.wait_reply()
        await fish.commit(text="hold on", kind="aside")
        await until(lambda: fish.sent("reply.cancel"), "the held reply was not cancelled")
        await asyncio.sleep(0.2)

    assert len(writer.requests) == 1
    assert [u for u in recorder.user if u.is_final] == []


async def test_an_aside_over_a_reply_is_answered_after_it_when_asked_for() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    replies = ["It is sunny, warm and dry.", "Paris too."]
    async with _session(fish, replies, answer_asides=True) as (_, _, writer):
        await fish.commit()
        reply_id = await fish.wait_reply()
        await fish.send("reply.started", reply_id=reply_id)
        await fish.send("audio", data=_sound(40))
        await fish.commit(text="and in Paris", turn_id="t1", kind="aside")
        await fish.done(reply_id, "It is sunny, warm and dry.")
        second = await fish.wait_reply(2)

        assert fish.reply_text(second) == "Paris too."
        assert _said(writer)[-1] == ("user", "and in Paris")


async def test_a_backchannel_over_a_reply_is_ignored() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    async with _session(fish, ["It is sunny."], answer_asides=True) as (_, _, writer):
        await fish.commit()
        reply_id = await fish.wait_reply()
        await fish.send("reply.started", reply_id=reply_id)
        await fish.send("turn.backchannel", text="mm-hm")
        await fish.commit(text="mm-hm", turn_id="t1", kind="aside")
        await fish.done(reply_id, "It is sunny.")
        await asyncio.sleep(0.3)

    assert len(writer.requests) == 1


# -- in a voice session ------------------------------------------------------------------


async def test_a_reply_is_one_message_in_the_voice_session() -> None:
    """The last words Fish reports after the reply's sound ended still land in its message.

    https://github.com/livekit/agents/pull/9062
    """
    fish = _Fish()
    async with _server(fish) as base_url:
        model = ConverseModel(
            llm=FakeLLM(["Hello there, how are you?"]), api_key="k", base_url=base_url
        )
        session = VoiceSession(llm=model, vad=None)
        session.output.audio = FakeAudioOutput()
        await session.start(Agent(instructions="Greet."), room=None)
        await until(lambda: fish.connections and fish.sent("session.start"), "no session.start")
        try:
            session.generate_reply()
            reply_id = await fish.wait_reply()
            await fish.speak(reply_id, "Hello there, how are you?", heard_lag_ms=400)
            await until(
                lambda: [
                    m
                    for m in session.history.items
                    if m.type == "message" and m.role == "assistant"
                ],
                "no assistant message",
                timeout=5,
            )
            await asyncio.sleep(0.5)
            said = [
                m.text_content
                for m in session.history.items
                if m.type == "message" and m.role == "assistant"
            ]
            assert said == ["Hello there, how are you?"]
        finally:
            await session.aclose()
            await model.aclose()


async def test_a_tool_result_is_answered_in_the_voice_session() -> None:
    """https://github.com/livekit/agents/pull/9062"""
    fish = _Fish()
    writer = FakeLLM([tool_call("lookup", city="Paris"), "It is sunny in Paris."])
    async with _server(fish) as base_url:
        model = ConverseModel(llm=writer, api_key="k", base_url=base_url)
        session = VoiceSession(llm=model, vad=None)
        session.output.audio = FakeAudioOutput()
        await session.start(Agent(instructions="Answer.", tools=[lookup]), room=None)
        await until(lambda: fish.connections and fish.sent("session.start"), "no session.start")
        try:
            await fish.commit()
            second = await fish.wait_reply(1)
            assert fish.reply_text(second) == "It is sunny in Paris."
        finally:
            await session.aclose()
            await model.aclose()

    outputs = [i for i in writer.requests[1].items if isinstance(i, llm.FunctionCallOutput)]
    assert [o.output for o in outputs] == ["sunny in Paris"]


# -- options and helpers -----------------------------------------------------------------


def test_backchannel_strength_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConverseModel(llm=FakeLLM(), api_key="k", backchannel_strength=11)


def test_playback_delay_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConverseModel(llm=FakeLLM(), api_key="k", playback_delay_ms=2001)


def test_the_model_is_named_after_live_3() -> None:
    model = ConverseModel(llm=FakeLLM(), api_key="k")
    assert (model.provider, model.model) == ("fishaudio", "live-3")


def test_split_utf8_respects_the_byte_limit() -> None:
    pieces = _split_utf8("héllo wörld" * 10, 7)
    assert "".join(pieces) == "héllo wörld" * 10
    assert all(len(p.encode()) <= 7 for p in pieces)


def test_text_rules_prompt_follows_the_session_rules() -> None:
    prompt = _text_rules_prompt(
        {"numbers": "spoken", "ack_in_t": False, "avoid": ["colon", "semicolon", "spaced_dash"]}
    )
    assert "twenty five" in prompt
    assert "acknowledgement" in prompt
    assert "colon after a word" in prompt and "semicolons" in prompt and "dashes" in prompt
