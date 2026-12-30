"""Fish Audio realtime STT: its sessions, turns and wire messages, against a local peer."""

from __future__ import annotations

from typing import Any

import msgpack
import pytest

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, _core, stt
from livekit.agents.stt import SpeechEvent, SpeechEventType
from livekit.plugins.fishaudio import STT
from tests.fakes import until
from tests.plugins.conftest import Close, Connection, Frame, WsPeer

NO_RETRY = APIConnectOptions(max_retry=0)
# Any: decoded msgpack, indexed by Fish Audio's documented shape
Message = dict[str, Any]


def _pack(message: Message) -> bytes:
    packed: bytes = msgpack.packb(message, use_bin_type=True)
    return packed


def _sent(connection: Connection) -> list[Message]:
    return [msgpack.unpackb(m, raw=False) for m in connection.received if isinstance(m, bytes)]


def _types(connection: Connection) -> list[str]:
    return [m["type"] for m in _sent(connection)]


def _answer_audio_done(_connection: Connection, message: str | bytes) -> list[Frame]:
    """Fish Audio's end of a session: session_done, then close 1000."""
    if isinstance(message, bytes) and msgpack.unpackb(message, raw=False)["type"] == "audio_done":
        return [_pack({"type": "session_done", "stats": {"audio_ms": 0, "turns": 0}}), Close(1000)]
    return []


@pytest.fixture
def fish(ws_peer: WsPeer) -> WsPeer:
    ws_peer.reply = _answer_audio_done
    return ws_peer


def _model(peer: WsPeer, **options: Any) -> STT:  # Any: STT's keyword options
    return STT(api_key="key", base_url=peer.url, **options)


def _audio(ms: int, sample_rate: int = 16000) -> rtc.AudioFrame:
    samples = sample_rate * ms // 1000
    return rtc.AudioFrame(b"\x00\x00" * samples, sample_rate, 1, samples)


async def _events(stream: stt.RecognizeStream) -> list[SpeechEvent]:
    return [e async for e in stream if e.type != SpeechEventType.RECOGNITION_USAGE]


def _committed(text: str = "Hi there.", turn_index: int = 0, **fields: object) -> Message:
    return {
        "type": "committed",
        "turn_index": turn_index,
        "text": text,
        "words": [
            {"text": "Hi", "start_ms": 100, "end_ms": 300},
            {"text": "there.", "start_ms": 320, "end_ms": 700},
        ],
        "language_code": "en",
        "audio_start_ms": 100,
        "audio_end_ms": 1400,
        "reason": "eot",
        "degraded": False,
        "user_turn": True,
        "turn_kind": "user",
        **fields,
    }


def _degraded(text: str) -> Message:
    """A commit whose final pass failed: no words."""
    message = _committed(text, degraded=True)
    del message["words"]
    return message


async def _session(
    peer: WsPeer, model: STT, *server: Message, audio_ms: int = 20
) -> tuple[list[SpeechEvent], Connection]:
    """One stream: audio, then the server's messages once the audio arrived, then the end of the
    audio. Every event it produced, and its connection."""
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(audio_ms))
    connection = await peer.connected()
    await until(lambda: "audio" in _types(connection), "the audio arrives")
    await peer.send(*[_pack(m) for m in server])
    stream.end_input()
    events = await _events(stream)
    await model.aclose()
    return events, connection


async def test_config_audio_and_session_end_follow_the_wire_protocol(fish: WsPeer) -> None:
    """The config goes first; audio goes in 20 ms msgpack chunks; a flush finalizes the turn and
    the end of the audio ends the session, which ends the stream once session_done came."""
    model = _model(fish, turn_detection_mode="manual", keyterms=["LiveKit"])
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(30))
    stream.end_input()  # flushes first
    assert await _events(stream) == []
    await model.aclose()

    [connection] = fish.connections
    headers = connection.request.headers
    assert headers["Authorization"] == "Bearer key"
    assert headers["model"] == "transcribe-stream-2"
    assert headers["User-Agent"].startswith("livekit-plugins-fishaudio/")
    assert connection.request.path == "/v1/asr/realtime"

    config, *rest = _sent(connection)
    assert config == {
        "type": "config",
        "protocol_version": 1,
        "audio": {"format": "pcm_s16le", "sample_rate": 16000, "channels": 1},
        "turn_detection": {"mode": "manual"},
        "results": {
            "drafts": True,
            "ignore_timestamps": False,
            "diarize": False,
            "tag_audio_events": False,
        },
        "context": {"terms": ["LiveKit"]},
    }
    assert [m["type"] for m in rest] == ["audio", "audio", "finalize", "audio_done"]
    assert [len(m["data"]) for m in rest[:2]] == [640, 320]


async def test_auto_mode_speech_starts_when_the_user_takes_the_turn(fish: WsPeer) -> None:
    """In auto mode, a turn is the user's speech only from user_turn_taken: the draft heard
    before it is replayed then, the eager end of turn is a preflight, and the commit is the final
    with its word timings."""
    events, _ = await _session(
        fish,
        _model(fish),
        {"type": "speech_start", "turn_index": 0, "audio_ms": 100},
        {"type": "draft", "turn_index": 0, "text": "Hi", "settled_text": ""},
        {"type": "user_turn_taken", "turn_index": 0, "audio_ms": 300},
        {"type": "draft", "turn_index": 0, "text": "Hi there", "language_code": "en"},
        {"type": "eager_end_of_turn", "turn_index": 0, "text": "Hi there."},
        _committed(),
    )

    assert [(e.type, e.alternatives[0].text if e.alternatives else None) for e in events] == [
        (SpeechEventType.START_OF_SPEECH, None),
        (SpeechEventType.INTERIM_TRANSCRIPT, "Hi"),
        (SpeechEventType.INTERIM_TRANSCRIPT, "Hi there"),
        (SpeechEventType.PREFLIGHT_TRANSCRIPT, "Hi there."),
        (SpeechEventType.FINAL_TRANSCRIPT, "Hi there."),
        (SpeechEventType.END_OF_SPEECH, None),
    ]
    final = events[4].alternatives[0]
    # on the stream's timeline, which starts as its first attempt does
    assert (final.start_time, final.end_time) == pytest.approx((0.1, 0.7), abs=0.01)
    assert final.words is not None
    assert [(w.text, w.start_time, w.end_time) for w in final.words] == [
        ("Hi", pytest.approx(0.1, abs=0.01), pytest.approx(0.3, abs=0.01)),
        ("there.", pytest.approx(0.32, abs=0.01), pytest.approx(0.7, abs=0.01)),
    ]


async def test_auto_mode_ignores_turns_that_are_not_the_users(fish: WsPeer) -> None:
    """Noise or another voice: a turn Fish Audio commits as no user turn starts no speech."""
    events, _ = await _session(
        fish,
        _model(fish),
        {"type": "speech_start", "turn_index": 0, "audio_ms": 100},
        {"type": "draft", "turn_index": 0, "text": "the TV", "settled_text": ""},
        _committed("the TV", user_turn=False, turn_kind="other"),
    )

    assert events == []


async def test_vad_mode_starts_the_speech_at_speech_start(fish: WsPeer) -> None:
    events, _ = await _session(
        fish,
        _model(fish, turn_detection_mode="vad"),
        {"type": "speech_start", "turn_index": 0, "audio_ms": 100},
        {"type": "draft", "turn_index": 0, "text": "Hi", "settled_text": ""},
        _committed(),
    )

    assert [e.type for e in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]


async def test_a_degraded_commit_takes_the_turns_bounds(fish: WsPeer) -> None:
    """A commit whose final pass failed has no words: its times are the turn's."""
    events, _ = await _session(
        fish,
        _model(fish, turn_detection_mode="vad"),
        {"type": "speech_start", "turn_index": 0, "audio_ms": 100},
        _degraded("Hi there"),
    )

    [final] = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    data = final.alternatives[0]
    assert (data.text, data.words) == ("Hi there", None)
    assert (data.start_time, data.end_time) == pytest.approx((0.1, 1.4), abs=0.01)


async def test_a_recoverable_error_keeps_the_session(fish: WsPeer) -> None:
    events, _ = await _session(
        fish,
        _model(fish, turn_detection_mode="vad"),
        {"type": "speech_start", "turn_index": 0, "audio_ms": 100},
        {
            "type": "error",
            "code": 500,
            "error_type": "engine_error",
            "message": "final pass failed",
            "request_id": "r_1",
            "recoverable": True,
        },
        _degraded("Hi"),
    )

    assert [e.type for e in events][-2:] == [
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]


async def test_a_refused_session_fails_by_its_status(fish: WsPeer) -> None:
    """An invalid config is refused for good: no retry would fix it."""
    model = _model(fish)
    stream = model.stream(conn_options=APIConnectOptions(max_retry=2))
    stream.push_frame(_audio(20))
    await fish.connected()
    refusal = {
        "type": "error",
        "code": 400,
        "error_type": "invalid_config",
        "message": "bad config",
        "request_id": "r_1",
        "recoverable": False,
    }
    await fish.send(_pack(refusal), Close(4400))

    with pytest.raises(APIStatusError) as refused:
        await _events(stream)
    await model.aclose()

    assert (refused.value.status_code, refused.value.kind) == (400, "invalid_request")
    assert len(fish.connections) == 1


# Catches: Fish Audio's restart close (1012) failing the attempt, which spends a retry (and fails a
# session's stream), instead of opening a new session that carries the conversation on.
@pytest.mark.parametrize("commit_first", [True, False], ids=["commit-first", "error-first"])
async def test_a_server_restart_opens_a_new_session_with_the_conversation(
    fish: WsPeer, commit_first: bool
) -> None:
    model = _model(fish, turn_detection_mode="vad")
    model._push_conversation_item("assistant", "What time?")
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(1000))
    first = await fish.connected()
    await until(lambda: "audio" in _types(first), "the audio arrives")

    restarting = {
        "type": "error",
        "code": 503,
        "error_type": "server_restarting",
        "message": "restarting",
        "request_id": "r_1",
        "recoverable": True,
    }
    committed = _pack(_committed("Seven thirty."))
    server: list[Frame] = [_pack({"type": "speech_start", "turn_index": 0, "audio_ms": 100})]
    if commit_first:
        server += [committed, _pack(restarting)]
    else:
        server += [_pack(restarting), committed]
    await fish.send(*server, Close(1012))

    second = await fish.connected(2)
    await until(lambda: _sent(second), "the new session's config")
    assert _sent(second)[0]["context"]["history"] == [
        {"role": "assistant", "text": "What time?"},
        {"role": "user", "text": "Seven thirty."},
    ]

    # the new session's times continue the stream's timeline
    stream.push_frame(_audio(20))
    await until(lambda: "audio" in _types(second), "the audio arrives on the new session")
    await fish.send(
        _pack({"type": "speech_start", "turn_index": 0, "audio_ms": 0}),
        _pack(_committed("Thanks.")),
        connection=1,
    )
    stream.end_input()
    events = await _events(stream)
    await model.aclose()

    finals = [e.alternatives[0] for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [f.text for f in finals] == ["Seven thirty.", "Thanks."]
    assert finals[1].start_time == pytest.approx(1.1, abs=0.01)
    assert len(fish.connections) == 2


async def test_a_restart_before_any_speech_fails_the_attempt(fish: WsPeer) -> None:
    """A session restarted before it recognized anything is not reopened at once: the attempt
    fails, retryable, so its retry waits."""
    model = _model(fish)
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(20))
    await fish.connected()
    restarting = {
        "type": "error",
        "code": 503,
        "error_type": "server_restarting",
        "message": "restarting",
        "request_id": "r_1",
        "recoverable": True,
    }
    await fish.send(_pack(restarting), Close(1012))

    with pytest.raises(APIConnectionError) as failed:
        await _events(stream)
    await model.aclose()

    assert failed.value.retryable


# Catches: the end of Fish Audio's maximum session length (close 4413, an HTTP 413) failing the
# stream for good.
async def test_a_session_at_its_maximum_duration_opens_a_new_one(fish: WsPeer) -> None:
    model = _model(fish)
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(20))
    await fish.connected()
    exceeded = {
        "type": "error",
        "code": 413,
        "error_type": "max_duration_exceeded",
        "message": "max duration",
        "request_id": "r_1",
        "recoverable": False,
    }
    await fish.send(_pack(exceeded), Close(4413))

    second = await fish.connected(2)
    await until(lambda: _sent(second), "the new session's config")
    stream.end_input()
    assert await _events(stream) == []
    await model.aclose()


# Catches: a flush with no open turn, which Fish Audio ignores, owing a reply: the stream then
# fails with a read timeout while the user stays silent.
async def test_a_flush_without_an_open_turn_owes_nothing(fish: WsPeer) -> None:
    model = _model(fish)
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(20))
    stream.flush()
    connection = await fish.connected()
    await until(lambda: "finalize" in _types(connection), "the finalize")

    _core.skip_host_time(11)  # past the 10 s read timeout
    stream.push_frame(_audio(20))
    await until(lambda: _types(connection).count("audio") == 2, "the stream still sends")
    stream.end_input()
    assert await _events(stream) == []
    await model.aclose()


async def test_options_and_context_reach_the_open_session(fish: WsPeer) -> None:
    """Option updates, session keyterms and the agent's replies go to the open session; the
    user's own lines are not sent, since Fish Audio adds committed turns itself."""
    model = _model(fish, keyterms=["LiveKit"])
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(20))
    connection = await fish.connected()
    await until(lambda: "audio" in _types(connection), "the audio arrives")

    model.update_options(silence_timeout_ms=4000, eager_eot=False)
    model._update_session_keyterms(["Fish Audio", "LiveKit"])
    model._push_conversation_item("user", "hello")
    model._push_conversation_item("assistant", "How can I help?")
    stream.push_frame(_audio(20))
    await until(lambda: "context_add" in _types(connection), "the context")
    stream.end_input()
    await _events(stream)
    await model.aclose()

    controls = [m for m in _sent(connection) if m["type"] in ("configure", "context_add")]
    assert controls == [
        {"type": "configure", "turn_detection": {"eager": False, "silence_timeout_ms": 4000}},
        {"type": "configure", "context": {"terms": ["LiveKit", "Fish Audio"]}},
        {"type": "context_add", "items": [{"role": "assistant", "text": "How can I help?"}]},
    ]


async def test_keyterms_fish_audio_would_reject_are_dropped(fish: WsPeer) -> None:
    """An invalid config ends the session: blank, repeated and over-long terms are dropped and
    the list is cut to 100."""
    terms = [" LiveKit ", "LiveKit", "", "x" * 33, *map(str, range(120))]

    _, connection = await _session(fish, _model(fish, keyterms=terms))

    sent = _sent(connection)[0]["context"]["terms"]
    assert sent == ["LiveKit", *map(str, range(99))]


def test_options_fish_audio_would_reject_are_refused() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        STT(api_key="key", sample_rate=11025)
    with pytest.raises(ValueError, match="between 3000 and 60000"):
        STT(api_key="key", silence_timeout_ms=1000)
    STT(api_key="key", turn_detection_mode="vad", silence_timeout_ms=1000)


# Catches: the session's word that the agent speaks not reaching Fish Audio, or reaching it
# repeated: an "mm-hm" over the agent then takes the turn and cuts the reply.
async def test_the_agent_speaking_reaches_the_open_session_on_each_change(fish: WsPeer) -> None:
    model = _model(fish)
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(20))
    connection = await fish.connected()
    await until(lambda: "audio" in _types(connection), "the audio arrives")

    # as the session's core calls it
    model._core_agent_speaking(True)
    model._core_agent_speaking(True)
    stream.push_frame(_audio(20))
    model._core_agent_speaking(False)
    await until(lambda: _types(connection).count("agent_speaking") == 2, "both changes")
    stream.end_input()
    await _events(stream)
    await model.aclose()

    told = [m for m in _sent(connection) if m["type"] == "agent_speaking"]
    assert told == [
        {"type": "agent_speaking", "speaking": True},
        {"type": "agent_speaking", "speaking": False},
    ]


# Catches: a new Fish Audio session (a restart, the maximum duration, a new stream) assuming
# the agent is silent while it still speaks.
async def test_a_new_session_hears_that_the_agent_still_speaks(fish: WsPeer) -> None:
    model = _model(fish)
    model._update_agent_speaking(True)
    stream = model.stream(conn_options=NO_RETRY)
    stream.push_frame(_audio(20))
    first = await fish.connected()
    await until(lambda: "audio" in _types(first), "the audio arrives")
    assert _types(first)[:2] == ["config", "agent_speaking"]

    exceeded = {
        "type": "error",
        "code": 413,
        "error_type": "max_duration_exceeded",
        "message": "max duration",
        "request_id": "r_1",
        "recoverable": False,
    }
    await fish.send(_pack(exceeded), Close(4413))
    second = await fish.connected(2)
    stream.push_frame(_audio(20))
    await until(lambda: "audio" in _types(second), "the audio arrives on the new session")
    assert _sent(second)[1] == {"type": "agent_speaking", "speaking": True}

    # once silent, a new session is told nothing
    model._update_agent_speaking(False)
    await until(lambda: "agent_speaking" in _types(second)[2:], "the end of the speech")
    stream.end_input()
    await _events(stream)
    later = model.stream(conn_options=NO_RETRY)
    later.push_frame(_audio(20))
    third = await fish.connected(3)
    await until(lambda: "audio" in _types(third), "the audio arrives on the next stream")
    later.end_input()
    await _events(later)
    await model.aclose()
    assert "agent_speaking" not in _types(third)
