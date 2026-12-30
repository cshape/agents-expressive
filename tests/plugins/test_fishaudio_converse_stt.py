"""ConverseModel with an STT of the user's own: Fish Audio decides the turns, the STT the words.

https://github.com/livekit/agents/pull/9433
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    inference,
    llm,
    stt,
)
from livekit.agents.metrics import STTMetrics
from livekit.agents.types import TranscriptChunk
from livekit.plugins.fishaudio.realtime import ConverseModel, turn_transcriber
from livekit.plugins.fishaudio.realtime.turn_transcriber import TurnTranscriber
from tests.fakes import FakeLLM, Hang, until

from .test_fishaudio_converse import _QUESTION, SAMPLE_RATE, _Fish, _session, _sound

_ANSWER = "We open at nine."


# -- fake STTs ---------------------------------------------------------------------------


class _WordStream(stt.RecognizeStream):
    """Takes audio until told to fail; what it heard is what the test sends."""

    def __init__(self, provider: _WordSTT, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=provider, conn_options=conn_options)
        self.failure = asyncio.Event()
        self.audio = bytearray()

    async def _run(self) -> None:
        async def read() -> None:
            async for item in self.input:
                if isinstance(item, rtc.AudioFrame):
                    self.audio += item.data.tobytes()

        reading = asyncio.create_task(read())
        try:
            await self.failure.wait()
        finally:
            reading.cancel()
        raise APIConnectionError("the STT is down")


class _WordSTT(stt.STT):
    """Streams whatever words a test gives it, timed from the start of the audio."""

    def __init__(self, *, interim_results: bool = True) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=interim_results,
                aligned_transcript="word",
                offline_recognize=False,
            )
        )
        self.streams: list[_WordStream] = []

    async def _recognize_impl(self, buffer: Any, **_: Any) -> stt.SpeechEvent:
        raise NotImplementedError

    def stream(self, *, conn_options: APIConnectOptions, **_: Any) -> _WordStream:
        self.streams.append(_WordStream(self, conn_options))
        return self.streams[-1]

    def hear(
        self,
        text: str,
        start: float,
        end: float,
        *,
        final: bool = False,
        event_type: stt.SpeechEventType = stt.SpeechEventType.INTERIM_TRANSCRIPT,
    ) -> None:
        pieces = text.split()
        length = (end - start) / len(pieces)
        words = [
            TranscriptChunk(piece, start_time=start + i * length, end_time=start + (i + 1) * length)
            for i, piece in enumerate(pieces)
        ]
        speech = stt.SpeechData(
            language=LanguageCode("en"), text=text, start_time=start, end_time=end, words=words
        )
        if final:
            event_type = stt.SpeechEventType.FINAL_TRANSCRIPT
        self.streams[-1].send(stt.SpeechEvent(type=event_type, alternatives=[speech]))

    def hear_untimed(self, text: str, start: float, end: float) -> None:
        speech = stt.SpeechData(
            language=LanguageCode("en"), text=text, start_time=start, end_time=end
        )
        event_type = stt.SpeechEventType.INTERIM_TRANSCRIPT
        self.streams[-1].send(stt.SpeechEvent(type=event_type, alternatives=[speech]))

    def signal(self, event_type: stt.SpeechEventType) -> None:
        usage = None
        if event_type == stt.SpeechEventType.RECOGNITION_USAGE:
            usage = stt.RecognitionUsage(audio_duration=1.0)
        self.streams[-1].send(stt.SpeechEvent(type=event_type, recognition_usage=usage))


class _SegmentSTT(stt.STT):
    """Recognizes a whole turn at once, and keeps the audio of each request."""

    def __init__(self, *texts: str | BaseException, delay: float = 0.0) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        # one per request, the last one again once the others are used up
        self.texts = list(texts) or [_QUESTION]
        self.delays = [delay]
        self.segments: list[bytes] = []

    async def _recognize_impl(self, buffer: Any, **_: Any) -> stt.SpeechEvent:
        frames = buffer if isinstance(buffer, list) else [buffer]
        self.segments.append(b"".join(f.data.tobytes() for f in frames))
        delay = self.delays.pop(0) if len(self.delays) > 1 else self.delays[0]
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        await asyncio.sleep(delay)
        if isinstance(text, BaseException):
            raise text
        speech = stt.SpeechData(language=LanguageCode("en"), text=text, confidence=1.0)
        return stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[speech])


def _silence(ms: int) -> bytes:
    return bytes(SAMPLE_RATE * 2 * ms // 1000)


async def _settle() -> None:
    await asyncio.sleep(0.05)


# -- the transcriber on its own ----------------------------------------------------------


class _Turns:
    """A transcriber, given turns as the session gives them."""

    def __init__(self, user_stt: stt.STT, conn_options: APIConnectOptions | None = None) -> None:
        self.errors: list[Exception] = []
        self.transcriber: TurnTranscriber = turn_transcriber.create_turn_transcriber(
            user_stt,
            sample_rate=SAMPLE_RATE,
            conn_options=conn_options or APIConnectOptions(max_retry=0, retry_interval=0.05),
            on_error=self.errors.append,
        )

    async def start(self) -> None:
        self.transcriber.restart()
        await _settle()

    async def commit(self, start_ms: int, end_ms: int) -> str:
        """The words of a committed turn, as the session takes them."""
        text = await self.transcriber.transcribe(start_ms, end_ms)
        latest = self.transcriber.latest(start_ms, end_ms)
        self.transcriber.end_turn(end_ms)
        return latest if latest is not None else text


@pytest.fixture
async def words() -> Any:
    user_stt = _WordSTT()
    turns = _Turns(user_stt)
    await turns.start()
    try:
        yield user_stt, turns
    finally:
        await turns.transcriber.aclose()


@pytest.fixture
def quick_catch_up(monkeypatch: pytest.MonkeyPatch) -> None:
    # how long a streaming STT may be late with the last word, cut short for the test
    monkeypatch.setattr(turn_transcriber, "_CATCH_UP_TIMEOUT", 0.1)


async def test_turn_waits_for_a_late_word(words: Any) -> None:
    user_stt, turns = words
    user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
    user_stt.hear("What time do you", 1.0, 1.7)

    turn = asyncio.ensure_future(turns.commit(1000, 2100))
    await _settle()
    assert not turn.done()
    user_stt.hear(_QUESTION, 1.0, 2.0)
    assert await turn == _QUESTION


async def test_turn_goes_ahead_without_words_that_never_come(words: Any) -> None:
    user_stt, turns = words
    user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
    user_stt.hear("What time", 1.0, 1.4)

    assert await turns.commit(1000, 2100) == "What time"


async def test_speech_the_stt_already_ended_is_not_waited_for(words: Any) -> None:
    user_stt, turns = words
    user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
    user_stt.hear(_QUESTION, 1.0, 1.6, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
    await _settle()

    assert await asyncio.wait_for(turns.commit(1000, 2100), 0.1) == _QUESTION


@pytest.mark.parametrize("start_ms", [0, 300])
async def test_first_words_of_the_call_are_waited_for(words: Any, start_ms: int) -> None:
    user_stt, turns = words
    # the STT is still connecting, and has not said a thing
    turn = asyncio.ensure_future(turns.commit(start_ms, 1200))
    await asyncio.sleep(0.3)
    user_stt.hear("Hello?", 0.3, 0.7)

    assert await turn == "Hello?"


async def test_end_of_earlier_speech_is_not_the_end_of_a_quick_answer(words: Any) -> None:
    user_stt, turns = words
    user_stt.hear("Hello.", 5.0, 5.4, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
    await _settle()
    assert await turns.commit(5000, 5900) == "Hello."

    turn = asyncio.ensure_future(turns.commit(6100, 6800))
    await asyncio.sleep(0.3)
    user_stt.hear("Yes.", 6.1, 6.4)
    assert await turn == "Yes."


async def test_words_after_a_long_pause_are_waited_for(words: Any) -> None:
    user_stt, turns = words
    user_stt.hear("A table for two", 1.0, 2.0, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
    await _settle()

    turn = asyncio.ensure_future(turns.commit(1000, 4600))
    await asyncio.sleep(0.3)
    user_stt.hear("at eight.", 3.5, 4.0)
    assert await turn == "A table for two at eight."


async def test_words_belong_to_one_turn_only(words: Any) -> None:
    user_stt, turns = words
    user_stt.hear("Hello.", 1.0, 1.4)
    assert await turns.commit(1000, 1500) == "Hello."
    # the STT has not ended the speech, so its transcript still holds the first turn
    user_stt.hear(f"Hello. {_QUESTION}", 1.0, 3.4)

    assert await turns.commit(1900, 3500) == _QUESTION


async def test_corrected_words_of_an_earlier_turn_do_not_move_the_next_one(words: Any) -> None:
    user_stt, turns = words
    user_stt.hear("It is five five five.", 1.0, 2.0)
    assert await turns.commit(1000, 2100) == "It is five five five."
    # five words became three, of half a second each
    user_stt.hear("It is 555. Can you call me?", 0.8, 4.3, final=True)

    assert await turns.commit(2600, 4400) == "Can you call me?"


async def test_newest_part_of_an_utterance_does_not_replace_all_of_it(words: Any) -> None:
    user_stt, turns = words
    user_stt.hear("A table for two at eight.", 1.0, 3.0)
    user_stt.hear("at eight.", 2.4, 3.0, event_type=stt.SpeechEventType.PREFLIGHT_TRANSCRIPT)
    await _settle()

    assert await turns.commit(1000, 3100) == "A table for two at eight."


async def test_words_too_late_for_their_turn_are_not_lost(words: Any) -> None:
    user_stt, turns = words
    assert await turns.commit(1000, 2000) == ""
    # one utterance to the STT, first heard of when its first half was already committed
    user_stt.hear("For two, at eight.", 1.0, 3.4, final=True)
    assert await turns.commit(2400, 3500) == "For two, at eight."
    user_stt.hear("Thanks.", 5.0, 5.4, final=True)

    assert await turns.commit(5000, 5500) == "Thanks."


async def test_interim_words_without_times_are_used_if_the_final_ones_are_late(
    words: Any,
) -> None:
    user_stt, turns = words
    user_stt.hear_untimed(_QUESTION, 0.0, 0.0)
    assert await turns.commit(2000, 3500) == _QUESTION

    # the late transcript belongs to the turn that is over
    user_stt.hear(_QUESTION, 2.0, 3.0, final=True)
    user_stt.hear("For lunch.", 4.0, 4.5, final=True)
    assert await turns.commit(3900, 4600) == "For lunch."


async def test_first_word_the_stt_places_too_early_is_kept(words: Any) -> None:
    user_stt, turns = words
    # "What" and "is" are over by 2.4 s
    user_stt.hear(_QUESTION, 1.0, 4.5)

    assert await turns.commit(3800, 4600) == _QUESTION


async def test_speech_over_before_the_turn_is_left_out(words: Any) -> None:
    user_stt, turns = words
    # an echo of the agent, which Fish Audio did not take for the user
    user_stt.hear("Thanks for calling.", 2.0, 3.0, final=True)
    user_stt.hear(_QUESTION, 3.8, 4.8)

    assert await turns.commit(3400, 4900) == _QUESTION


async def test_turns_are_told_apart_without_the_times_of_single_words(words: Any) -> None:
    user_stt, turns = words
    user_stt.hear_untimed("Hello.", 0.0, 1.4)
    assert await turns.commit(1000, 1500) == "Hello."
    user_stt.hear_untimed(f"Hello. {_QUESTION}", 0.0, 3.4)

    assert await turns.commit(1900, 3500) == _QUESTION


@pytest.mark.parametrize(
    ("heard", "corrected", "is_same"),
    [
        ("whats new", "What's new?", True),
        ("any one", "anyone", True),
        ("five", "nine", False),
        ("set it to 15", "Set it to 15.", True),
        ("set it to 15", "Set it to 1.5.", False),
        ("set it to 5", "Set it to -5.", False),
        ("set it to 5", "Set it to 5%.", False),
        # these differ in a vowel sign and in a tone mark only
        ("की", "का", False),
        ("ไม่", "ไม้", False),
    ],
)
def test_only_punctuation_spacing_and_case_leave_the_words_the_same(
    heard: str, corrected: str, is_same: bool
) -> None:
    assert turn_transcriber.same_words(heard, corrected) is is_same


async def test_stt_stream_that_hears_nothing_is_replaced(quick_catch_up: None) -> None:
    user_stt = _WordSTT()
    turns = _Turns(user_stt, APIConnectOptions(max_retry=3, retry_interval=0.05))
    await turns.start()
    # usage is counted from the audio sent, so it does not show that the STT answers
    user_stt.signal(stt.SpeechEventType.RECOGNITION_USAGE)
    await turns.commit(0, 1000)
    assert len(user_stt.streams) == 1
    user_stt.signal(stt.SpeechEventType.RECOGNITION_USAGE)
    await turns.commit(3000, 4000)
    await _settle()
    assert len(user_stt.streams) == 2

    user_stt.hear(_QUESTION, 7.0, 8.0)
    assert await turns.commit(7000, 8100) == _QUESTION
    assert turns.errors == []
    await turns.transcriber.aclose()


async def test_noises_between_turns_do_not_replace_the_stt_stream(
    words: Any, quick_catch_up: None
) -> None:
    user_stt, turns = words
    for index in range(3):
        await turns.commit(index * 6000, index * 6000 + 1000)
        start = index * 6 + 3
        user_stt.hear("Hello?", start, start + 0.4, final=True)
        assert await turns.commit(start * 1000, start * 1000 + 500) == "Hello?"

    assert len(user_stt.streams) == 1


async def test_noises_the_stt_reports_do_not_replace_its_stream(
    words: Any, quick_catch_up: None
) -> None:
    user_stt, turns = words
    for index in range(4):
        user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
        user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
        await turns.commit(index * 3000, index * 3000 + 1000)

    assert len(user_stt.streams) == 1


async def test_stt_that_never_hears_anything_is_reported(quick_catch_up: None) -> None:
    user_stt = _WordSTT()
    turns = _Turns(user_stt, APIConnectOptions(max_retry=1, retry_interval=0.05))
    await turns.start()

    for index in range(20):
        user_stt.signal(stt.SpeechEventType.RECOGNITION_USAGE)
        await turns.commit(index * 3000, index * 3000 + 1000)
        await _settle()
        if index == 2:
            assert turns.errors == []
    await turns.transcriber.aclose()

    # they may all have been noises: the session decides that this is no failure
    assert len(turns.errors) == 9
    assert all(isinstance(e, turn_transcriber.SilentSTTError) for e in turns.errors)


async def test_stt_stream_that_fails_is_reported_and_replaced(words: Any) -> None:
    user_stt, turns = words
    user_stt.streams[0].failure.set()
    await until(lambda: len(user_stt.streams) == 2, "the stream was not replaced")

    assert [type(e) for e in turns.errors] == [APIConnectionError]
    user_stt.hear(_QUESTION, 1.0, 2.0)
    assert await turns.commit(1000, 2100) == _QUESTION


async def test_dropped_stt_stream_is_replaced_without_an_error() -> None:
    user_stt = _WordSTT()
    turns = _Turns(user_stt, APIConnectOptions(max_retry=3, retry_interval=0.05))
    await turns.start()

    user_stt.hear("A table for two", 1.0, 2.0)
    await _settle()
    user_stt.streams[0].failure.set()
    await until(lambda: len(user_stt.streams) == 2, "the stream was not replaced")
    # what the first stream heard was not final, and is not what this one corrects
    user_stt.hear("at eight.", 2.4, 3.0)

    assert await turns.commit(1000, 3100) == "A table for two at eight."
    assert turns.errors == []
    await turns.transcriber.aclose()


async def test_replaced_stt_stream_counts_on_from_the_audio_that_was_sent(words: Any) -> None:
    user_stt, turns = words
    for _ in range(150):
        turns.transcriber.push_audio(_silence(20))
    assert user_stt.streams[0].start_time_offset == pytest.approx(0.02, abs=0.001)

    user_stt.streams[0].failure.set()
    await until(lambda: len(user_stt.streams) == 2, "the stream was not replaced")
    await _settle()
    turns.transcriber.push_audio(_silence(20))

    # three seconds were sent, however long the connection took meanwhile
    assert user_stt.streams[1].start_time_offset == pytest.approx(3.02, abs=0.001)


async def test_stt_without_word_times_gets_the_audio_of_the_turn() -> None:
    user_stt = _SegmentSTT()
    turns = _Turns(user_stt)
    await turns.start()
    turns.transcriber.push_audio(_silence(1000))
    turns.transcriber.push_audio(_sound(500))
    turns.transcriber.push_audio(_silence(500))

    assert await turns.commit(1000, 1500) == _QUESTION
    # its audio starts a little early: Fish Audio can place a turn's start into its first word
    assert user_stt.segments == [_silence(160) + _sound(500)]


async def test_long_call_keeps_the_audio_of_the_newest_turn() -> None:
    user_stt = _SegmentSTT()
    turns = _Turns(user_stt)
    await turns.start()
    for _ in range(130):
        turns.transcriber.push_audio(_silence(1000))
    turns.transcriber.push_audio(_sound(500))

    await turns.commit(130_000, 130_500)
    assert user_stt.segments == [_silence(160) + _sound(500)]


async def test_stt_with_only_final_results_gets_the_audio_of_the_turn() -> None:
    user_stt = _SegmentSTT()
    user_stt._capabilities = stt.STTCapabilities(
        streaming=True, interim_results=False, aligned_transcript="word"
    )
    turns = _Turns(user_stt)
    await turns.start()
    turns.transcriber.push_audio(_sound(1500))

    assert await turns.commit(1000, 1500) == _QUESTION
    assert len(user_stt.segments) == 1


async def test_stt_with_only_final_results_is_streamed_to_if_it_cannot_recognize(
    words: Any,
) -> None:
    user_stt = _WordSTT(interim_results=False)
    turns = _Turns(user_stt)
    await turns.start()
    user_stt.hear("Hi there.", 1.0, 1.4, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)

    turn = asyncio.ensure_future(turns.commit(1000, 3200))
    await asyncio.sleep(0.4)
    assert not turn.done()
    user_stt.hear(_QUESTION, 2.0, 3.0, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)

    assert await turn == f"Hi there. {_QUESTION}"
    await turns.transcriber.aclose()


async def test_turn_request_that_hangs_times_out() -> None:
    user_stt = _SegmentSTT(delay=5)
    turns = _Turns(user_stt, APIConnectOptions(max_retry=0, read_timeout=0.2))
    await turns.start()
    turns.transcriber.push_audio(_sound(1000))

    with pytest.raises(APITimeoutError):
        await turns.commit(0, 1000)


# -- what an stt can be ------------------------------------------------------------------


def test_stt_that_cannot_place_or_recognize_turns_is_rejected() -> None:
    user_stt = _WordSTT()
    user_stt.capabilities.aligned_transcript = False

    with pytest.raises(ValueError, match="cannot transcribe Converse turns"):
        ConverseModel(llm=FakeLLM(), api_key="test", stt=user_stt)


def _fish_audio_stt(mode: str, *, interim_results: bool = True) -> stt.STT:
    """Fish Audio's own STT, in a turn detection mode, as the model sees it."""

    class STT(_WordSTT):
        pass

    STT.__module__ = "livekit.plugins.fishaudio.stt"
    user_stt = STT(interim_results=interim_results)
    user_stt._opts = type("Options", (), {"turn_detection_mode": mode})()  # type: ignore[attr-defined]
    return user_stt


@pytest.mark.parametrize("interim_results", [True, False])
@pytest.mark.parametrize("mode", ["auto", "vad"])
def test_fish_audio_stt_that_ends_turns_by_itself_is_accepted(
    mode: str, interim_results: bool
) -> None:
    user_stt = _fish_audio_stt(mode, interim_results=interim_results)
    ConverseModel(llm=FakeLLM(), api_key="test", stt=user_stt)


def test_fish_audio_stt_that_waits_for_a_flush_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot transcribe Converse turns"):
        ConverseModel(llm=FakeLLM(), api_key="test", stt=_fish_audio_stt("manual"))


@pytest.mark.parametrize("by_name", [True, False])
async def test_model_closes_only_the_stt_it_made(
    monkeypatch: pytest.MonkeyPatch, by_name: bool
) -> None:
    user_stt = _WordSTT()
    closed: list[bool] = []

    async def aclose() -> None:
        closed.append(True)

    monkeypatch.setattr(user_stt, "aclose", aclose)
    monkeypatch.setattr(inference, "STT", lambda name: user_stt)
    model = ConverseModel(
        llm=FakeLLM(), api_key="test", stt="deepgram/flux-general" if by_name else user_stt
    )

    await model.aclose()

    assert closed == ([True] if by_name else [])


# -- in a session ------------------------------------------------------------------------


def _span(start_ms: int, end_ms: int) -> dict[str, Any]:
    return {"text": None, "audio_start_ms": start_ms, "audio_end_ms": end_ms}


async def _eager(fish: _Fish, start_ms: int, end_ms: int, eager_id: str = "e1") -> None:
    await fish.send("turn.eager", eager_id=eager_id, turn_id="t0", **_span(start_ms, end_ms))


async def _commit(
    fish: _Fish,
    start_ms: int,
    end_ms: int,
    *,
    turn_id: str = "t0",
    approved_eager_id: str | None = "e1",
) -> None:
    await fish.send(
        "turn.committed",
        turn_id=turn_id,
        kind="turn",
        approved_eager_id=approved_eager_id,
        **_span(start_ms, end_ms),
    )


def _user_texts(session: Any) -> list[str]:
    return [
        item.text_content or ""
        for item in session._history.items
        if isinstance(item, llm.ChatMessage) and item.role == "user"
    ]


async def test_own_stt_turns_off_fish_audio_transcription() -> None:
    fish = _Fish()
    async with _session(fish, stt=_WordSTT()):
        turns = fish.sent("session.start")[0]["turns"]

    assert turns["transcription"] is False
    assert turns["interim"] is False


async def test_fish_audio_transcribes_without_an_stt() -> None:
    fish = _Fish()
    async with _session(fish):
        turns = fish.sent("session.start")[0]["turns"]

    assert "transcription" not in turns
    assert turns["interim"] is True


async def test_turn_is_answered_with_the_streamed_words() -> None:
    fish, user_stt = _Fish(), _WordSTT()
    async with _session(fish, _ANSWER, stt=user_stt) as (session, recorder, writer):
        await until(lambda: user_stt.streams, "no STT stream")
        user_stt.hear(_QUESTION, 1.0, 2.0)
        await _eager(fish, 1000, 2100)
        reply_id = await fish.wait_reply()
        assert fish.sent("reply.text")[0]["for"] == "e1"
        assert fish.reply_text(reply_id) == _ANSWER
        assert recorder.user == []

        await _commit(fish, 1000, 2100)
        await until(lambda: recorder.user, "the turn was not committed")

    assert [e.transcript for e in recorder.user] == [_QUESTION]
    assert [e.is_final for e in recorder.user] == [True]
    assert _user_texts(session) == [_QUESTION]
    assert len(writer.requests) == 1


async def test_words_corrected_after_the_eager_turn_get_a_new_reply() -> None:
    fish, user_stt = _Fish(), _WordSTT()
    replies = ["Pardon?", _ANSWER]
    async with _session(fish, replies, stt=user_stt) as (session, _, writer):
        await until(lambda: user_stt.streams, "no STT stream")
        user_stt.hear("What is the whether?", 1.0, 2.0)
        await _eager(fish, 1000, 2100)
        held = await fish.wait_reply()
        user_stt.hear("What is the weather, love?", 1.0, 2.0)
        await _settle()
        await _commit(fish, 1000, 2100)
        answer = await fish.wait_reply(2)

        assert [e["reply_id"] for e in fish.sent("reply.cancel")] == [held]
        assert fish.reply_text(answer) == _ANSWER
        assert _user_texts(session) == ["What is the weather, love?"]
        assert len(writer.requests) == 2


async def test_punctuation_added_after_the_eager_turn_keeps_the_reply() -> None:
    fish, user_stt = _Fish(), _WordSTT()
    async with _session(fish, _ANSWER, stt=user_stt) as (session, recorder, writer):
        await until(lambda: user_stt.streams, "no STT stream")
        user_stt.hear("what is the weather", 1.0, 2.0)
        await _eager(fish, 1000, 2100)
        await fish.wait_reply()
        user_stt.hear(_QUESTION, 1.0, 2.0, final=True)
        await _settle()
        await _commit(fish, 1000, 2100)
        await until(lambda: recorder.user, "the turn was not committed")
        await _settle()

        assert fish.sent("reply.cancel") == []
        assert len(writer.requests) == 1
        # the corrected words are the ones kept
        assert _user_texts(session) == [_QUESTION]


async def test_turn_with_no_words_gets_no_reply(quick_catch_up: None) -> None:
    fish, user_stt = _Fish(), _WordSTT()
    async with _session(fish, _ANSWER, stt=user_stt) as (session, recorder, writer):
        await until(lambda: user_stt.streams, "no STT stream")
        await _commit(fish, 1000, 1500, approved_eager_id=None)
        await asyncio.sleep(0.3)

        assert fish.sent("reply.text") == []
        assert writer.requests == []
        assert recorder.user == []


async def test_dropped_turn_gets_no_early_reply() -> None:
    fish, user_stt = _Fish(), _WordSTT()
    async with _session(fish, _ANSWER, stt=user_stt) as (_, _, writer):
        await until(lambda: user_stt.streams, "no STT stream")
        await _eager(fish, 1000, 1500)
        await fish.send("turn.dropped", turn_id="t0")
        await _settle()
        user_stt.hear("Hello.", 1.0, 1.4)
        await asyncio.sleep(0.3)

        assert fish.sent("reply.text") == []
        assert writer.requests == []


async def test_new_connection_starts_a_new_stt_stream() -> None:
    fish, user_stt = _Fish(), _WordSTT()
    async with _session(fish, _ANSWER, stt=user_stt) as (session, recorder, _):
        await until(lambda: user_stt.streams, "no STT stream")
        user_stt.hear("Hello.", 1.0, 1.4)
        await _settle()

        # Fish Audio counts the audio of every connection from zero
        await fish.sockets[-1].close()
        await until(lambda: recorder.reconnects == 1, "the session did not reconnect")
        await until(lambda: len(user_stt.streams) == 2, "no new STT stream")
        user_stt.hear(_QUESTION, 1.0, 2.0)
        await _commit(fish, 1000, 2100, approved_eager_id=None)
        await until(lambda: recorder.user, "the turn was not committed")

        assert _user_texts(session) == [_QUESTION]


async def test_stt_that_keeps_failing_is_not_recoverable() -> None:
    fish, user_stt = _Fish(), _WordSTT()
    options = APIConnectOptions(max_retry=0, retry_interval=0.05)
    async with _session(fish, stt=user_stt, conn_options=options) as (_, recorder, _):
        for count in range(1, 5):
            await until(lambda n=count: len(user_stt.streams) == n, "no STT stream")
            user_stt.streams[-1].failure.set()
            await until(lambda n=count: len(recorder.errors) == n, "the failure was not reported")

        assert [e.recoverable for e in recorder.errors] == [True, True, True, False]


async def test_transcribed_turn_clears_the_failures_before_it() -> None:
    fish, user_stt = _Fish(), _WordSTT()
    options = APIConnectOptions(max_retry=0, retry_interval=0.05)
    replies = [_ANSWER] * 6
    async with _session(fish, replies, stt=user_stt, conn_options=options) as (_, recorder, _):
        for index in range(6):
            await until(lambda n=index: len(user_stt.streams) == n + 1, "no STT stream")
            user_stt.streams[-1].failure.set()
            await until(lambda n=index: len(user_stt.streams) == n + 2, "no new STT stream")
            user_stt.hear("Hello?", index, index + 0.4)
            await _commit(
                fish, index * 1000, index * 1000 + 500, turn_id=f"t{index}", approved_eager_id=None
            )
            await until(lambda n=index: len(recorder.user) == n + 1, "the turn was not committed")

        assert [e.recoverable for e in recorder.errors] == [True] * 6


async def test_failed_transcription_is_reported_and_loses_one_turn() -> None:
    fish = _Fish()
    user_stt = _SegmentSTT(APIStatusError("bad audio", status_code=400), _QUESTION)
    options = APIConnectOptions(max_retry=0)
    async with _session(fish, _ANSWER, stt=user_stt, conn_options=options) as (
        session,
        recorder,
        _,
    ):
        await asyncio.sleep(0.2)
        await _commit(fish, 0, 100, approved_eager_id=None)
        await until(lambda: recorder.errors, "the failure was not reported")
        assert [e.recoverable for e in recorder.errors] == [True]
        assert fish.sent("reply.text") == []

        await _commit(fish, 100, 200, turn_id="t1", approved_eager_id=None)
        await fish.wait_reply()
        assert _user_texts(session) == [_QUESTION]


async def test_failures_before_the_user_went_on_talking_do_not_count() -> None:
    fish = _Fish()
    overloaded = APIStatusError("overloaded", status_code=503)
    user_stt = _SegmentSTT(overloaded, overloaded, _QUESTION)
    options = APIConnectOptions(max_retry=0)
    async with _session(fish, _ANSWER, stt=user_stt, conn_options=options) as (
        session,
        recorder,
        _,
    ):
        await asyncio.sleep(0.3)
        for index in range(2):
            await _eager(fish, 0, (index + 1) * 100, f"e{index}")
            await _settle()
            await fish.send("turn.resumed", eager_id=f"e{index}")
        await _commit(fish, 0, 300, approved_eager_id=None)
        await fish.wait_reply()

        assert recorder.errors == []
        assert _user_texts(session) == [_QUESTION]


async def test_failure_of_the_approved_eager_turn_is_reported_once() -> None:
    fish = _Fish()
    user_stt = _SegmentSTT(APIStatusError("overloaded", status_code=503))
    options = APIConnectOptions(max_retry=0)
    async with _session(fish, stt=user_stt, conn_options=options) as (_, recorder, _):
        await asyncio.sleep(0.2)
        await _eager(fish, 0, 100)
        await until(lambda: user_stt.segments, "the eager turn was not transcribed")
        await _settle()
        assert recorder.errors == []
        await _commit(fish, 0, 100)
        await until(lambda: recorder.errors, "the failure was not reported")
        await _settle()

        assert [e.recoverable for e in recorder.errors] == [True]


async def test_turns_are_answered_in_the_order_they_were_said() -> None:
    fish = _Fish()
    user_stt = _SegmentSTT("Hello.", _QUESTION)
    user_stt.delays = [0.4, 0.0, 0.0]
    async with _session(fish, ["Hi.", _ANSWER], stt=user_stt) as (session, recorder, _):
        await asyncio.sleep(0.3)
        await _commit(fish, 0, 100, approved_eager_id=None)
        await _settle()
        # the second turn would be transcribed first
        await _commit(fish, 100, 200, turn_id="t1", approved_eager_id=None)
        await _settle()
        assert recorder.user == []

        await until(lambda: len(recorder.user) == 2, "the turns were not committed")
        assert [e.item_id[-2:] for e in recorder.user] == ["t0", "t1"]
        assert _user_texts(session) == ["Hello.", _QUESTION]


async def test_turn_after_one_not_transcribed_yet_gets_no_early_reply() -> None:
    fish = _Fish()
    user_stt = _SegmentSTT("Hello.", _QUESTION)
    user_stt.delays = [0.5, 0.0, 0.0]
    async with _session(fish, ["Hi.", _ANSWER], stt=user_stt) as (session, recorder, writer):
        await asyncio.sleep(0.3)
        await _commit(fish, 0, 100, approved_eager_id=None)
        await _settle()
        await _eager(fish, 100, 200)
        await _settle()
        # it would not know of the first turn
        assert fish.sent("reply.text") == []

        await _commit(fish, 100, 200, turn_id="t1")
        await until(lambda: len(recorder.user) == 2, "the turns were not committed")
        assert _user_texts(session) == ["Hello.", _QUESTION]


async def test_turn_is_kept_if_the_connection_drops_before_its_words_are_known() -> None:
    fish = _Fish()
    user_stt = _SegmentSTT(_QUESTION, delay=0.5)
    async with _session(fish, Hang(), stt=user_stt) as (session, recorder, writer):
        await asyncio.sleep(0.3)
        await _commit(fish, 0, 200, approved_eager_id=None)
        await _settle()
        await fish.sockets[-1].close()
        await until(lambda: recorder.reconnects == 1, "the session did not reconnect")
        await until(lambda: recorder.user, "the turn was lost")
        await _settle()

        assert _user_texts(session) == [_QUESTION]
        # there is no turn to answer on the new connection
        assert fish.sent("reply.text") == []
        assert writer.requests == []


async def test_stt_metrics_are_reported_until_the_session_closes() -> None:
    fish, user_stt = _Fish(), _SegmentSTT()
    async with _session(fish, _ANSWER, stt=user_stt) as (session, _, _):
        metrics: list[Any] = []
        session.on("metrics_collected", metrics.append)
        await asyncio.sleep(0.2)
        await _commit(fish, 0, 100, approved_eager_id=None)
        await fish.wait_reply()

        stt_metrics = [m for m in metrics if isinstance(m, STTMetrics)]
        assert len(stt_metrics) == 1

    metrics.clear()
    user_stt.emit("metrics_collected", stt_metrics[0])
    assert metrics == []


async def test_own_stt_gets_the_audio_that_fish_audio_gets() -> None:
    fish, user_stt = _Fish(), _SegmentSTT()
    async with _session(fish, _ANSWER, stt=user_stt) as (session, _, _):
        for _ in range(10):
            session.push_audio(rtc.AudioFrame(_sound(20), SAMPLE_RATE, 1, SAMPLE_RATE // 50))
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
        sent = b"".join(fish.audio)
        await _commit(fish, 0, len(sent) // len(_silence(1)), approved_eager_id=None)
        await fish.wait_reply()

    # silence included, or the turns Fish Audio places in it would be off
    assert _sound(20) in sent
    assert user_stt.segments == [sent]


async def test_turn_waiting_for_its_words_while_a_tool_reply_is_asked_for_is_answered() -> None:
    fish = _Fish()
    user_stt = _SegmentSTT("Cancel my order.", delay=0.5)
    async with _session(fish, ["Done.", "Cancelled."], stt=user_stt) as (session, _, writer):
        await asyncio.sleep(0.2)
        await _commit(fish, 0, 100, approved_eager_id=None)
        await _settle()
        # the framework asks for the reply to the result of a tool
        session._generate_reply()
        await fish.wait_reply()
        await until(lambda: len(writer.requests) == 2, "the turn was not answered")

        assert _user_texts(session) == ["Cancel my order."]


async def test_late_turn_without_words_leaves_a_cut_reply_to_the_turn_after_it() -> None:
    fish = _Fish()
    user_stt = _SegmentSTT("Hello.", "", delay=0.0)
    user_stt.delays = [0.0, 0.5, 0.0]
    async with _session(fish, ["It is sunny, warm and dry."], stt=user_stt) as (_, _, _):
        await asyncio.sleep(0.2)
        await _commit(fish, 0, 100, approved_eager_id=None)
        reply_id = await fish.wait_reply()
        await fish.send("reply.started", reply_id=reply_id)
        await fish.send("turn.speech_started", turn_id="t1")
        await fish.done(reply_id, "It is", " sunny, warm and dry.", by="caller")
        await _commit(fish, 100, 200, turn_id="t1", approved_eager_id=None)
        await _settle()

        # the user starts to talk before it is known that the turn before had no words
        await fish.send("turn.speech_started", turn_id="t2")
        await asyncio.sleep(0.7)
        assert len(fish.replies()) == 1

        # that was not a turn either, so the reply carries on
        await fish.send("turn.dropped", turn_id="t2", reason="nonuser")
        rest = await fish.wait_reply(2)
        assert fish.reply_text(rest) == " sunny, warm and dry."
