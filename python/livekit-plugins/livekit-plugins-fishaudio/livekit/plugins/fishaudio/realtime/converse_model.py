from __future__ import annotations

import asyncio
import collections
import os
import re
import time
import weakref
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from typing import Any, Literal

import msgpack
import numpy as np

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    APIError,
    TokenUsage,
    llm,
    stt,
    utils,
)
from livekit.agents.llm import duplex as llm_duplex
from livekit.agents.llm.utils import remove_instructions
from livekit.agents.metrics import AgentMetrics, Metadata, RealtimeModelMetrics
from livekit.agents.types import NOT_GIVEN, NotGiven, NotGivenOr
from livekit.agents.utils import is_given

from ..log import logger
from ..models import ConverseLanguages
from ..tts import DEFAULT_BASE_URL, USER_AGENT
from .turn_transcriber import (
    SilentSTTError,
    TurnTranscriber,
    can_transcribe_turns,
    create_turn_transcriber,
    same_words,
)

OwnSpeech = Literal["natural", "quiet"]

SAMPLE_RATE = 24000
NUM_CHANNELS = 1

_DUPLEX_PATH = "/v1/duplex/converse"
# Caller audio is the session clock: Fish expects a frame every 20 ms, silence included.
_FRAME_MS = 20
_FRAME_BYTES = SAMPLE_RATE * 2 * _FRAME_MS // 1000
# Old caller audio is worse than dropped caller audio: Fish Audio hears the caller this late.
_MAX_INPUT_BUFFER_MS = 300
_MAX_INPUT_BUFFER_BYTES = SAMPLE_RATE * 2 * _MAX_INPUT_BUFFER_MS // 1000
# The same limit for audio waiting on a slow connection, so it cannot pile up behind a write.
_MAX_UNSENT_AUDIO_FRAMES = _MAX_INPUT_BUFFER_MS // _FRAME_MS
# An STT of the user's own can fail this often in a row before the session gives up on it, as
# often as the framework lets one fail that it runs itself.
_MAX_STT_FAILURES = 3
# Caller audio that arrived late leaves the audio after it waiting. When this much has been
# waiting at every tick of a window, one more frame is sent to catch up.
_INPUT_CUSHION_BYTES = 2 * _FRAME_BYTES
_INPUT_CATCH_UP_TICKS = 10
# Fish Audio reads caller audio at the pace of speech, so the audio sent may run ahead of the
# clock by this much and no more: what is further ahead for good is delay for good.
_MAX_INPUT_AHEAD = 0.3
# Between replies Fish Audio sends exact zeros: sound is audio whose RMS (0 to 1) is above this,
# and it lasts while the audio stays above the lower level.
_SOUND_LEVEL = 3e-4
_SOUND_HOLD_LEVEL = 1.8e-4
# The voice's own sound between replies ends after this much silence, and a reply's generation
# this long after Fish Audio said it was done.
_MAX_PAUSE_MS = 300
# A reply Fish Audio never reports done gives up its generation after this much silence.
_MAX_REPLY_SILENCE_MS = 3000
# A reply the caller cut can be picked up again this long after it stopped.
_CUT_RESUME_WINDOW = 6.0
# Fish commits or drops the caller's words about a second after they stop.
_CALLER_COMMIT_WAIT = 1.5
_ASIDE_POLL_INTERVAL = 0.1
_DEFAULT_MAX_TEXT_BYTES = 4096
_HAS_WORDS = re.compile(r"\w")


@dataclass
class _ConverseOptions:
    voice: NotGivenOr[str]
    language: NotGivenOr[ConverseLanguages | str]
    own_speech: OwnSpeech
    backchannel_strength: NotGivenOr[int]
    eager_turns: bool
    answer_asides: bool
    noise_cancellation: bool
    playback_delay_ms: int
    text_rules: bool
    base_url: str
    api_key: str
    conn_options: APIConnectOptions

    def get_ws_url(self) -> str:
        return f"{self.base_url.replace('http', 'ws', 1)}{_DUPLEX_PATH}"


@dataclass
class _Reply:
    """One ``reply_id`` on the wire."""

    id: str
    message_id: str
    created_at: float = field(default_factory=time.time)
    eager_id: str | None = None
    """Set while the reply answers a ``turn.eager`` that Fish has not committed yet."""
    exposed: bool = False
    """The reply answers a committed turn, or was asked for; before that it is speculative."""
    cancelled: bool = False
    sent_text: str = ""
    sent_first: bool = False
    sent_last: bool = False
    wire_stopped: bool = False
    """No more text may be sent under this ``reply_id``."""
    unsent_tail: str = ""
    """Text the LLM wrote after the wire stopped, kept in case the reply is resumed."""
    continued_by: _Reply | None = None
    """The reply that says the rest of this one after a cut. What the LLM writes from then
    on goes to it."""
    started: bool = False
    done: bool = False
    closed: bool = False
    """Nothing more of it is heard: its sound is muted and its words are not reported."""
    llm_done: bool = False
    pushed_chars: int = 0
    """How much of the heard text the framework has been given."""
    first_audio_at: float | None = None
    audio_start_ms: int | None = None
    """Where the reply's first sound sits on the output timeline."""
    audio_end_ms: int = 0
    """The output timeline at the end of the reply's last sound."""
    transcript_ms: int | None = None
    """Where its last transcript fragment was placed; the next one is never earlier."""
    unplaced_text: str = ""
    """Heard text reported before the reply made a sound, placed with its first sound."""
    first_call_id: str | None = None
    """The reply's first tool call that went to the framework."""
    held_calls: list[llm.FunctionCall] = field(default_factory=list)
    """Tool calls waiting for ``turn.committed``, or written after the reply was cut; a
    speculative reply must not run tools, and a cut one only if it is picked up again."""
    llm_task: asyncio.Task[None] | None = None
    usage: TokenUsage | None = None
    resumed: bool = False
    """The rest of a reply that was cut; it is not picked up a second time."""


@dataclass
class _Transcript:
    """What the user's own STT made of a turn."""

    text: str
    error: Exception | None = None


@dataclass
class _UntranscribedTurn:
    """A turn Fish Audio committed, whose words the user's own STT is still working on."""

    event: dict[str, Any]
    transcript: asyncio.Task[_Transcript]
    item_id: str
    started_at: float | None
    # False once the STT works on the audio of a new connection
    is_on_this_connection: bool = True


@dataclass
class _Cut:
    """A reply the caller stopped, which resumes if their sound turns out not to be a turn."""

    reply: _Reply
    unheard_text: str
    created_at: float


class ConverseModel(llm.DuplexModel):
    def __init__(
        self,
        *,
        llm: llm.LLM | str,
        stt: NotGivenOr[stt.STT | str] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[ConverseLanguages | str] = NOT_GIVEN,
        own_speech: OwnSpeech = "natural",
        backchannel_strength: NotGivenOr[int] = NOT_GIVEN,
        eager_turns: bool = True,
        answer_asides: bool = False,
        noise_cancellation: bool = True,
        playback_delay_ms: int = 300,
        text_rules: bool = True,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Create a Fish Audio Converse model, which runs on the Live 3 model.

        See https://docs.fish.audio/features/duplex-api for more details on the Duplex API.

        Fish Audio listens, decides when the user's turn starts and ends, and speaks. The
        ``llm`` writes the replies: the model runs it on every user turn and streams its
        text to Fish Audio, so instructions, chat context and tools work as with any LLM.

        Fish Audio handles interruptions itself. It tells a real interruption from a
        backchannel or noise, stops its own speech, and reports the text the user heard.

        Fish Audio also decides when the user's turn ends, and that cannot be turned off:
        push-to-talk and other manual turn-taking are not supported. As a duplex model it
        speaks only what the ``llm`` writes, so ``say()`` needs a TTS on the session.

        Args:
            llm (llm.LLM | str): The LLM that writes the replies. A string names a LiveKit
                Inference model, such as ``"google/gemma-4-31b-it"``.
            stt (NotGivenOr[stt.STT | str]): An STT that transcribes the user in place of
                Fish Audio, which still decides when the user's turns start and end. A string
                names a LiveKit Inference model, such as ``"deepgram/flux-general"``. The STT
                has to support ``recognize()``, or stream word timestamps; streaming is
                faster. One that streams without interim results has to end its utterances
                within about a second of silence, or the turn goes without its words. The
                session gets no interim transcripts, and Fish Audio no longer tells asides
                from turns: all speech is a turn, so ``answer_asides`` has no effect. Uses
                Fish Audio's own transcription if unset.
            voice (NotGivenOr[str]): Fish Audio voice model ID. Uses Fish Audio's default
                voice if unset.
            language (NotGivenOr[ConverseLanguages | str]): The language the agent speaks,
                such as ``"en"`` or ``"de"``, so the ``llm`` has to write its replies in it
                too. The user is transcribed in whatever language they speak. Uses Fish
                Audio's default, English, if unset.
            own_speech (OwnSpeech): ``"natural"`` lets the voice add its own backchannels
                and breaths between replies; ``"quiet"`` turns them off. Defaults to
                ``"natural"``.
            backchannel_strength (NotGivenOr[int]): How readily the voice backchannels,
                from 1 to 10. Lower values make it backchannel less often. Uses Fish
                Audio's default if unset.
            eager_turns (bool): Start the LLM as soon as the user pauses, before Fish Audio
                confirms the turn has ended. Tool calls still wait for the confirmation.
                Defaults to True.
            answer_asides (bool): Fish Audio marks speech it judges was not meant for the
                agent as an aside, and never lets it interrupt. With this on, an aside said
                over a reply is still answered once the reply has ended, for a user who
                talked over the agent. Leave it off where the agent can hear itself, such
                as on a speakerphone. Defaults to False.
            noise_cancellation (bool): Denoise the user's audio before Fish Audio listens
                to it. Defaults to True.
            playback_delay_ms (int): Delay between Fish Audio sending audio and the user
                hearing it, in milliseconds, from 0 to 2000. Fish Audio uses it to work out
                what the user heard before an interruption. Defaults to 300.
            text_rules (bool): Append Fish Audio's rules for writing spoken text to the
                instructions. Defaults to True.
            api_key (NotGivenOr[str]): Fish Audio API key. Reads ``FISH_API_KEY`` if unset.
            base_url (NotGivenOr[str]): Custom base URL. Defaults to ``https://api.fish.audio``.
            conn_options (APIConnectOptions): Retry and timeout settings for the connection.
        """
        super().__init__(
            capabilities=llm_duplex.DuplexCapabilities(
                user_transcription=True,
                # the framework asks for the reply to a tool result, so its step limit applies
                auto_tool_reply_generation=False,
                mutable_chat_context=True,
                mutable_instructions=True,
                mutable_tools=True,
            )
        )

        fish_api_key = api_key if is_given(api_key) else os.getenv("FISH_API_KEY")
        if not fish_api_key:
            raise ValueError(
                "Fish Audio API key is required, either as argument or set "
                "FISH_API_KEY environment variable"
            )

        if is_given(backchannel_strength) and not 1 <= backchannel_strength <= 10:
            raise ValueError("backchannel_strength must be an integer from 1 to 10")
        if not 0 <= playback_delay_ms <= 2000:
            raise ValueError("playback_delay_ms must be an integer from 0 to 2000")

        self._owns_llm = isinstance(llm, str)
        self._llm = _resolve_llm(llm)
        self._owns_stt = isinstance(stt, str)
        self._stt = None if isinstance(stt, NotGiven) else _resolve_stt(stt)
        self._opts = _ConverseOptions(
            voice=voice,
            language=language,
            own_speech=own_speech,
            backchannel_strength=backchannel_strength,
            eager_turns=eager_turns,
            answer_asides=answer_asides,
            noise_cancellation=noise_cancellation,
            playback_delay_ms=playback_delay_ms,
            text_rules=text_rules,
            base_url=base_url if is_given(base_url) else DEFAULT_BASE_URL,
            api_key=fish_api_key,
            conn_options=conn_options,
        )
        self._sessions = weakref.WeakSet[ConverseSession]()
        self._next_gate: _ReplyGate | None = None

    @property
    def model(self) -> str:
        return "live-3"

    @property
    def provider(self) -> str:
        return "fishaudio"

    def audio_gate(self) -> llm.AudioGate:
        # the adapter asks for the gate of a session just before it opens the session
        gate = _ReplyGate()
        self._next_gate = gate
        return gate

    def session(self) -> ConverseSession:
        session = ConverseSession(self, gate=self._next_gate)
        self._next_gate = None
        self._sessions.add(session)
        return session

    async def aclose(self) -> None:
        for session in list(self._sessions):
            await session.aclose()
        if self._owns_llm:
            await self._llm.aclose()
        if self._owns_stt and self._stt is not None:
            await self._stt.aclose()


def _resolve_llm(model: llm.LLM | str) -> llm.LLM:
    if not isinstance(model, str):
        return model

    # imported lazily: inference pulls in every hosted model type
    from livekit.agents import inference

    return inference.LLM(model)


def _resolve_stt(model: stt.STT | str) -> stt.STT:
    if isinstance(model, str):
        from livekit.agents import inference

        user_stt: stt.STT = inference.STT(model)
    else:
        user_stt = model

    if not can_transcribe_turns(user_stt):
        raise ValueError(
            f"{user_stt.label} cannot transcribe Converse turns: the stt has to support "
            "recognize(), or stream word timestamps and end utterances without being flushed"
        )
    return user_stt


class ConverseSession(
    llm.DuplexWebSocketSession[dict[str, Any], bytes, Literal["fishaudio_server_event_received"]]
):
    """A session of the Fish Audio Duplex API, reached with ``Agent.duplex_session``.

    Exposes one extra event, ``fishaudio_server_event_received``: each server event other than
    audio, as Fish Audio sent it.
    """

    frame_ms = _FRAME_MS
    awaits_ready = True

    def __init__(self, duplex_model: ConverseModel, *, gate: _ReplyGate | None = None) -> None:
        super().__init__(
            duplex_model,
            conn_options=duplex_model._opts.conn_options,
            input_sample_rate=SAMPLE_RATE,
            input_num_channels=NUM_CHANNELS,
        )
        self._converse_model = duplex_model
        self._opts = duplex_model._opts
        self._llm = duplex_model._llm

        self._tools = llm.ToolContext.empty()
        self._tool_choice: llm.ToolChoice | None = None
        self._instructions: str | None = None
        # what the LLM is given: the caller's turns, what the caller heard of each reply, the
        # calls, and the items the framework adds; the framework's own context is the adapter's
        self._history = llm.ChatContext.empty()
        self._audio_ch = utils.aio.Chan[llm.DuplexAudioFrame]()

        # session.started came on the open connection: caller audio goes to it
        self._connected = False
        # whether the last connection got as far as session.started
        self._was_connected = False
        # the session failed for good; nothing more can be said
        self._failed = False
        self._session_id: str | None = None
        self._text_rules: dict[str, Any] = {}
        self._max_text_bytes = _DEFAULT_MAX_TEXT_BYTES

        self._input_buf = bytearray()
        self._input_muted = False
        # the least caller audio left waiting after a tick, over the ticks counted so far
        self._input_floor_bytes = _MAX_INPUT_BUFFER_BYTES
        self._input_floor_ticks = 0
        # the time on the loop's clock that the audio sent to this session reaches
        self._input_sent_until = asyncio.get_running_loop().time()
        # caller audio frames queued on the connection and not yet taken by it
        self._unsent_audio: set[int] = set()

        # the output timeline: milliseconds of Fish Audio's audio received so far
        self._output_ms = 0
        # the gate this session decides, if the adapter uses the model's own
        self._gate = gate
        # the reply whose generation is open, from its first sound until it is done
        self._holding: _Reply | None = None
        self._held_silence_ms = 0
        # the voice's own sound between replies
        self._ambient_open = False
        self._ambient_silence_ms = 0

        self._replies: dict[str, _Reply] = {}
        self._speculative: _Reply | None = None

        self._conn_tag = utils.shortuuid("")
        self._turn_started_at: dict[str, float] = {}
        self._cut: _Cut | None = None
        self._held_asides: list[tuple[str, float]] = []
        self._last_backchannel = ""
        self._caller_heard_at: float | None = None
        self._aside_task: asyncio.Task[None] | None = None
        self._tasks = utils.aio.TaskSet()

        # with an stt of the user's own, Fish Audio's turns come without their words
        self._stt = duplex_model._stt
        self._transcriber: TurnTranscriber | None = None
        # the turn.eager whose words are being transcribed, and still stands
        self._untranscribed_eager_id = ""
        self._eager_transcripts: dict[str, asyncio.Task[_Transcript]] = {}
        # committed turns whose words are not known yet, in the order they were said
        self._untranscribed_turns: collections.deque[_UntranscribedTurn] = collections.deque()
        self._commit_task: asyncio.Task[None] | None = None
        self._stt_failures = 0
        if self._stt is not None:
            self._transcriber = create_turn_transcriber(
                self._stt,
                sample_rate=SAMPLE_RATE,
                conn_options=self._opts.conn_options,
                on_error=self._on_stt_error,
            )
            self._stt.on("metrics_collected", self._on_stt_metrics)

        self.on("error", self._on_session_error)
        self._tasks.spawn(self._pump_task(), name="fishaudio-converse-pump")

    # -- DuplexSession -----------------------------------------------------------------

    @property
    def audio_stream(self) -> AsyncIterable[llm.DuplexAudioFrame]:
        return self._audio_ch

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    @property
    def session_id(self) -> str | None:
        """Fish Audio's ID for the current connection, for support requests."""
        return self._session_id

    async def _update_instructions(self, instructions: str) -> None:
        self._instructions = instructions
        # a reply being written for an uncommitted turn used the old instructions
        self._cancel_speculative()

    async def _append_items(self, items: list[llm.ChatItem]) -> None:
        incoming = llm.ChatContext(list(items)).copy(
            exclude_empty_message=True,
            exclude_handoff=True,
            exclude_config_update=True,
        )
        # the instructions arrive through _update_instructions; other system messages stay
        remove_instructions(incoming)
        if not incoming.items:
            return
        # a reply being written for an uncommitted turn used the old context
        self._cancel_speculative()
        self._history.insert(incoming.items)

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        self._cancel_speculative()

    def _update_options(
        self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN
    ) -> None:
        if is_given(tool_choice):
            self._tool_choice = tool_choice

    def _generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        if self._closing or self._failed:
            raise llm.RealtimeError("the session is closed")

        reply = self._new_reply()
        self._expose(reply)
        self._start_llm(
            reply,
            instructions=instructions if is_given(instructions) else None,
            tool_choice=tool_choice,
            tools=tools,
        )

    async def aclose(self) -> None:
        await super().aclose()
        self._connected = False
        self._reset_replies("the session closed")
        await self._tasks.aclose()
        if self._transcriber is not None:
            await self._transcriber.aclose()
        if self._stt is not None:
            self._stt.off("metrics_collected", self._on_stt_metrics)
        self._audio_ch.close()

    # -- the socket --------------------------------------------------------------------

    async def connect(self, conn_options: APIConnectOptions) -> llm_duplex.WebSocketTarget:
        self._connected = False
        self._unsent_audio.clear()
        if self._was_connected:
            # replies in flight died with the connection; the conversation itself is ours, so
            # the next connection carries on from it
            self._was_connected = False
            self._reset_replies("the connection to Fish Audio was lost")
        self._conn_tag = utils.shortuuid("")
        return llm_duplex.WebSocketTarget(
            self._opts.get_ws_url(),
            headers={
                "Authorization": f"Bearer {self._opts.api_key}",
                "User-Agent": USER_AGENT,
            },
        )

    def setup(self) -> bytes:
        return _pack(self._session_start_frame())

    def encode(
        self, item: rtc.AudioFrame | llm.DuplexInputGap | llm.DuplexInputMute
    ) -> bytes | None:
        # the caller's audio waits in the input buffer, which the pump sends on Fish Audio's
        # 20 ms clock; a gap is audio that is gone, and Fish hears silence for it
        match item:
            case rtc.AudioFrame():
                if self._input_muted or self._closing:
                    return None
                self._input_buf.extend(item.data.tobytes())
                overflow = len(self._input_buf) - _MAX_INPUT_BUFFER_BYTES
                if overflow > 0:
                    del self._input_buf[:overflow]
            case llm.DuplexInputMute():
                self._input_muted = item.muted
                if item.muted:
                    self._input_buf.clear()
            case llm.DuplexInputGap():
                pass
        return None

    def sent_now(self, message: bytes) -> None:
        self._unsent_audio.discard(id(message))

    def decode(self, frame: bytes | str) -> dict[str, Any] | None:
        if isinstance(frame, str):
            return None
        try:
            event = msgpack.unpackb(frame, raw=False)
        except ValueError as e:
            raise APIError(
                "Fish Audio sent a malformed frame", kind="protocol", detail=str(e)
            ) from e
        return event if isinstance(event, dict) else None

    def on_message(self, message: dict[str, Any]) -> None:
        if message.get("type") == "audio":
            data = message.get("data")
            if isinstance(data, bytes):
                self._on_audio(data)
            return

        self.emit("fishaudio_server_event_received", message)
        event_type = message.get("type")
        if event_type == "session.started":
            self._on_session_started(message)
        elif event_type == "error":
            self._on_error(message)
        elif self._closing or not self._connected:
            return
        elif event_type == "turn.speech_started":
            self._turn_started_at[str(message.get("turn_id"))] = time.time()
            self._caller_heard_at = time.time()
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())
        elif event_type == "turn.speech_ended":
            self.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
            )
        elif event_type == "turn.interim":
            self._on_turn_interim(message)
        elif event_type == "turn.eager":
            if self._transcriber is not None:
                self._transcribe_eager(message)
            else:
                self._on_turn_eager(message)
        elif event_type == "turn.resumed":
            self._on_turn_resumed(message)
        elif event_type == "turn.committed":
            self._caller_heard_at = None
            if self._transcriber is not None:
                self._transcribe_committed(message)
            else:
                self._on_turn_committed(message)
        elif event_type == "turn.dropped":
            self._on_turn_dropped(message)
        elif event_type == "turn.backchannel":
            self._last_backchannel = str(message.get("text") or "").strip()
        elif event_type == "reply.started":
            self._on_reply_started(message)
        elif event_type == "reply.progress":
            self._on_reply_progress(message)
        elif event_type == "reply.interrupted":
            self._on_reply_interrupted(message)
        elif event_type == "reply.done":
            self._on_reply_done(message)

    def _session_start_frame(self) -> dict[str, Any]:
        frame: dict[str, Any] = {
            "type": "session.start",
            "audio": {
                "encoding": "pcm_s16le",
                "sample_rate": SAMPLE_RATE,
                "noise_cancellation": self._opts.noise_cancellation,
            },
            "turns": {
                "eager": self._opts.eager_turns,
                "backchannel": True,
                "interim": True,
                "speech_started": True,
            },
            "own_speech": self._opts.own_speech,
            "playback": {"delay_ms": self._opts.playback_delay_ms},
        }
        if self._transcriber is not None:
            frame["turns"]["transcription"] = False
            frame["turns"]["interim"] = False
        if is_given(self._opts.backchannel_strength):
            frame["backchannel"] = {"strength": self._opts.backchannel_strength}
        if is_given(self._opts.voice):
            frame["voice"] = {"reference_id": self._opts.voice}
        if is_given(self._opts.language):
            frame["language"] = self._opts.language
        return frame

    def _send(self, frame: dict[str, Any]) -> None:
        # one written while no connection is open is dropped: the replies it belonged to are
        # reset with the connection
        if not self._closing:
            self.send_now(_pack(frame))

    def _on_session_error(self, error: llm.RealtimeModelError) -> None:
        if error.recoverable:
            return
        # the connection could not be restored; nothing more can be said
        self._failed = True
        self._connected = False
        self._reset_replies("the connection to Fish Audio failed")

    # -- caller audio ------------------------------------------------------------------

    async def _pump_task(self) -> None:
        loop = asyncio.get_running_loop()
        next_at = loop.time()
        while not self._failed:
            # while the connection is not taking writes the audio stays in the input buffer,
            # which keeps only the newest of it
            if self._connected and len(self._unsent_audio) < _MAX_UNSENT_AUDIO_FRAMES:
                for chunk in self._take_caller_audio():
                    if self._transcriber is not None:
                        self._transcriber.push_audio(chunk)
                    packed = _pack({"type": "audio", "data": chunk})
                    self._unsent_audio.add(id(packed))
                    self.send_now(packed)

            next_at += _FRAME_MS / 1000
            delay = next_at - loop.time()
            if delay < -0.1:
                # fell behind (a blocked loop): the missed frames are not sent late
                next_at = loop.time()
                delay = 0
            await asyncio.sleep(max(delay, 0))

    def _take_caller_audio(self) -> list[bytes]:
        """The caller audio to send on one 20 ms tick."""
        now = asyncio.get_running_loop().time()
        # ticks were missed while the connection took no writes or the event loop was busy:
        # audio older than the input buffer keeps is lost, so that time is not made up for
        self._input_sent_until = max(self._input_sent_until, now - _MAX_INPUT_BUFFER_MS / 1000)
        frames = self._next_caller_frames(ahead=self._input_sent_until - now)
        self._input_sent_until += len(frames) * _FRAME_MS / 1000
        return frames

    def _next_caller_frames(self, *, ahead: float) -> list[bytes]:
        if len(self._input_buf) < _FRAME_BYTES:
            self._input_floor_bytes = _MAX_INPUT_BUFFER_BYTES
            self._input_floor_ticks = 0
            if ahead >= _FRAME_MS / 1000 / 2:
                # the audio sent already covers this tick
                return []
            # the caller's audio is late: silence keeps the session clock, and the audio
            # that comes next is sent one frame behind
            return [bytes(_FRAME_BYTES)]

        frames = [self._take_caller_frame()]
        self._input_floor_bytes = min(self._input_floor_bytes, len(self._input_buf))
        self._input_floor_ticks += 1
        if self._input_floor_ticks < _INPUT_CATCH_UP_TICKS:
            return frames

        ahead_with_extra = ahead + 2 * _FRAME_MS / 1000
        if self._input_floor_bytes >= _INPUT_CUSHION_BYTES and ahead_with_extra <= _MAX_INPUT_AHEAD:
            # more audio than the cushion waited through the whole window, so Fish Audio
            # is hearing the caller late: an extra frame brings it back. A caller whose clock
            # runs fast uses up the room ahead; the input buffer then drops the surplus
            frames.append(self._take_caller_frame())
        self._input_floor_bytes = _MAX_INPUT_BUFFER_BYTES
        self._input_floor_ticks = 0
        return frames

    def _take_caller_frame(self) -> bytes:
        frame = bytes(self._input_buf[:_FRAME_BYTES])
        del self._input_buf[:_FRAME_BYTES]
        return frame

    # -- Fish Audio's audio ------------------------------------------------------------

    def _audio_owner(self) -> _Reply | None:
        """The reply Fish Audio's output belongs to right now, if any."""
        pending: _Reply | None = None
        speaking: _Reply | None = None
        for reply in self._replies.values():
            if not reply.exposed or reply.done:
                continue
            if reply.started:
                speaking = reply
            elif reply.sent_first and not reply.closed:
                pending = reply
        return speaking or pending

    def _on_audio(self, data: bytes) -> None:
        if self._closing:
            return
        start_ms = self._output_ms
        self._output_ms += round(len(data) / 2 / SAMPLE_RATE * 1000)

        owner = self._audio_owner()
        if owner is not None and owner.closed:
            # the reply was stopped; what is left of its sound is not played
            data = bytes(len(data))
        level = _rms(data)
        if owner is not None and not owner.closed:
            if owner.audio_start_ms is None and level > _SOUND_LEVEL:
                owner.audio_start_ms = start_ms
                owner.first_audio_at = time.time()
                self._holding = owner
                self._held_silence_ms = 0
            if owner.audio_start_ms is not None and level >= _SOUND_HOLD_LEVEL:
                owner.audio_end_ms = self._output_ms
            if owner.audio_start_ms is not None and owner.unplaced_text:
                text, owner.unplaced_text = owner.unplaced_text, ""
                self._emit_transcript(owner, text)

        # every frame is published, silence included: the gate decides what plays
        if self._gate is not None:
            self._gate.decide(self._open_for(level, self._output_ms - start_ms))
        self._audio_ch.send_nowait(
            llm.DuplexAudioFrame(frame=_audio_frame(data), start_ms=start_ms)
        )

    def _open_for(self, level: float, duration_ms: int) -> bool:
        """Whether the frame belongs to a generation: a reply's from its first sound until it is
        done, for the words Fish Audio reports after its sound, which come as late as a second
        after an interruption; the voice's own sound until it falls silent."""
        holding = self._holding
        if holding is not None:
            self._ambient_open = False
            if level >= _SOUND_HOLD_LEVEL and not holding.done and not holding.closed:
                self._held_silence_ms = 0
                return True
            self._held_silence_ms += duration_ms
            ended = holding.done or holding.closed
            limit = _MAX_PAUSE_MS if ended else _MAX_REPLY_SILENCE_MS
            if self._held_silence_ms <= limit:
                return True
            self._holding = None

        if not self._ambient_open:
            self._ambient_open = level > _SOUND_LEVEL
            self._ambient_silence_ms = 0
        elif level < _SOUND_HOLD_LEVEL:
            self._ambient_silence_ms += duration_ms
            self._ambient_open = self._ambient_silence_ms < _MAX_PAUSE_MS
        else:
            self._ambient_silence_ms = 0
        return self._ambient_open

    def _push_heard_text(self, reply: _Reply, heard_text: str) -> None:
        if reply.closed:
            return
        delta = heard_text[reply.pushed_chars :]
        if not delta:
            return
        reply.pushed_chars = len(heard_text)
        if reply.audio_start_ms is None:
            # words are placed on the sound they describe, which has not come yet
            reply.unplaced_text += delta
            return
        self._emit_transcript(reply, delta)

    def _emit_transcript(self, reply: _Reply, text: str) -> None:
        assert reply.audio_start_ms is not None
        if reply.transcript_ms is None:
            # the first words anchor the transcript to the start of the reply's sound
            at = reply.audio_start_ms
        else:
            # Fish Audio reports what the caller heard, a playback delay behind the audio it
            # sent; never outside the reply's own sound, so words that come after its sound
            # ended still belong to it
            heard_ms = self._output_ms - self._opts.playback_delay_ms
            at = min(max(heard_ms, reply.audio_start_ms), reply.audio_end_ms)
            at = max(at, reply.transcript_ms)
        reply.transcript_ms = at
        self.emit("transcript_delta", llm.DuplexOutputTranscriptDelta(text=text, start_ms=at))

    # -- server events -----------------------------------------------------------------

    def _on_session_started(self, event: dict[str, Any]) -> None:
        self._session_id = event.get("session_id")
        self._text_rules = event.get("text_rules") or {}
        limits = event.get("limits") or {}
        self._max_text_bytes = int(limits.get("max_text_bytes") or _DEFAULT_MAX_TEXT_BYTES)
        self._connected = True
        self._was_connected = True
        self._input_sent_until = asyncio.get_running_loop().time()
        # what the caller said while there was no session is not said to this one
        self._input_buf.clear()
        if self._transcriber is not None:
            self._transcriber.restart()
        self.report(llm_duplex.Ready())

    def _on_error(self, event: dict[str, Any]) -> None:
        code = str(event.get("code") or "")
        detail = f"{code}: {event.get('message')}"
        if event.get("recoverable"):
            logger.warning("Fish Audio reported an error", extra={"error": detail})
            self.emit(
                "error",
                llm.RealtimeModelError(
                    timestamp=time.time(),
                    label=self._converse_model.label,
                    error=APIError(f"Fish Audio error: {detail}", kind="server"),
                    recoverable=True,
                ),
            )
            return
        # Fish Audio closes the session next; the error says why
        raise APIError("Fish Audio ended the session", kind=_error_kind(code), detail=detail)

    def _item_id(self, turn_id: str) -> str:
        return f"fish_{self._conn_tag}_{turn_id}"

    def _on_turn_interim(self, event: dict[str, Any]) -> None:
        self._caller_heard_at = time.time()
        turn_id = str(event.get("turn_id"))
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=self._item_id(turn_id),
                transcript=str(event.get("text") or ""),
                is_final=False,
                turn_started_at=self._turn_started_at.get(turn_id),
            ),
        )

    def _on_turn_eager(self, event: dict[str, Any]) -> None:
        eager_id = str(event.get("eager_id") or "")
        text = str(event.get("text") or "").strip()
        if not eager_id or not text:
            return
        self._caller_heard_at = time.time()

        self._cancel_speculative()
        reply = self._new_reply()
        reply.eager_id = eager_id
        self._speculative = reply

        user_texts: list[str] = []
        for held_text, _ in self._held_asides:
            user_texts.append(held_text)
        user_texts.append(text)
        self._start_llm(reply, user_texts=user_texts)

    def _on_turn_resumed(self, event: dict[str, Any]) -> None:
        self._caller_heard_at = time.time()
        self._drop_eager_transcripts()
        speculative = self._speculative
        if speculative is not None and speculative.eager_id == event.get("eager_id"):
            self._cancel_speculative()

    def _on_turn_committed(self, event: dict[str, Any]) -> None:
        turn_id = str(event.get("turn_id") or "")
        text = str(event.get("text") or "").strip()
        started_at = self._turn_started_at.pop(turn_id, None)
        if not text:
            # nothing was said after all, as with a dropped turn
            self._cancel_speculative()
            self._resume_cut_if_quiet()
            return

        if event.get("kind") == "aside":
            self._on_aside(text)
            return

        # a real turn: the reply it cut is not picked up again, and a reply still being
        # written for an earlier turn would answer without it
        self._drop_cut()
        for reply in list(self._replies.values()):
            if reply.exposed and not reply.done:
                self._cancel_reply(reply)
        self._take_held_asides()
        self._add_user_turn(self._item_id(turn_id), text, started_at)

        speculative = self._speculative
        approved = event.get("approved_eager_id")
        if speculative is not None and approved and speculative.eager_id == approved:
            self._speculative = None
            self._expose(speculative)
            return

        self._cancel_speculative()
        reply = self._new_reply()
        self._expose(reply)
        self._start_llm(reply)

    def _on_aside(self, text: str) -> None:
        # speech not meant for the agent stops nothing and gets no reply of its own
        over_reply = self._reply_in_flight()
        self._cancel_speculative()

        # Fish Audio already called an "mm-hmm" a backchannel; it asks for nothing
        backchannel = text == self._last_backchannel
        self._last_backchannel = ""

        answerable = self._opts.answer_asides and _HAS_WORDS.search(text) and not backchannel
        if (over_reply or self._held_asides) and answerable:
            # said over a reply, it may be the user talking over the agent without Fish
            # Audio taking it for a turn: the LLM gets the words once the reply has ended
            self._held_asides.append((text, time.time()))
            if self._aside_task is None or self._aside_task.done():
                self._aside_task = self._tasks.spawn(self._release_asides_task())
            return

        self._resume_cut_if_quiet()

    def _on_turn_dropped(self, event: dict[str, Any]) -> None:
        self._drop_eager_transcripts()
        self._turn_started_at.pop(str(event.get("turn_id") or ""), None)
        self._caller_heard_at = None
        # the sound was not a turn: nothing answers it, and a reply it stopped carries on
        self._cancel_speculative()
        self._resume_cut()

    def _on_reply_started(self, event: dict[str, Any]) -> None:
        reply = self._replies.get(str(event.get("reply_id")))
        if reply is None:
            return
        reply.started = True

    def _on_reply_progress(self, event: dict[str, Any]) -> None:
        reply = self._replies.get(str(event.get("reply_id")))
        if reply is None:
            return
        spoken_chars = int(event.get("spoken_chars") or 0)
        self._push_heard_text(reply, reply.sent_text[:spoken_chars])

    def _on_reply_interrupted(self, event: dict[str, Any]) -> None:
        reply = self._replies.get(str(event.get("reply_id")))
        if reply is None:
            return
        reply.wire_stopped = True
        if event.get("by") == "caller":
            self._caller_heard_at = time.time()
        self._push_heard_text(reply, str(event.get("heard_text") or ""))

    def _on_reply_done(self, event: dict[str, Any]) -> None:
        reply = self._replies.pop(str(event.get("reply_id")), None)
        if reply is None:
            return
        reply.done = True
        reply.wire_stopped = True
        if reply is self._speculative:
            self._speculative = None

        status = event.get("status")
        heard_text = str(event.get("heard_text") or "")
        unheard_text = str(event.get("unheard_text") or "")

        if heard_text.strip():
            self._push_heard_text(reply, heard_text)
            message = llm.ChatMessage(
                id=reply.message_id,
                role="assistant",
                content=[heard_text],
                created_at=reply.first_audio_at or time.time(),
                interrupted=status == "interrupted",
            )
            self._insert_message(reply, message)

        if status == "failed":
            logger.warning(
                "Fish Audio could not speak a reply",
                extra={"reason": event.get("reason"), "reply_id": reply.id},
            )

        cut_by_caller = status == "interrupted" and event.get("by") == "caller"
        stopped_early = status == "partial"
        if (cut_by_caller or stopped_early) and reply.exposed and not reply.cancelled:
            previous = self._cut
            if previous is not None:
                self._stop_writing(previous)
            self._cut = _Cut(reply=reply, unheard_text=unheard_text, created_at=time.time())
            if stopped_early:
                # Fish Audio stopped by itself, so nothing is coming that would resume it
                if reply.resumed:
                    # it is not picked up a second time, so nothing is left to write for
                    self._drop_cut()
                else:
                    self._resume_cut()

        self._close_reply(reply)

    # -- replies -----------------------------------------------------------------------

    def _new_reply(self) -> _Reply:
        reply = _Reply(id=utils.shortuuid("reply_"), message_id=utils.shortuuid("item_"))
        self._replies[reply.id] = reply
        return reply

    def _expose(self, reply: _Reply) -> None:
        """The reply answers the conversation: its tool calls may run."""
        reply.exposed = True
        reply.eager_id = None

        held_calls = reply.held_calls
        reply.held_calls = []
        for call in held_calls:
            self._deliver_call(reply, call)

        self._maybe_close(reply)

    def _deliver_call(self, reply: _Reply, call: llm.FunctionCall) -> None:
        if reply.closed:
            logger.warning(
                "dropping a tool call from a reply that already ended",
                extra={"function": call.name, "reply_id": reply.id},
            )
            return
        # a call written for an eager turn is placed after the turn that committed it
        call.created_at = time.time()
        if reply.first_call_id is None:
            reply.first_call_id = call.id
        self._history.insert(call)
        self.emit("function_call", call)

    def _maybe_close(self, reply: _Reply) -> None:
        """Close the reply once nothing more can come of it."""
        nothing_to_say = reply.llm_done and not reply.sent_first
        if reply.exposed and (reply.done or nothing_to_say):
            reply.done = True
            self._close_reply(reply)
            self._replies.pop(reply.id, None)

    def _close_reply(self, reply: _Reply) -> None:
        if reply.closed:
            return
        reply.closed = True
        if reply.exposed:
            self._emit_metrics(reply)

    def _cancel_reply(self, reply: _Reply) -> None:
        reply.cancelled = True
        if reply.llm_task is not None:
            reply.llm_task.cancel()
        if reply.sent_first and not reply.done:
            self._send({"type": "reply.cancel", "reply_id": reply.id})
        reply.wire_stopped = True
        self._close_reply(reply)
        if not reply.sent_first:
            # nothing reached Fish Audio, so no reply.done will come for it
            self._replies.pop(reply.id, None)

    def _cancel_speculative(self) -> None:
        speculative = self._speculative
        if speculative is None:
            return
        self._speculative = None
        self._cancel_reply(speculative)

    def _reply_in_flight(self) -> bool:
        """Whether a reply is being said, or written for a turn Fish Audio committed."""
        return any(r.exposed and not r.done for r in self._replies.values())

    def _reset_replies(self, reason: str) -> None:
        for reply in list(self._replies.values()):
            reply.cancelled = True
            if reply.llm_task is not None:
                reply.llm_task.cancel()
            self._close_reply(reply)
        if self._replies:
            logger.debug("Fish Audio replies dropped", extra={"reason": reason})
        self._replies.clear()
        self._speculative = None
        self._drop_cut()
        self._held_asides = []
        self._last_backchannel = ""
        self._turn_started_at = {}
        self._caller_heard_at = None
        self._drop_eager_transcripts()
        for turn in self._untranscribed_turns:
            turn.is_on_this_connection = False

    # -- transcribing turns with the user's own stt --------------------------------------

    def _emit_error(self, error: Exception, *, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._converse_model.label,
                error=error,
                recoverable=recoverable,
            ),
        )

    def _on_stt_error(self, error: Exception) -> None:
        if isinstance(error, SilentSTTError):
            # the user may only have coughed, which is no reason to end the session
            self._emit_error(error, recoverable=True)
            return
        self._stt_failures += 1
        self._emit_error(error, recoverable=self._stt_failures <= _MAX_STT_FAILURES)

    def _on_stt_metrics(self, metrics: AgentMetrics) -> None:
        self.emit("metrics_collected", metrics)

    async def _transcribe_turn(self, event: dict[str, Any]) -> _Transcript:
        assert self._transcriber is not None
        start_ms, end_ms = _turn_span(event)
        try:
            text = await self._transcriber.transcribe(start_ms, end_ms)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # a failure only if the turn is committed: the user may go on talking
            return _Transcript("", error=e)
        return _Transcript(text)

    def _committed_text(self, transcript: _Transcript) -> str:
        if transcript.error is not None:
            # the words of one turn are lost; the next one is a new request
            self._on_stt_error(transcript.error)
        return transcript.text

    def _drop_eager_transcripts(self) -> None:
        self._untranscribed_eager_id = ""
        for transcript in self._eager_transcripts.values():
            transcript.cancel()
        self._eager_transcripts = {}

    def _transcribe_eager(self, event: dict[str, Any]) -> None:
        eager_id = str(event.get("eager_id") or "")
        self._caller_heard_at = time.time()
        # the words so far changed, so a reply written for the last eager turn is no use
        self._cancel_speculative()
        self._drop_eager_transcripts()
        self._untranscribed_eager_id = eager_id
        transcript = self._tasks.spawn(self._transcribe_turn(event))
        self._eager_transcripts[eager_id] = transcript
        self._tasks.spawn(self._eager_task(event, transcript))

    async def _eager_task(
        self, event: dict[str, Any], transcript_task: asyncio.Task[_Transcript]
    ) -> None:
        transcript = await transcript_task
        if self._untranscribed_eager_id != event.get("eager_id"):
            # the user went on talking, or the turn was committed in the meantime
            return
        self._untranscribed_eager_id = ""
        if self._untranscribed_turns:
            # a reply written now would not know of the turn before
            return
        self._on_turn_eager({**event, "text": transcript.text})

    def _transcribe_committed(self, event: dict[str, Any]) -> None:
        approved_id = str(event.get("approved_eager_id") or "")
        transcript = self._eager_transcripts.pop(approved_id, None)
        self._drop_eager_transcripts()

        if transcript is not None and transcript.done() and not self._untranscribed_turns:
            # right away: the held reply is already on its way, and has to be the framework's
            # by the time its audio arrives
            text = self._latest_text(event, self._committed_text(transcript.result()))
            self._on_turn_committed({**event, "text": text})
            return

        if transcript is None:
            transcript = self._tasks.spawn(self._transcribe_turn(event))
        turn_id = str(event.get("turn_id") or "")
        turn = _UntranscribedTurn(
            event=event,
            transcript=transcript,
            item_id=self._item_id(turn_id),
            started_at=self._turn_started_at.get(turn_id),
        )
        self._untranscribed_turns.append(turn)
        if self._commit_task is None or self._commit_task.done():
            self._commit_task = self._tasks.spawn(self._commit_turns_task())

    async def _commit_turns_task(self) -> None:
        while self._untranscribed_turns:
            turn = self._untranscribed_turns[0]
            text = self._committed_text(await turn.transcript)
            self._untranscribed_turns.popleft()
            if turn.is_on_this_connection:
                text = self._latest_text(turn.event, text)
                self._on_turn_committed({**turn.event, "text": text})
            elif text:
                # too late for a reply, but the user did say it
                self._add_user_turn(turn.item_id, text, turn.started_at)

    def _latest_text(self, event: dict[str, Any], text: str) -> str:
        """The words of a committed turn, as the STT has corrected them since."""
        assert self._transcriber is not None
        start_ms, end_ms = _turn_span(event)
        latest = self._transcriber.latest(start_ms, end_ms)
        if latest is not None:
            if not same_words(latest, text):
                # the held reply answers the old words
                self._cancel_speculative()
            text = latest
        self._transcriber.end_turn(end_ms)
        if text:
            self._stt_failures = 0
        return text

    # -- writing replies ---------------------------------------------------------------

    def _start_llm(
        self,
        reply: _Reply,
        *,
        user_texts: list[str] | None = None,
        instructions: str | None = None,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        chat_ctx = self._build_llm_chat_ctx(user_texts=user_texts, instructions=instructions)
        if not is_given(tool_choice) and self._tool_choice is not None:
            tool_choice = self._tool_choice
        tool_list = tools if is_given(tools) else self._tools.flatten()
        reply.llm_task = self._tasks.spawn(
            self._llm_task(reply, chat_ctx=chat_ctx, tools=tool_list, tool_choice=tool_choice),
            name="fishaudio-converse-llm",
        )

    def _build_llm_chat_ctx(
        self, *, user_texts: list[str] | None, instructions: str | None
    ) -> llm.ChatContext:
        chat_ctx = self._history.copy()

        system_parts: list[str] = []
        if self._instructions:
            system_parts.append(self._instructions)
        if self._opts.text_rules:
            system_parts.append(_text_rules_prompt(self._text_rules))
        if system_parts:
            system_message = llm.ChatMessage(
                role="system", content=["\n\n".join(system_parts)], created_at=0.0
            )
            chat_ctx.items.insert(0, system_message)

        for user_text in user_texts or []:
            chat_ctx.add_message(role="user", content=user_text)
        if instructions:
            chat_ctx.add_message(role="system", content=instructions)
        return chat_ctx

    async def _llm_task(
        self,
        reply: _Reply,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        tool_choice: NotGivenOr[llm.ToolChoice],
    ) -> None:
        try:
            stream = self._llm.chat(
                chat_ctx=chat_ctx,
                tools=tools,
                tool_choice=tool_choice,
                conn_options=self._opts.conn_options,
            )
            async with stream:
                async for chunk in stream:
                    if chunk.usage is not None:
                        reply.usage = chunk.usage
                    delta = chunk.delta
                    if delta is None:
                        continue
                    if delta.content:
                        self._send_reply_text(reply, delta.content)
                    for tool_call in delta.tool_calls:
                        self._on_tool_call(reply, tool_call)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # one reply failed; the session itself still works
            self.emit(
                "error",
                llm.RealtimeModelError(
                    timestamp=time.time(),
                    label=self._converse_model.label,
                    error=e,
                    recoverable=True,
                ),
            )

        self._finish_writing(reply)

    def _finish_writing(self, reply: _Reply) -> None:
        writing: _Reply | None = reply
        while writing is not None:
            # a reply that was cut and picked up again ends with the reply that continues it
            writing.llm_done = True
            self._end_reply_text(writing)
            self._maybe_close(writing)
            writing = writing.continued_by

    def _on_tool_call(self, reply: _Reply, tool_call: llm.FunctionToolCall) -> None:
        if reply.continued_by is not None:
            self._on_tool_call(reply.continued_by, tool_call)
            return

        call = llm.FunctionCall(
            call_id=tool_call.call_id,
            name=tool_call.name,
            arguments=tool_call.arguments,
            extra=tool_call.extra or {},
        )
        if reply.wire_stopped or not reply.exposed:
            # not this reply's to run yet: the turn is not committed, or the reply was cut
            reply.held_calls.append(call)
            return

        if reply.sent_first:
            # say what was written before the call while the tool runs
            self._send({"type": "reply.text", "reply_id": reply.id, "text": "", "flush": True})
        self._deliver_call(reply, call)

    def _send_reply_text(self, reply: _Reply, text: str) -> None:
        if not text:
            return
        if reply.continued_by is not None:
            self._send_reply_text(reply.continued_by, text)
            return
        if reply.wire_stopped:
            reply.unsent_tail += text
            return

        for piece in _split_utf8(text, self._max_text_bytes):
            frame: dict[str, Any] = {"type": "reply.text", "reply_id": reply.id, "text": piece}
            if not reply.sent_first:
                reply.sent_first = True
                if reply.eager_id is not None:
                    # Fish Audio holds the speech until it commits the turn
                    frame["for"] = reply.eager_id
            self._send(frame)

        reply.sent_text += text

    def _end_reply_text(self, reply: _Reply) -> None:
        if not reply.sent_first or reply.sent_last or reply.wire_stopped:
            return
        reply.sent_last = True
        self._send({"type": "reply.text", "reply_id": reply.id, "text": "", "last": True})

    # -- turns the caller did not take ------------------------------------------------

    def _add_user_turn(self, item_id: str, text: str, started_at: float | None) -> None:
        message = llm.ChatMessage(
            id=item_id,
            role="user",
            content=[text],
            created_at=started_at or time.time(),
            transcript_confidence=1.0,
        )
        self._history.insert(message)
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id,
                transcript=text,
                is_final=True,
                turn_started_at=started_at,
            ),
        )

    def _insert_message(self, reply: _Reply, message: llm.ChatMessage) -> None:
        first_call: llm.FunctionCall | None = None
        if reply.first_call_id is not None:
            found = self._history.get_by_id(reply.first_call_id)
            if isinstance(found, llm.FunctionCall):
                first_call = found
        if first_call is None:
            self._history.insert(message)
            return

        # the reply spoke and then called a tool: its words come before the call, though
        # their audio started after it
        message.created_at = min(message.created_at, first_call.created_at)
        index = self._history.items.index(first_call)
        self._history.items.insert(index, message)

    def _resume_cut(self) -> None:
        """Say the rest of the reply the caller cut, under a new reply."""
        cut = self._cut
        self._cut = None
        if cut is None or self._closing:
            return
        if time.time() - cut.created_at > _CUT_RESUME_WINDOW:
            self._stop_writing(cut)
            return

        cut_reply = cut.reply
        llm_task = cut_reply.llm_task
        still_writing = llm_task is not None and not llm_task.done()
        text = cut.unheard_text + cut_reply.unsent_tail
        calls = cut_reply.held_calls
        cut_reply.unsent_tail = ""
        cut_reply.held_calls = []
        if not still_writing and not text.strip() and not calls:
            return

        reply = self._new_reply()
        reply.resumed = True
        self._expose(reply)
        self._send_reply_text(reply, text)
        for call in calls:
            self._deliver_call(reply, call)

        if still_writing:
            # the unheard text is said right away, and what the LLM adds follows it
            cut_reply.continued_by = reply
            reply.llm_task = llm_task
            return
        self._finish_writing(reply)

    def _resume_cut_if_quiet(self) -> None:
        # an STT can take so long over a turn that the caller is already on the next one,
        # which then decides what becomes of the reply
        if self._caller_heard_at is None:
            self._resume_cut()

    def _drop_cut(self) -> None:
        """Forget the reply the caller cut: it is not picked up again."""
        cut = self._cut
        self._cut = None
        if cut is not None:
            self._stop_writing(cut)

    def _stop_writing(self, cut: _Cut) -> None:
        # the LLM kept writing in case the reply resumed
        if cut.reply.llm_task is not None:
            cut.reply.llm_task.cancel()

    def _take_held_asides(self) -> None:
        held = self._held_asides
        self._held_asides = []
        for text, heard_at in held:
            self._add_user_turn(utils.shortuuid("fish_aside_"), text, heard_at)

    async def _release_asides_task(self) -> None:
        while self._held_asides:
            await asyncio.sleep(_ASIDE_POLL_INTERVAL)
            caller_heard_at = self._caller_heard_at
            caller_may_commit = (
                caller_heard_at is not None and time.time() - caller_heard_at < _CALLER_COMMIT_WAIT
            )
            if caller_may_commit or self._untranscribed_turns:
                continue
            # a reply written for an eager turn already has these words
            if self._reply_in_flight() or self._speculative is not None:
                continue
            if not self._held_asides:
                return

            # nothing is in the way any more: the words get an answer of their own
            self._drop_cut()
            self._take_held_asides()
            reply = self._new_reply()
            self._expose(reply)
            self._start_llm(reply)

    # -- metrics -----------------------------------------------------------------------

    def _emit_metrics(self, reply: _Reply) -> None:
        duration = time.time() - reply.created_at
        ttft: float | None = None
        if reply.first_audio_at is not None:
            ttft = reply.first_audio_at - reply.created_at

        usage = reply.usage or TokenUsage()
        tokens_per_second = 0.0
        if duration > 0:
            tokens_per_second = usage.output_tokens / duration

        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                request_id=reply.id,
                timestamp=reply.created_at,
                label=self._converse_model.label,
                duration=duration,
                ttft=ttft,
                cancelled=reply.cancelled,
                tokens=usage,
                tokens_per_second=tokens_per_second,
                metadata=Metadata(
                    model_name=self._llm.model,
                    model_provider=self._llm.provider,
                ),
            ),
        )


def _turn_span(event: dict[str, Any]) -> tuple[int, int]:
    """Where the turn is in the caller audio Fish Audio was sent, in milliseconds."""
    start_ms = int(event.get("audio_start_ms") or 0)
    end_ms = int(event.get("audio_end_ms") or 0)
    return start_ms, end_ms


def _error_kind(code: str) -> Literal["invalid_request", "quota", "server"]:
    """What a fatal Fish Audio error means for another attempt."""
    if code.startswith("invalid_"):
        # the session.start was refused; a new attempt would be refused too
        return "invalid_request"
    if "spend_limit" in code or "quota" in code:
        return "quota"
    return "server"


def _pack(frame: dict[str, Any]) -> bytes:
    # msgpack is untyped; packb returns the packed bytes unless autoreset is off
    packed = msgpack.packb(frame, use_bin_type=True)
    if not isinstance(packed, bytes):
        raise TypeError(f"msgpack.packb returned {type(packed).__name__}")
    return packed


class _ReplyGate:
    """The gate of a session's output, which the session decides for each frame as it publishes
    it: the gate reads the decisions in the same order."""

    def __init__(self) -> None:
        self._decisions: collections.deque[bool] = collections.deque()

    def decide(self, open: bool) -> None:
        self._decisions.append(open)

    def update(self, frame: rtc.AudioFrame) -> bool:
        return self._decisions.popleft() if self._decisions else False

    def deactivate(self) -> None:
        pass


def _rms(data: bytes) -> float:
    """The RMS of 16-bit PCM, from 0 to 1, as the audio gate measures it."""
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float64)
    if not len(samples):
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)) / 32768)


def _audio_frame(data: bytes) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=data,
        sample_rate=SAMPLE_RATE,
        num_channels=NUM_CHANNELS,
        samples_per_channel=len(data) // 2,
    )


def _split_utf8(text: str, max_bytes: int) -> list[str]:
    """Split text into pieces of at most ``max_bytes`` UTF-8 bytes each."""
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]

    pieces: list[str] = []
    piece = ""
    piece_bytes = 0
    for char in text:
        char_bytes = len(char.encode("utf-8"))
        if piece and piece_bytes + char_bytes > max_bytes:
            pieces.append(piece)
            piece = ""
            piece_bytes = 0
        piece += char
        piece_bytes += char_bytes
    if piece:
        pieces.append(piece)
    return pieces


def _text_rules_prompt(text_rules: dict[str, Any]) -> str:
    """Fish Audio's rules for text its voice will speak, as lines for the system prompt."""
    lines = [
        "Your replies are spoken aloud word for word by a voice model.",
        "- Write only the words to say. No markdown, lists, emojis or stage directions.",
        "- Chat history shows only what the user heard of your replies before interrupting.",
    ]

    if text_rules.get("numbers") == "spoken":
        lines.append("- Write numbers as spoken words, for example 'twenty five'.")
    if text_rules.get("ack_in_t") is False:
        lines.append(
            "- Do not open a reply with an acknowledgement such as 'Okay,', 'Sure,' or "
            "'Got it,'. The voice adds its own."
        )

    avoid = text_rules.get("avoid") or []
    if "colon" in avoid:
        lines.append("- Do not put a colon after a word. Use a comma instead.")
    if "semicolon" in avoid:
        lines.append("- Do not use semicolons. Use commas or separate sentences.")
    if "spaced_dash" in avoid:
        lines.append("- Do not use dashes between words. Use commas instead.")
    return "\n".join(lines)
