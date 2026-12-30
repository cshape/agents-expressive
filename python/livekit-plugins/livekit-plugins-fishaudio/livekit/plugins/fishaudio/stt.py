from __future__ import annotations

import os
import time
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal, NotRequired, TypedDict, assert_never

import msgpack
from pydantic import Field, TypeAdapter, ValidationError

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    APIError,
    APIStatusError,
    LanguageCode,
    stt,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.voice.io import TranscriptChunk

from .log import logger
from .models import STTModels, TurnDetectionMode
from .tts import DEFAULT_BASE_URL, USER_AGENT

DEFAULT_STT_MODEL: STTModels = "transcribe-stream-2"

_SAMPLE_RATES = (8000, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
_PROTOCOL_VERSION = 1
# Fish Audio recommends sending 20-40 ms of audio per message.
_CHUNK_MS = 20
# The server closes a session after 30 s without a client message.
_KEEPALIVE_INTERVAL = 10.0
_MAX_TERMS = 100
_MAX_TERM_CHARS = 32
_MAX_HISTORY_ITEMS = 32
_MAX_HISTORY_CHARS = 2000
# The errors announcing that the server ends the session: it commits the open turn, then closes
# (1012 or 4413), and a new session continues where it left off.
_SESSION_ENDING_ERRORS = ("server_restarting", "max_duration_exceeded")
_SILENCE_TIMEOUT_RANGE_MS: dict[TurnDetectionMode, tuple[int, int]] = {
    "auto": (3000, 60000),
    "vad": (300, 60000),
    "manual": (300, 60000),
}


# Fish Audio's realtime ASR speaks msgpack: one map a binary frame, tagged by ``type``. Each
# received message declares only the fields read; a type the stream does not read is skipped.


class _Word(TypedDict):
    text: str
    start_ms: int
    end_ms: int


class _SessionStarted(TypedDict):
    type: Literal["session_started"]
    session_id: str
    request_id: str


class _Configured(TypedDict):
    type: Literal["configured"]
    ok: bool
    message: NotRequired[str]


class _Error(TypedDict):
    type: Literal["error"]
    code: int
    error_type: str
    message: str
    recoverable: bool
    request_id: NotRequired[str]


class _SpeechStart(TypedDict):
    type: Literal["speech_start"]
    turn_index: int
    audio_ms: int


class _UserTurnTaken(TypedDict):
    type: Literal["user_turn_taken"]
    turn_index: int
    audio_ms: int


class _Draft(TypedDict):
    type: Literal["draft"]
    turn_index: int
    text: str
    language_code: NotRequired[str]


class _EagerEndOfTurn(TypedDict):
    type: Literal["eager_end_of_turn"]
    turn_index: int
    text: str
    language_code: NotRequired[str]


class _Committed(TypedDict):
    type: Literal["committed"]
    turn_index: int
    text: str
    audio_start_ms: int
    audio_end_ms: int
    # a missing value counts as a user turn
    user_turn: NotRequired[bool]
    turn_kind: NotRequired[str]
    language_code: NotRequired[str]
    # absent on a degraded commit, or with ignore_timestamps
    words: NotRequired[list[_Word]]


class _SessionDone(TypedDict):
    type: Literal["session_done"]


_Inbound = (
    _SessionStarted
    | _Configured
    | _Error
    | _SpeechStart
    | _UserTurnTaken
    | _Draft
    | _EagerEndOfTurn
    | _Committed
    | _SessionDone
)
_INBOUND: TypeAdapter[_Inbound] = TypeAdapter(Annotated[_Inbound, Field(discriminator="type")])
_INBOUND_TYPES = frozenset(
    {
        "session_started",
        "configured",
        "error",
        "speech_start",
        "user_turn_taken",
        "draft",
        "eager_end_of_turn",
        "committed",
        "session_done",
    }
)


class _AudioFormat(TypedDict):
    format: Literal["pcm_s16le"]
    sample_rate: int
    channels: int


class _TurnDetection(TypedDict, total=False):
    mode: TurnDetectionMode
    eager: bool
    silence_timeout_ms: int


class _Results(TypedDict, total=False):
    drafts: bool
    ignore_timestamps: bool
    diarize: bool
    tag_audio_events: bool


class _ContextItem(TypedDict):
    role: Literal["user", "assistant"]
    text: str


class _Context(TypedDict, total=False):
    history: list[_ContextItem]
    terms: list[str]


class _Config(TypedDict):
    type: Literal["config"]
    protocol_version: int
    audio: _AudioFormat
    turn_detection: _TurnDetection
    results: _Results
    context: NotRequired[_Context]


class _Configure(TypedDict):
    type: Literal["configure"]
    turn_detection: NotRequired[_TurnDetection]
    results: NotRequired[_Results]
    context: NotRequired[_Context]


class _ContextAdd(TypedDict):
    type: Literal["context_add"]
    items: list[_ContextItem]


class _Audio(TypedDict):
    type: Literal["audio"]
    data: bytes


class _Control(TypedDict):
    type: Literal["finalize", "keepalive", "audio_done"]


class _AgentSpeaking(TypedDict):
    type: Literal["agent_speaking"]
    speaking: bool


_Outbound = _Config | _Configure | _ContextAdd | _Audio | _Control | _AgentSpeaking


def _pack(message: _Outbound) -> bytes:
    # msgpack is untyped; packb returns the packed bytes unless autoreset is off
    packed = msgpack.packb(message, use_bin_type=True)
    if not isinstance(packed, bytes):
        raise TypeError(f"msgpack.packb returned {type(packed).__name__}")
    return packed


@dataclass
class _STTOptions:
    model: STTModels | str
    sample_rate: int
    base_url: str
    turn_detection_mode: TurnDetectionMode
    eager_eot: bool
    silence_timeout_ms: NotGivenOr[int]
    interim_results: bool
    tag_audio_events: bool
    keyterms: list[str]

    def get_ws_url(self, path: str) -> str:
        return f"{self.base_url.replace('http', 'ws', 1)}{path}"


@dataclass
class _Turn:
    index: int
    start_ms: int
    user_turn: bool = False
    draft: str = ""


class STT(stt.STT):
    def __init__(
        self,
        *,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        model: STTModels | str = DEFAULT_STT_MODEL,
        sample_rate: int = 16000,
        turn_detection_mode: TurnDetectionMode = "auto",
        eager_eot: bool = True,
        silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        interim_results: bool = True,
        tag_audio_events: bool = False,
        keyterms: NotGivenOr[list[str]] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Create a new instance of Fish Audio realtime STT.

        See https://docs.fish.audio/api-reference/endpoint/websocket/asr-realtime for more
        details on the Fish Audio realtime ASR WebSocket API.

        Fish Audio detects speech and ends each turn itself: the session's
        ``turn_handling={"turn_detection": "stt"}`` lets it decide when the user is done. With
        the session's own VAD or turn detector, the session commits the words heard so far and
        Fish Audio's final transcript corrects them.

        With ``turn_detection="stt"``, Fish Audio also hears when the agent is speaking, so a
        short acknowledgement such as "mm-hm" or "yeah" doesn't end the agent's reply; "wait,
        stop" still does. This needs ``turn_detection_mode="auto"``, the default. The agent
        counts as speaking from the moment its reply may play, while it plays, and while its
        audio is waited for, up to 2 seconds. The session's VAD can still pause the reply when it
        hears a longer acknowledgement; pass ``vad=None`` to the session to let the agent talk
        on.

        Fish Audio detects the language from the transcript; ``stream(language=...)`` has no
        effect.

        Args:
            api_key: Fish Audio API key. Reads ``FISH_API_KEY`` if unset.
            model: Realtime ASR model: ``"transcribe-stream-1"`` or ``"transcribe-stream-2"``.
                Defaults to ``"transcribe-stream-2"``.
            sample_rate: Sample rate of the audio sent to Fish Audio, in Hz: 8000, 12000,
                16000, 22050, 24000, 32000, 44100 or 48000. Defaults to 16000.
            turn_detection_mode: How Fish Audio ends a turn. ``"auto"`` judges when the user
                has finished and ignores turns that aren't the user's (noise, other speakers),
                though a flush from the session commits the open turn as the user's. ``"vad"``
                ends a turn after ``silence_timeout_ms`` of silence. ``"manual"`` ends a turn
                only when the stream is flushed, which the session does on
                ``commit_user_turn()``; use it for push-to-talk, and don't combine it with
                ``turn_detection="stt"``. Defaults to ``"auto"``.
            eager_eot: Emit a preflight transcript when the turn has probably ended, so
                preemptive generation can start early. ``"auto"`` mode only. Defaults to True.
            silence_timeout_ms: Silence that ends a turn. In ``"auto"`` mode it is a safety net
                (3000-60000, server default 5000); in ``"vad"`` mode it is the endpointing
                delay (300-60000, server default 700); in ``"manual"`` mode it is a safety net
                (300-60000, server default 60000).
            interim_results: Whether to emit interim transcripts. Defaults to True.
            tag_audio_events: Keep sound tags such as ``[laughter]`` in transcripts. Defaults
                to False.
            keyterms: Terms to bias recognition toward. Terms longer than 32 characters are
                dropped, and only the first 100 are kept.
            base_url: Custom base URL. Defaults to ``https://api.fish.audio``.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=interim_results,
                aligned_transcript="word",
                offline_recognize=False,
                keyterms=True,
                chat_context=True,
            )
        )

        fish_api_key = api_key if is_given(api_key) else os.getenv("FISH_API_KEY")
        if not fish_api_key:
            raise ValueError(
                "Fish Audio API key is required, either as argument or set "
                "FISH_API_KEY environment variable"
            )
        self._api_key = fish_api_key

        if sample_rate not in _SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {_SAMPLE_RATES}")
        if is_given(silence_timeout_ms):
            _validate_silence_timeout(turn_detection_mode, silence_timeout_ms)

        self._user_keyterms = list(keyterms) if is_given(keyterms) else []
        self._session_keyterms: list[str] = []
        self._opts = _STTOptions(
            model=model,
            sample_rate=sample_rate,
            base_url=base_url if is_given(base_url) else DEFAULT_BASE_URL,
            turn_detection_mode=turn_detection_mode,
            eager_eot=eager_eot,
            silence_timeout_ms=silence_timeout_ms,
            interim_results=interim_results,
            tag_audio_events=tag_audio_events,
            keyterms=_sanitize_terms(self._user_keyterms),
        )
        # the agent's recent replies, which seed the context of each new stream
        self._agent_history: deque[_ContextItem] = deque(maxlen=_MAX_HISTORY_ITEMS)
        # whether the agent speaks, as the session last said; each new session hears it
        self._agent_speaking = False
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "fishaudio"

    async def _recognize_impl(
        self,
        buffer: list[rtc.AudioFrame] | rtc.AudioFrame,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError(
            "Fish Audio realtime STT does not support non-streaming recognize"
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        stream = SpeechStream(
            stt=self, opts=self._opts, conn_options=conn_options, api_key=self._api_key
        )
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        eager_eot: NotGivenOr[bool] = NOT_GIVEN,
        silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        tag_audio_events: NotGivenOr[bool] = NOT_GIVEN,
        keyterms: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        """Update options mid-session. Active streams apply them without reconnecting."""
        if is_given(silence_timeout_ms):
            _validate_silence_timeout(self._opts.turn_detection_mode, silence_timeout_ms)
            self._opts.silence_timeout_ms = silence_timeout_ms
        if is_given(eager_eot):
            self._opts.eager_eot = eager_eot
        if is_given(tag_audio_events):
            self._opts.tag_audio_events = tag_audio_events
        new_keyterms: NotGivenOr[list[str]] = NOT_GIVEN
        if is_given(keyterms):
            self._user_keyterms = list(keyterms)
            new_keyterms = self._merge_keyterms()

        for stream in self._streams:
            stream._update_options(
                eager_eot=eager_eot,
                silence_timeout_ms=silence_timeout_ms,
                tag_audio_events=tag_audio_events,
                keyterms=new_keyterms,
            )

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        if keyterms == self._session_keyterms:
            return
        self._session_keyterms = list(keyterms)
        new_keyterms = self._merge_keyterms()
        for stream in self._streams:
            stream._update_options(keyterms=new_keyterms)

    def _push_conversation_item(self, role: str, text: str) -> None:
        # Fish Audio adds committed user turns to its context on its own;
        # the agent's replies help it judge whether the next speech is a user turn.
        if role != "assistant" or not text:
            return
        item = _ContextItem(role="assistant", text=text[-_MAX_HISTORY_CHARS:])
        self._agent_history.append(item)
        for stream in self._streams:
            stream._add_context(item)

    def _update_agent_speaking(self, speaking: bool) -> None:
        # a user_backchannel then stands for an acknowledgement that takes no turn
        if speaking == self._agent_speaking:
            return
        self._agent_speaking = speaking
        for stream in self._streams:
            stream._send_agent_speaking(speaking)

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()

    def _merge_keyterms(self) -> list[str]:
        merged = _sanitize_terms(self._user_keyterms + self._session_keyterms)
        self._opts.keyterms = merged
        return merged


class SpeechStream(stt.WebSocketStream[_Inbound, bytes]):
    """One Fish Audio session a connection. The server's turns are the speech: in ``"auto"``
    mode a turn becomes the user's speech once Fish Audio says the user took it, so noise and
    other voices start no speech."""

    # audio_done is answered by the open turn's commit and session_done, then a close
    completion: ClassVar[stt.Completion] = "session_finished"
    provider_vad = True
    frame_ms = _CHUNK_MS
    keepalive = stt.Keepalive(every=_KEEPALIVE_INTERVAL, frame=_pack(_Control(type="keepalive")))

    def __init__(
        self,
        *,
        stt: STT,
        opts: _STTOptions,
        conn_options: APIConnectOptions,
        api_key: str,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._fish_stt = stt
        self._opts = opts
        self._api_key = api_key
        # this conversation so far, sent as context when a session starts
        self._history: deque[_ContextItem] = deque(stt._agent_history, maxlen=_MAX_HISTORY_ITEMS)
        self._session_id: str | None = None
        self._language = LanguageCode("en")
        self._turn: _Turn | None = None
        # seconds of audio this attempt sent, and where the connection's session audio starts
        # in it: Fish Audio's times count from each session's first audio
        self._audio_sent = 0.0
        self._session_audio_start = 0.0
        # wall-clock time of the session's first audio
        self._session_started_at: float | None = None
        # the session recognized something; and the server ends it once its open turn commits
        self._made_progress = False
        self._ending_session = False

    @property
    def session_id(self) -> str | None:
        """The Fish Audio session id of the current connection, once the server started it."""
        return self._session_id

    async def _run(self) -> None:
        # each attempt's timeline starts at its start_time_offset
        self._audio_sent = 0.0
        await super()._run()

    async def connect(self, conn_options: APIConnectOptions) -> stt.WebSocketTarget:
        self._turn = None
        self._session_id = None
        self._session_audio_start = self._audio_sent
        self._session_started_at = None
        self._made_progress = False
        self._ending_session = False
        if self._fish_stt._agent_speaking:
            # a new session assumes the agent is silent; sent from connect, it follows the config
            self._send_agent_speaking(True)
        return stt.WebSocketTarget(
            self._opts.get_ws_url("/v1/asr/realtime"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "User-Agent": USER_AGENT,
                "model": self._opts.model,
            },
            request_id_header="x-request-id",
        )

    def setup(self) -> bytes:
        # the config carries every change made so far
        return _pack(self._config())

    def decode(self, frame: bytes | str) -> _Inbound | None:
        return _decode(frame)

    def encode(self, item: rtc.AudioFrame | stt.Flush | stt.EndOfAudio) -> bytes | None:
        match item:
            case rtc.AudioFrame():
                if self._session_started_at is None:
                    self._session_started_at = time.time()
                self._audio_sent += item.duration
                return _pack(_Audio(type="audio", data=bytes(item.data)))
            case stt.Flush():
                if self._turn is None and not self.input.closed:
                    # Fish Audio ignores a finalize without an open turn: no reply is owed. (Once
                    # the input ended, the session's end answers it.)
                    self._core_attempts.complete_response()
                return _pack(_Control(type="finalize"))
            case stt.EndOfAudio():
                # the server commits the open turn, sends session_done, then closes with 1000
                return _pack(_Control(type="audio_done"))
            case _:
                assert_never(item)

    def on_message(self, message: _Inbound) -> None:
        if message["type"] == "session_started":
            self._session_id = message["session_id"]
            logger.debug(
                "fish audio stt session started",
                extra={"session_id": self._session_id, "request_id": message["request_id"]},
            )
        elif message["type"] == "configured":
            if not message["ok"]:
                logger.warning(
                    "fish audio stt rejected an options update",
                    extra={"lk.pii.provider_detail": message.get("message")},
                )
        elif message["type"] == "error":
            self._on_error(message)
        elif message["type"] == "speech_start":
            self._made_progress = True
            self._on_speech_start(message)
        elif message["type"] == "user_turn_taken":
            self._made_progress = True
            self._on_user_turn_taken(message)
        elif message["type"] == "draft":
            self._made_progress = True
            self._on_draft(message)
        elif message["type"] == "eager_end_of_turn":
            self._made_progress = True
            self._on_eager_end_of_turn(message)
        elif message["type"] == "committed":
            self._made_progress = True
            self._on_committed(message)
        elif message["type"] == "session_done":
            self.report(stt.SessionFinished())
        else:
            self._skip_unknown_message(message)

    def _config(self) -> _Config:
        turn_detection = _TurnDetection(mode=self._opts.turn_detection_mode)
        if self._opts.turn_detection_mode == "auto":
            turn_detection["eager"] = self._opts.eager_eot
        if is_given(self._opts.silence_timeout_ms):
            turn_detection["silence_timeout_ms"] = self._opts.silence_timeout_ms

        context = _Context()
        if self._history:
            context["history"] = list(self._history)
        if self._opts.keyterms:
            context["terms"] = self._opts.keyterms

        config = _Config(
            type="config",
            protocol_version=_PROTOCOL_VERSION,
            audio=_AudioFormat(format="pcm_s16le", sample_rate=self._opts.sample_rate, channels=1),
            turn_detection=turn_detection,
            results=_Results(
                drafts=self._opts.interim_results,
                ignore_timestamps=False,
                diarize=False,
                tag_audio_events=self._opts.tag_audio_events,
            ),
        )
        if context:
            config["context"] = context
        return config

    def _send_agent_speaking(self, speaking: bool) -> None:
        # while disconnected, the next connection sends it
        self.send_now(_pack(_AgentSpeaking(type="agent_speaking", speaking=speaking)))

    def _add_context(self, item: _ContextItem) -> None:
        self._history.append(item)
        # while disconnected, the next connection's config carries it
        self.send_now(_pack(_ContextAdd(type="context_add", items=[item])))

    def _update_options(
        self,
        *,
        eager_eot: NotGivenOr[bool] = NOT_GIVEN,
        silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        tag_audio_events: NotGivenOr[bool] = NOT_GIVEN,
        keyterms: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        """Send changed options over the live connection; omitted fields keep their values."""
        turn_detection = _TurnDetection()
        if is_given(eager_eot) and self._opts.turn_detection_mode == "auto":
            turn_detection["eager"] = eager_eot
        if is_given(silence_timeout_ms):
            turn_detection["silence_timeout_ms"] = silence_timeout_ms

        results = _Results()
        if is_given(tag_audio_events):
            results["tag_audio_events"] = tag_audio_events

        configure = _Configure(type="configure")
        if turn_detection:
            configure["turn_detection"] = turn_detection
        if results:
            configure["results"] = results
        if is_given(keyterms):
            # replaces the whole list
            configure["context"] = _Context(terms=keyterms)

        if len(configure) > 1:
            # while disconnected, the next connection's config carries the change
            self.send_now(_pack(configure))

    def _current_turn(self, turn_index: int) -> _Turn | None:
        turn = self._turn
        if turn is None or turn.index != turn_index:
            return None
        return turn

    def _on_speech_start(self, message: _SpeechStart) -> None:
        turn = _Turn(index=message["turn_index"], start_ms=message["audio_ms"])
        self._turn = turn
        # in "auto" mode, speech may be noise or another speaker until user_turn_taken
        if self._opts.turn_detection_mode != "auto":
            self._start_user_turn(turn)

    def _on_user_turn_taken(self, message: _UserTurnTaken) -> None:
        turn = self._current_turn(message["turn_index"])
        if turn is None:
            turn = _Turn(index=message["turn_index"], start_ms=message["audio_ms"])
            self._turn = turn
        self._start_user_turn(turn)

    def _start_user_turn(self, turn: _Turn) -> None:
        turn.user_turn = True
        self.report(stt.SpeechStarted(speech_start_time=self._wall_time(turn.start_ms)))
        if turn.draft:
            self.report(stt.Transcript(turn.draft, self._language))

    def _on_draft(self, message: _Draft) -> None:
        turn = self._current_turn(message["turn_index"])
        if turn is None:
            return
        self._detect_language(message.get("language_code"))
        turn.draft = message["text"].strip()
        if turn.user_turn and turn.draft:
            self.report(stt.Transcript(turn.draft, self._language))

    def _on_eager_end_of_turn(self, message: _EagerEndOfTurn) -> None:
        turn = self._current_turn(message["turn_index"])
        if turn is None or not turn.user_turn:
            return
        self._detect_language(message.get("language_code"))
        text = message["text"].strip()
        if text:
            self.report(stt.Transcript(text, self._language, preflight=True))

    def _on_committed(self, message: _Committed) -> None:
        if self._current_turn(message["turn_index"]) is not None:
            self._turn = None

        if not message.get("user_turn", True):
            logger.debug(
                "ignoring a turn that isn't the user's",
                extra={"turn_kind": message.get("turn_kind"), "session_id": self._session_id},
            )
            if self.speaking:
                # retract what was heard of it
                self.report(stt.Transcript("", self._language, final=True))
                self.report(stt.SpeechEnded())
        else:
            self._commit_user_turn(message)

        if self._ending_session:
            self.reconnect("fish audio stt session ended by the server")

    def _commit_user_turn(self, message: _Committed) -> None:
        self.report(stt.SpeechStarted(speech_start_time=self._wall_time(message["audio_start_ms"])))
        self._detect_language(message.get("language_code"))

        offset = self.start_time_offset + self._session_audio_start
        words = [
            TranscriptChunk(
                text=word["text"],
                start_time=offset + word["start_ms"] / 1000,
                end_time=offset + word["end_ms"] / 1000,
                start_time_offset=offset,
            )
            for word in message.get("words", [])
        ]
        if words:
            start_time = words[0].start_time or 0.0
            end_time = words[-1].end_time or 0.0
        else:
            # a degraded commit: no word timings
            start_time = offset + message["audio_start_ms"] / 1000
            end_time = offset + message["audio_end_ms"] / 1000

        # every user turn ends with a final transcript, even an empty one
        text = message["text"].strip()
        self.report(
            stt.Transcript(
                text,
                self._language,
                final=True,
                start_time=start_time,
                end_time=end_time,
                words=words or None,
            )
        )
        self.report(stt.SpeechEnded())
        if text:
            self._history.append(_ContextItem(role="user", text=text[-_MAX_HISTORY_CHARS:]))

    def _on_error(self, message: _Error) -> None:
        error_type = message["error_type"]
        if error_type in _SESSION_ENDING_ERRORS:
            self._on_session_ending(error_type)
            return

        if message["recoverable"]:
            # the session continues (a degraded commit follows an engine_error)
            logger.warning(
                "fish audio stt reported an error",
                extra={
                    "error_type": error_type,
                    "request_id": message.get("request_id"),
                    "lk.pii.provider_detail": message["message"],
                },
            )
            return

        raise APIStatusError(
            "fish audio stt ended the session",
            status_code=message["code"],
            request_id=message.get("request_id"),
            body=error_type,
            detail=message["message"],
        )

    def _on_session_ending(self, error_type: str) -> None:
        """The server commits the open turn, then closes: its close code would fail the
        attempt, so the connection is replaced once the open turn committed. A server restarting
        before the session recognized anything is left to fail the attempt, whose retry waits."""
        logger.debug(
            "fish audio stt session ending",
            extra={"error_type": error_type, "session_id": self._session_id},
        )
        if error_type == "server_restarting" and not self._made_progress:
            return
        if self._turn is None:
            self.reconnect("fish audio stt session ended by the server")
        else:
            self._ending_session = True

    def _detect_language(self, language_code: str | None) -> None:
        # the language stays as last detected when a message is too short to tell
        if language_code:
            self._language = LanguageCode(language_code)

    def _wall_time(self, audio_ms: int) -> float | None:
        """Wall-clock time of a position in this session's audio."""
        if self._session_started_at is None:
            return None
        return self._session_started_at + audio_ms / 1000


def _decode(frame: bytes | str) -> _Inbound | None:
    """A received frame, or None for a message the stream does not read."""
    if isinstance(frame, str):
        # every Fish Audio message is a binary frame
        stt.log_skipped("Fish Audio STT", "a text frame")
        return None
    try:
        value = msgpack.unpackb(frame, raw=False)
    except ValueError as e:
        raise APIError(
            "Fish Audio STT sent a malformed frame", kind="protocol", detail=str(e)
        ) from e
    message_type = value.get("type") if isinstance(value, dict) else None
    if message_type not in _INBOUND_TYPES:
        # turn_resumed, progress, vad, ... or a type Fish Audio added since: named once.
        # After a turn_resumed, the next draft stops the preemptive reply.
        stt.log_skipped("Fish Audio STT", str(message_type))
        return None
    try:
        return _INBOUND.validate_python(value)
    except ValidationError as e:
        raise APIError(
            "Fish Audio STT sent a message that breaks its protocol",
            kind="protocol",
            detail=str(e),
        ) from e


def _validate_silence_timeout(
    turn_detection_mode: TurnDetectionMode, silence_timeout_ms: int
) -> None:
    low, high = _SILENCE_TIMEOUT_RANGE_MS[turn_detection_mode]
    if not low <= silence_timeout_ms <= high:
        raise ValueError(
            f"silence_timeout_ms must be between {low} and {high} "
            f"in {turn_detection_mode!r} turn detection mode"
        )


def _sanitize_terms(terms: list[str]) -> list[str]:
    """Drop terms Fish Audio would reject, since an invalid config ends the session."""
    sanitized: list[str] = []
    seen: set[str] = set()
    too_long = 0
    for raw_term in terms:
        term = raw_term.strip()
        if not term or term in seen:
            continue
        if len(term) > _MAX_TERM_CHARS:
            too_long += 1
            continue
        seen.add(term)
        sanitized.append(term)

    if too_long:
        logger.warning(
            "dropped keyterms that exceed the character limit",
            extra={"dropped_count": too_long, "max_term_chars": _MAX_TERM_CHARS},
        )
    if len(sanitized) > _MAX_TERMS:
        logger.warning(
            "truncated keyterms to the maximum count",
            extra={"max_keyterms": _MAX_TERMS, "keyterm_count": len(sanitized)},
        )
        sanitized = sanitized[:_MAX_TERMS]
    return sanitized
