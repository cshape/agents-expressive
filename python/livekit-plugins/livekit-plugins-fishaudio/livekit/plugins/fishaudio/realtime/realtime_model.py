"""Fish Audio's Realtime API over the shared OpenAI realtime protocol and request lifecycle."""

from __future__ import annotations

import os
from datetime import timedelta

from livekit.agents.llm.openai_protocol import (
    AudioTranscription,
    FishAudioSession,
    OpenAIProtocolModel,
    SemanticVad,
)
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr
from livekit.agents.utils import is_given

from ..models import RealtimeClock, RealtimeModels
from ..tts import USER_AGENT

DEFAULT_MODEL: RealtimeModels = "realtime-1-mini"


class RealtimeModel(OpenAIProtocolModel):
    """Fish Audio's Realtime API, ready to pass to ``AgentSession(llm=)``."""

    _dialect = "fishaudio"
    _provider_label = "livekit.plugins.fishaudio.realtime.realtime_model.RealtimeModel"
    # Fish Audio attributes the plugin's traffic by it, as on its other sockets
    _user_agent = USER_AGENT

    def __init__(
        self,
        *,
        model: RealtimeModels | str = DEFAULT_MODEL,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        clock: RealtimeClock = "wall",
        input_transcription: bool = True,
        turn_detection: NotGivenOr[SemanticVad | None] = NOT_GIVEN,
        api_key: str | None = None,
        base_url: str | None = None,
        max_session_duration: NotGivenOr[timedelta | None] = NOT_GIVEN,
        conn_options: APIConnectOptions | None = None,
    ) -> None:
        """A Fish Audio Realtime API model.

        Args:
            model: ``realtime-1-mini`` by default.
            voice: A Fish Audio voice ID; the server's default voice when not given.
            language: The BCP-47 tag of the language the agent speaks, such as ``"en"``,
                ``"ja"`` or ``"es-MX"``. When not given, the language of each sentence is
                detected as it is spoken.
            clock: What paces the reply audio. ``"wall"`` follows the wall clock. ``"input"``
                follows the caller's audio, so it needs audio pushed without pauses.
            input_transcription: Whether to transcribe the caller's speech.
            turn_detection: How the caller's turns end. The model takes turns by itself by
                default; of the settings, the server reads ``eagerness``, ``create_response`` and
                ``interrupt_response``. ``None`` turns it off, for turns the client ends itself.
            api_key: ``FISH_API_KEY`` by default.
            base_url: ``wss://api.fish.audio/v1/realtime`` by default.
            max_session_duration: How long one connection serves before it is recycled; never
                by default.
            conn_options: The connection's retry and timeout options.

        Raises:
            ValueError: If ``api_key`` is not given and ``FISH_API_KEY`` is not set.

        Examples:
            ```python
            from livekit.agents import AgentSession
            from livekit.plugins import fishaudio

            session = AgentSession(llm=fishaudio.realtime.RealtimeModel())
            ```
        """
        if not (api_key or os.environ.get("FISH_API_KEY")):
            raise ValueError(
                "The api_key client option must be set either by passing api_key "
                "to the client or by setting the FISH_API_KEY environment variable"
            )
        self._fish = FishAudioSession(
            clock=clock, language=language if is_given(language) else None
        )
        super().__init__(
            model=model,
            voice=voice if is_given(voice) else None,
            api_key=api_key,
            base_url=base_url,
            # the server picks the transcription model
            input_audio_transcription=AudioTranscription() if input_transcription else None,
            turn_detection=turn_detection,
            max_session_duration=max_session_duration,
            conn_options=conn_options,
        )

    # Fish's session reads no tool choice, output limit, noise reduction, tracing or truncation
    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        turn_detection: NotGivenOr[SemanticVad | None] = NOT_GIVEN,
        input_transcription: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Change the model's options; every live session sends what changed."""
        self._update_options(
            voice=voice,
            turn_detection=turn_detection,
            input_audio_transcription=(
                (AudioTranscription() if input_transcription else None)
                if is_given(input_transcription)
                else NOT_GIVEN
            ),
        )
