"""Fish Audio RealtimeModel: its settings, the session it opens and its tool replies, over a local
Realtime API peer."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import Agent, APIConnectOptions, VoiceSession, http, llm
from livekit.agents.llm.openai_protocol import SemanticVad
from livekit.plugins import fishaudio
from livekit.plugins.fishaudio import __version__
from tests.fakes import FakeAudioOutput, until

OPTIONS = APIConnectOptions(max_retry=3, retry_interval=0.01, connect_timeout=1, read_timeout=1)


class _FishPeer:
    """Fish's Realtime socket: records what the client sends and acks each item it creates.
    ``refuse`` answers the handshake the way Fish refuses a key."""

    def __init__(self, *, refuse: int | None = None) -> None:
        self.refuse = refuse
        self.connections = 0
        self.query: dict[str, str] = {}
        self.headers: dict[str, str] = {}
        self.received: list[dict[str, Any]] = []
        self.socket: web.WebSocketResponse | None = None

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.connections += 1
        self.query = dict(request.query)
        self.headers = dict(request.headers)
        if self.refuse is not None:
            return web.Response(
                status=self.refuse, headers={"x-fish-error-code": "insufficient_scope"}
            )
        socket = self.socket = web.WebSocketResponse()
        await socket.prepare(request)
        async for message in socket:
            event = json.loads(message.data)
            self.received.append(event)
            if event["type"] == "conversation.item.create":
                added = {"type": "conversation.item.added", "item": event["item"]}
                await socket.send_json({**added, "previous_item_id": None})
        return socket

    async def send(self, **event: object) -> None:
        assert self.socket is not None
        await self.socket.send_json(event)

    def sent(self, event_type: str) -> list[dict[str, Any]]:
        return [event for event in self.received if event["type"] == event_type]


def _model(server: TestServer, **kwargs: Any) -> fishaudio.realtime.RealtimeModel:
    url = str(server.make_url("/v1/realtime").with_scheme("ws"))
    return fishaudio.realtime.RealtimeModel(
        api_key="fake", base_url=url, conn_options=OPTIONS, **kwargs
    )


async def _start(
    peer: _FishPeer, model: fishaudio.realtime.RealtimeModel, agent: Agent | None = None
) -> VoiceSession:
    session = VoiceSession(llm=model, vad=None)
    session.output.audio = FakeAudioOutput()
    await session.start(agent or Agent(instructions="Answer."), room=None)
    return session


def test_capabilities() -> None:
    model = fishaudio.realtime.RealtimeModel(api_key="fake")
    capabilities = model.capabilities

    assert model.model == "realtime-1-mini"
    assert model.provider == "fishaudio"
    assert capabilities.turn_detection is True
    assert capabilities.can_disable_turn_detection is True
    assert capabilities.user_transcription is True
    # the server continues the reply after a tool result, so the framework must not ask
    assert capabilities.auto_tool_reply_generation is True
    assert capabilities.per_response_tool_choice is False


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FISH_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FISH_API_KEY"):
        fishaudio.realtime.RealtimeModel()


def test_empty_api_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # an OpenAI key must never be sent to Fish Audio
    monkeypatch.setenv("FISH_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-fish")
    with pytest.raises(ValueError, match="FISH_API_KEY"):
        fishaudio.realtime.RealtimeModel(api_key="")


def test_turn_detection_the_caller_set_is_not_turned_off() -> None:
    # detecting turns without answering them is a setting, not a request for manual turns
    detect_only = SemanticVad(create_response=False)
    model = fishaudio.realtime.RealtimeModel(api_key="fake", turn_detection=detect_only)

    assert model.capabilities.can_disable_turn_detection is False


async def test_the_session_carries_the_fish_settings() -> None:
    peer = _FishPeer()
    app = web.Application()
    app.router.add_get("/v1/realtime", peer.handle)
    async with TestServer(app) as server, http.open():
        model = _model(
            server, voice="0123456789abcdef0123456789abcdef", language="en_us", clock="input"
        )
        session = await _start(peer, model)
        await until(lambda: peer.sent("session.update"), "the session is configured")
        await session.aclose()

    assert peer.query == {"model": "realtime-1-mini"}
    assert peer.headers["Authorization"] == "Bearer fake"
    assert peer.headers["User-Agent"] == f"livekit-plugins-fishaudio/{__version__}"
    first = peer.sent("session.update")[0]["session"]
    assert first["type"] == "realtime"
    assert first["audio"]["input"]["turn_detection"] == {"type": "semantic_vad"}
    assert first["audio"]["input"]["transcription"] == {}
    assert first["audio"]["output"]["voice"] == "0123456789abcdef0123456789abcdef"
    # fish ignores a tag it can't read, so "en_us" would be dropped silently
    assert first["fish"] == {"clock": "input", "language": "en-US"}
    assert not {"model", "max_output_tokens", "tracing", "tool_choice"} & set(first)


async def test_a_refused_key_is_not_retried() -> None:
    peer = _FishPeer(refuse=403)
    app = web.Application()
    app.router.add_get("/v1/realtime", peer.handle)
    errors: list[Any] = []
    async with TestServer(app) as server, http.open():
        session = VoiceSession(llm=_model(server), vad=None)
        session.output.audio = FakeAudioOutput()
        session.on("error", errors.append)
        await session.start(Agent(instructions="Answer."), room=None)
        await until(lambda: errors, "the refusal is reported")
        await asyncio.sleep(0.1)
        await session.aclose()

    assert peer.connections == 1
    assert "the API key does not have access (insufficient_scope)" in str(errors[0].error)
    assert errors[0].error.recoverable is False


@llm.function_tool
async def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return "sunny"


async def test_a_tool_result_is_answered_by_the_server_alone() -> None:
    """Fish continues the reply once it has the result: a response.create after it would ask for a
    second reply."""
    peer = _FishPeer()
    app = web.Application()
    app.router.add_get("/v1/realtime", peer.handle)
    audio = FakeAudioOutput()
    async with TestServer(app) as server, http.open():
        session = VoiceSession(llm=_model(server), vad=None)
        session.output.audio = audio
        await session.start(Agent(instructions="Answer.", tools=[get_weather]), room=None)
        await until(lambda: peer.sent("session.update"), "the session is configured")

        call_id = "call_0532b63ae73d4a468bb2527320e72d0b"  # longer than OpenAI's 32
        call = {
            "id": "item_call",
            "type": "function_call",
            "call_id": call_id,
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
        }
        await peer.send(type="response.created", response={"id": "resp_1"})
        await peer.send(type="conversation.item.added", previous_item_id=None, item=call)
        await peer.send(type="response.output_item.done", response_id="resp_1", item=call)
        await peer.send(type="response.done", response={"id": "resp_1", "status": "completed"})
        await until(lambda: peer.sent("conversation.item.create"), "the tool result is sent")
        output = peer.sent("conversation.item.create")[0]["item"]

        message = {"id": "item_reply", "type": "message", "role": "assistant", "content": []}
        await peer.send(type="response.created", response={"id": "resp_2"})
        await peer.send(type="conversation.item.added", previous_item_id=None, item=message)
        await peer.send(type="response.output_item.added", response_id="resp_2", item=message)
        await peer.send(
            type="response.output_audio.delta",
            response_id="resp_2",
            item_id="item_reply",
            delta="AAAA" * 120,
        )
        await peer.send(type="response.output_item.done", response_id="resp_2", item=message)
        await peer.send(type="response.done", response={"id": "resp_2", "status": "completed"})
        await until(lambda: audio.frames, "the continuation plays")
        await asyncio.sleep(0.2)
        await session.aclose()

    assert output["type"] == "function_call_output"
    assert output["call_id"] == call_id
    assert peer.sent("response.create") == []


async def test_livekit_inference_speaks_fish_through_the_gateway() -> None:
    """``fishaudio/realtime-1-mini`` through LiveKit Inference: the gateway's signed connection,
    Fish's session and Fish's way of answering tool results."""
    from livekit.agents import inference

    assert inference.llm.is_realtime_model("fishaudio/realtime-1-mini")
    peer = _FishPeer()
    app = web.Application()
    app.router.add_get("/v1/realtime", peer.handle)
    async with TestServer(app) as server, http.open():
        model = inference.RealtimeModel(
            "fishaudio/realtime-1-mini",
            api_key="APIkey",
            api_secret="secret",
            base_url=str(server.make_url("/v1")),
            conn_options=OPTIONS,
        )
        capabilities = model.capabilities
        session = await _start(peer, model)
        await until(lambda: peer.sent("session.update"), "the session is configured")
        await session.aclose()

    assert capabilities.auto_tool_reply_generation is True
    assert capabilities.per_response_tool_choice is False
    assert peer.query == {"model": "fishaudio/realtime-1-mini"}
    assert peer.headers["Authorization"].startswith("Bearer ey")  # the gateway's JWT
    first = peer.sent("session.update")[0]["session"]
    assert first["fish"] == {"clock": "wall"}
    assert first["audio"]["input"]["turn_detection"] == {"type": "semantic_vad"}
    assert first["audio"]["input"]["transcription"] == {}
    assert "voice" not in first["audio"]["output"]
    assert not {"model", "max_output_tokens", "tracing", "tool_choice"} & set(first)


def test_the_model_string_resolves_to_the_inference_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.agents import inference

    monkeypatch.setenv("LIVEKIT_API_KEY", "APIkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    model = inference.llm.llm_from_model_string("fishaudio/realtime-1-mini")

    assert isinstance(model, inference.RealtimeModel)
    assert model.model == "fishaudio/realtime-1-mini"
    assert model.capabilities.auto_tool_reply_generation is True
