"""The session tells the STT that ends the user's turns whether the agent is speaking."""

from __future__ import annotations

import pytest

from livekit.agents import Agent, VoiceSession
from tests.fakes import FakeAudioOutput, FakeSTT, FakeTTS, FakeVAD


class _ListeningSTT(FakeSTT):
    """Keeps every change it hears of the agent's speech."""

    def __init__(self) -> None:
        super().__init__()
        self.agent_speaking: list[bool] = []

    def _update_agent_speaking(self, speaking: bool) -> None:
        self.agent_speaking.append(speaking)


# Catches: the core's agent-speaking hook not reaching the host STT, or reaching one whose
# words do not end the user's turns (its acknowledgements are not its call then).
@pytest.mark.parametrize(
    ("turn_detection", "told"), [("stt", [True, False]), ("vad", [])], ids=["stt", "vad"]
)
async def test_the_stt_that_ends_turns_hears_a_reply_from_start_to_end(
    turn_detection: str, told: list[bool]
) -> None:
    model = _ListeningSTT()
    session = VoiceSession(
        vad=FakeVAD(), stt=model, tts=FakeTTS(), turn_handling={"turn_detection": turn_detection}
    )
    session.output.audio = FakeAudioOutput()
    async with session:
        await session.start(Agent(instructions="Help."))
        speech = session.say("One moment, please.")
        await speech

    assert speech.exception() is None
    assert model.agent_speaking == told
