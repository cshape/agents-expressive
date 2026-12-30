# Fish Audio plugin for LiveKit Agents

Support for voice synthesis with [Fish Audio](https://fish.audio/).

- Docs: `https://docs.fish.audio/`

## Installation

```bash
pip install livekit-plugins-fishaudio
```

## Prerequisites

Obtain an API key from Fish Audio.

Set the API key as an environment variable:

```
FISH_API_KEY=<your_api_key>
```

## Usage

```python
from livekit.agents import VoiceSession
from livekit.plugins import fishaudio

# Basic usage with env-based credentials
tts = fishaudio.TTS()

session = VoiceSession(
    tts=tts,
    # ... stt, llm, etc.
)
```

### Converse (Duplex API)

`fishaudio.realtime.ConverseModel` runs a conversation on Fish Audio's [Duplex API](https://docs.fish.audio/features/duplex-api) with the Live 3 model. Fish Audio listens, detects turns and interruptions, and speaks. The `llm` you pass writes the replies, so instructions, chat context and tools work as with any LLM:

```python
from livekit.agents import VoiceSession
from livekit.plugins import fishaudio

session = VoiceSession(
    llm=fishaudio.realtime.ConverseModel(
        llm="google/gemma-4-31b-it",  # a LiveKit Inference model, or any llm.LLM
    ),
)
```

No `stt`, `tts`, `vad` or turn detector is needed. Fish Audio decides what interrupts the agent, and only the text the user heard is kept in the chat context. Fish Audio also decides when the user's turn ends, so push-to-talk and other manual turn-taking are not supported.

Fish Audio also transcribes the user. To use another speech-to-text model, pass it as `stt`:

```python
from livekit.plugins import deepgram, fishaudio

model = fishaudio.realtime.ConverseModel(
    llm="google/gemma-4-31b-it",
    stt=deepgram.STT(model="flux-general-en"),  # or a LiveKit Inference model
)
```

Fish Audio still decides when each turn starts and ends, and your model supplies its words. The model has to support `recognize()`, or stream word timestamps. Streaming is faster, because the words are ready when the turn ends. A model that streams without interim results has to end utterances within about a second of silence. The session gets no interim transcripts, and `answer_asides` has no effect.

The agent speaks English unless you pass `language`, one of `en`, `zh`, `ja`, `es`, `pt`, `fr`, `de` or `ko`. Tell the `llm` in its instructions to reply in that language, and pick a `voice` that speaks it. The user is transcribed in whatever language they speak.
