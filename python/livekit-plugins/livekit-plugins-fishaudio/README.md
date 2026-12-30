# Fish Audio plugin for LiveKit Agents

Support for voice synthesis and speech-to-text with [Fish Audio](https://fish.audio/).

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

### Speech-to-text

`fishaudio.STT` streams audio to Fish Audio's realtime ASR. Fish Audio detects speech and the end
of each user turn itself, so let it decide when the user is done:

```python
from livekit.agents import VoiceSession
from livekit.plugins import fishaudio

session = VoiceSession(
    stt=fishaudio.STT(),
    turn_handling={"turn_detection": "stt"},
    # ... llm, tts, etc.
)
```

It also works with the session's own VAD and turn detection, which commit the words heard so far;
Fish Audio's final transcript then corrects them.
