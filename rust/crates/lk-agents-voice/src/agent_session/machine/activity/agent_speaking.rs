//! Whether the agent is speaking, as an STT that decides the end of the user's turn hears it: an
//! "mm-hm" over the agent is an acknowledgement, not a turn. The STT is told on every change.
//!
//! Not the `speaking` state: the session leaves it when its VAD pauses the reply and when the
//! reply's tool runs, while the user still listens to the reply. Counted as speaking: from the
//! reply's authorization while it plays, a VAD pause included, and while its audio is waited
//! for, up to [`MAX_REPLY_WAIT`]. Silent before its authorization (`min_consecutive_speech_delay`
//! holds it back), once it is done or interrupted, and when nothing is heard aloud.

use crate::agent_session::VoiceDriver;
use crate::agent_session::effects::{Timer, VoiceEffect};
use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::audio_recognition::TurnDetectionMode;
use lk_agents_abi::Ts;
use lk_agents_abi::resources::ResourceId;
use std::time::Duration;

/// A reply that takes longer than this to be heard is a pause, not speech.
pub(crate) const MAX_REPLY_WAIT: Duration = Duration::from_secs(2);

/// The reply the user hears or waits for, as the session has it now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reply {
    pub speech: SpeechId,
    /// Done or interrupted, or no longer held.
    pub over: bool,
    /// `num_steps`: a tool call's next step is a new one.
    pub steps: u32,
    /// A step's audio is out, from its first frame to its end; a pause does not end it.
    pub playing: bool,
    /// The speech's first authorization, `None` before it.
    pub authorized_at: Option<Ts>,
}

/// The wait's state across steps, and what the STT was last told.
#[derive(Debug, Default)]
pub(crate) struct AgentSpeaking {
    /// The last reply seen and its step.
    reply: Option<(SpeechId, u32)>,
    /// Since when the user has waited for the reply's audio.
    waiting_since: Option<Ts>,
    /// The latest speech authorized, at its first authorization.
    authorized: Option<(SpeechId, Ts)>,
    /// The STT told that the agent speaks; `None`: every STT holds it silent.
    told: Option<ResourceId>,
}

/// What [`AgentSpeaking::update`] decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Verdict {
    pub speaking: bool,
    /// When a wait runs out and the verdict turns silent, unless audio comes first.
    pub until: Option<Ts>,
}

impl AgentSpeaking {
    /// The reply, if any, the session considers: its current speech, else the last reply seen
    /// (a reply in its tools is not current but not done either).
    pub(crate) fn candidate(&self, current: Option<SpeechId>) -> Option<SpeechId> {
        current.or(self.reply.map(|(speech, _)| speech))
    }

    /// The speech's first authorization; a later step's does not move it.
    pub(crate) fn authorized(&mut self, speech: SpeechId, now: Ts) {
        if self.authorized.is_none_or(|(last, _)| last != speech) {
            self.authorized = Some((speech, now));
        }
    }

    pub(crate) fn authorized_at(&self, speech: SpeechId) -> Option<Ts> {
        self.authorized.filter(|(last, _)| *last == speech).map(|(_, at)| at)
    }

    /// Whether the agent speaks at `now`. `reply` is `None` when nobody hears a reply aloud or
    /// none is in sight.
    pub(crate) fn update(&mut self, now: Ts, reply: Option<Reply>) -> Verdict {
        const SILENT: Verdict = Verdict { speaking: false, until: None };
        let last = self.reply;
        let Some(reply) = reply.filter(|reply| !reply.over) else {
            self.reply = None;
            self.waiting_since = None;
            return SILENT;
        };
        self.reply = Some((reply.speech, reply.steps));
        if reply.playing {
            self.waiting_since = None;
            return Verdict { speaking: true, until: None };
        }
        let Some(authorized_at) = reply.authorized_at else {
            self.reply = None;
            self.waiting_since = None;
            return SILENT;
        };
        // Not heard yet, or a gap. Another reply starts a new wait, from its authorization; the
        // next step of the same one only once the last wait is over: nothing was heard between.
        let same = last.is_some_and(|(speech, _)| speech == reply.speech);
        let next_step = last.is_some_and(|(_, steps)| steps != reply.steps);
        let waited_out = |since: Ts| now.saturating_duration_since(since) >= MAX_REPLY_WAIT;
        if !same && reply.steps == 1 {
            self.waiting_since = Some(authorized_at);
        } else if !same || self.waiting_since.is_none_or(|since| next_step && waited_out(since)) {
            self.waiting_since = Some(now);
        }
        let since = self.waiting_since.unwrap_or(now);
        if waited_out(since) {
            return SILENT;
        }
        Verdict { speaking: true, until: Some(since.saturating_add(MAX_REPLY_WAIT)) }
    }

    /// The tells that move `stt` (the STT that ends turns now, if any) to `speaking`: an STT told
    /// that the agent speaks hears the end of it, even once it no longer ends turns.
    pub(crate) fn tell(
        &mut self,
        stt: Option<ResourceId>,
        speaking: bool,
    ) -> Vec<(ResourceId, bool)> {
        let target = stt.filter(|_| speaking);
        if self.told == target {
            return Vec::new();
        }
        let mut tells = Vec::new();
        if let Some(old) = self.told.take() {
            tells.push((old, false));
        }
        if let Some(new) = target {
            tells.push((new, true));
            self.told = Some(new);
        }
        tells
    }
}

impl VoiceDriver {
    /// A speech's step was authorized to play.
    pub(crate) fn agent_speaking_authorized(&mut self, now: Ts, speech: SpeechId) {
        self.session.agent_speaking.authorized(speech, now);
    }

    /// At the end of every cycle: the STT that ends the user's turns hears whether the agent
    /// speaks, when that changed.
    pub(crate) fn publish_agent_speaking(&mut self, now: Ts) {
        let stt = self.session.stt.as_ref().map(|stt| stt.id).filter(|_| {
            self.activity.audio_recognition.turn_detection_mode() == TurnDetectionMode::Stt
        });
        let reply = stt.and_then(|_| self.agent_reply());
        let verdict = self.session.agent_speaking.update(now, reply);
        for (stt, speaking) in self.session.agent_speaking.tell(stt, verdict.speaking) {
            self.record_effect(VoiceEffect::SttAgentSpeaking { stt, speaking });
        }
        match verdict.until {
            Some(at) if self.deadline(Timer::AgentSpeakingWait) != Some(at) => {
                self.set_deadline(Timer::AgentSpeakingWait, at);
            }
            Some(_) => {}
            None => {
                self.clear_deadline_if_set(Timer::AgentSpeakingWait);
            }
        }
    }

    /// The reply in sight, when its audio is heard: nobody acknowledges a reply only in text.
    fn agent_reply(&self) -> Option<Reply> {
        let current = self.activity.speech_scheduler.current_speech();
        let speech = self.session.agent_speaking.candidate(current)?;
        if !self.speech_outputs(speech).plays_audio() {
            return None;
        }
        let state = self.activity.speech_scheduler.speech(speech);
        Some(Reply {
            speech,
            over: state.is_none_or(|state| state.done() || state.interrupted()),
            steps: state.map_or(1, |state| state.view().num_steps),
            playing: self.activity.spoke.contains(&speech),
            authorized_at: self.session.agent_speaking.authorized_at(speech),
        })
    }
}

#[cfg(test)]
#[path = "agent_speaking_tests.rs"]
mod tests;
