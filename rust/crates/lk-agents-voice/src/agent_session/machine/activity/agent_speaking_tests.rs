use super::*;

fn ms(ms: u64) -> Ts {
    Ts::from_nanos(ms * 1_000_000)
}

const A: SpeechId = SpeechId(1);
const B: SpeechId = SpeechId(2);

fn waiting(speech: SpeechId, steps: u32, authorized_at: u64) -> Reply {
    Reply { speech, over: false, steps, playing: false, authorized_at: Some(ms(authorized_at)) }
}

fn playing(speech: SpeechId, steps: u32, authorized_at: u64) -> Reply {
    Reply { playing: true, ..waiting(speech, steps, authorized_at) }
}

fn speaking(until: Option<u64>) -> Verdict {
    Verdict { speaking: true, until: until.map(ms) }
}

const SILENT: Verdict = Verdict { speaking: false, until: None };

/// A reply speaks from its authorization, before its first frame, for up to 2 s.
#[test]
fn a_reply_speaks_from_its_authorization_while_its_audio_is_waited_for() {
    let mut state = AgentSpeaking::default();
    assert_eq!(state.update(ms(1_000), Some(waiting(A, 1, 1_000))), speaking(Some(3_000)));
    // Seen first late: the wait still runs from its authorization.
    let mut late = AgentSpeaking::default();
    assert_eq!(late.update(ms(1_500), Some(waiting(A, 1, 1_000))), speaking(Some(3_000)));
    assert_eq!(late.update(ms(3_000), Some(waiting(A, 1, 1_000))), SILENT);
}

/// While it plays, it speaks, a pause included, with no deadline; a gap after it is a new wait.
#[test]
fn a_playing_reply_speaks_until_its_step_ends_then_waits_again() {
    let mut state = AgentSpeaking::default();
    state.update(ms(0), Some(waiting(A, 1, 0)));
    assert_eq!(state.update(ms(500), Some(playing(A, 1, 0))), speaking(None));
    // A VAD pause leaves the step playing: still speaking past any wait.
    assert_eq!(state.update(ms(9_000), Some(playing(A, 1, 0))), speaking(None));
    // The step ended, the reply goes on (its tools): a wait from now.
    assert_eq!(state.update(ms(10_000), Some(waiting(A, 1, 0))), speaking(Some(12_000)));
    assert_eq!(state.update(ms(12_000), Some(waiting(A, 1, 0))), SILENT);
}

/// A tool's next step within the wait keeps the wait; after it ran out, a new one starts.
#[test]
fn a_next_step_restarts_the_wait_only_once_the_last_ran_out() {
    let mut state = AgentSpeaking::default();
    state.update(ms(0), Some(playing(A, 1, 0)));
    assert_eq!(state.update(ms(1_000), Some(waiting(A, 1, 0))), speaking(Some(3_000)));
    // The next step within the wait: the user has heard something since, the wait stands.
    assert_eq!(state.update(ms(2_000), Some(waiting(A, 2, 0))), speaking(Some(3_000)));
    assert_eq!(state.update(ms(3_000), Some(waiting(A, 2, 0))), SILENT);

    let mut slow = AgentSpeaking::default();
    slow.update(ms(0), Some(playing(A, 1, 0)));
    slow.update(ms(1_000), Some(waiting(A, 1, 0)));
    assert_eq!(slow.update(ms(4_000), Some(waiting(A, 1, 0))), SILENT);
    // The tool took 3 s: its next step is a new wait.
    assert_eq!(slow.update(ms(5_000), Some(waiting(A, 2, 0))), speaking(Some(7_000)));
    // And the same step again does not restart it.
    assert_eq!(slow.update(ms(7_000), Some(waiting(A, 2, 0))), SILENT);
}

/// Another reply starts its own wait from its authorization.
#[test]
fn another_reply_starts_its_own_wait() {
    let mut state = AgentSpeaking::default();
    state.update(ms(0), Some(waiting(A, 1, 0)));
    assert_eq!(state.update(ms(2_500), Some(waiting(A, 1, 0))), SILENT);
    assert_eq!(state.update(ms(3_000), Some(waiting(B, 1, 2_900))), speaking(Some(4_900)));
}

/// Silent before authorization, once done or interrupted, and with no reply heard aloud.
#[test]
fn a_reply_not_authorized_over_or_unheard_is_silent() {
    let mut state = AgentSpeaking::default();
    let held = Reply { authorized_at: None, ..waiting(A, 1, 0) };
    assert_eq!(state.update(ms(0), Some(held)), SILENT);
    assert_eq!(state.update(ms(0), Some(Reply { over: true, ..playing(A, 1, 0) })), SILENT);
    assert_eq!(state.update(ms(0), None), SILENT);
    // Forgotten when silent: the next sight of it is a new reply, its wait from authorization.
    assert_eq!(state.update(ms(500), Some(waiting(A, 1, 0))), speaking(Some(2_000)));
}

/// The current speech wins; none current, the last reply is still in sight (its tools run).
#[test]
fn the_candidate_is_the_current_speech_else_the_last_reply() {
    let mut state = AgentSpeaking::default();
    assert_eq!(state.candidate(None), None);
    state.update(ms(0), Some(playing(A, 1, 0)));
    assert_eq!(state.candidate(None), Some(A));
    assert_eq!(state.candidate(Some(B)), Some(B));
    state.update(ms(0), None);
    assert_eq!(state.candidate(None), None);
}

/// The first authorization of a speech is kept; a later step's does not move it.
#[test]
fn a_speech_keeps_its_first_authorization() {
    let mut state = AgentSpeaking::default();
    state.authorized(A, ms(100));
    state.authorized(A, ms(900));
    assert_eq!(state.authorized_at(A), Some(ms(100)));
    assert_eq!(state.authorized_at(B), None);
    state.authorized(B, ms(1_000));
    assert_eq!(state.authorized_at(B), Some(ms(1_000)));
}

/// Each change is told once; an STT told that the agent speaks hears the end of it, even when
/// another STT took over or turn detection moved away from the STT.
#[test]
fn every_change_is_told_once_and_the_told_stt_hears_the_end() {
    let (one, two) = (ResourceId(1), ResourceId(2));
    let mut state = AgentSpeaking::default();
    assert_eq!(state.tell(Some(one), false), []);
    assert_eq!(state.tell(Some(one), true), [(one, true)]);
    assert_eq!(state.tell(Some(one), true), []);
    assert_eq!(state.tell(Some(two), true), [(one, false), (two, true)]);
    assert_eq!(state.tell(None, true), [(two, false)]);
    assert_eq!(state.tell(None, false), []);
    assert_eq!(state.tell(Some(one), true), [(one, true)]);
    assert_eq!(state.tell(Some(one), false), [(one, false)]);
}

mod session {
    use super::ms;
    use crate::agent_session::effects::{Timer, VoiceEffect};
    use crate::agent_session::machine::activity::scheduling::SpeechId;
    use crate::agent_session::machine::coordination::VoiceCallback;
    use crate::agent_session::{Now, Outputs, VoiceDriver};
    use crate::audio_recognition::TurnDetectionMode;
    use crate::generation::{GenEvent, TurnOutcome};
    use lk_agents_abi::resources::{AudioOutputRef, ResourceId, SttRef};
    use std::time::{Duration, UNIX_EPOCH};

    const STT: ResourceId = ResourceId(70);

    fn now(at: u64) -> Now {
        Now { at: ms(at), wall: UNIX_EPOCH + Duration::from_millis(at) }
    }

    /// A session that hears through an STT and speaks aloud, its turns ended by `mode`.
    fn session(mode: TurnDetectionMode) -> VoiceDriver {
        let mut driver = crate::agent_session::tests::driver();
        driver.session.stt = Some(SttRef {
            id: STT,
            provider: lk_agents_abi::ProviderId::of_label("stt"),
            capabilities: Default::default(),
            instance: 1,
        });
        let audio = AudioOutputRef {
            id: ResourceId(71),
            label: "audio".into(),
            capabilities: Default::default(),
        };
        driver.session.outputs = Outputs::new(Some(audio), None);
        let effects = driver.activity.audio_recognition.set_turn_detection_mode(ms(0), mode);
        driver.apply_recognition_effects(effects);
        driver
    }

    /// What the STT heard about the agent's speech in `effects`.
    fn told(effects: &[VoiceEffect]) -> Vec<(ResourceId, bool)> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                VoiceEffect::SttAgentSpeaking { stt, speaking } => Some((*stt, *speaking)),
                _ => None,
            })
            .collect()
    }

    /// A `say` the session authorizes at once, and its id.
    fn say(driver: &mut VoiceDriver, at: u64) -> (SpeechId, Vec<VoiceEffect>) {
        driver.defer_callback(VoiceCallback::ReadBackDtmf("1 2".into()));
        let effects = driver.handle(None, now(at));
        let speech = effects
            .iter()
            .find_map(|effect| match effect {
                VoiceEffect::Speech(speech, _) => Some(*speech),
                _ => None,
            })
            .expect("the say is created");
        (speech, effects)
    }

    fn done(driver: &mut VoiceDriver, speech: SpeechId, at: u64) -> Vec<VoiceEffect> {
        let outcome = Box::new(TurnOutcome {
            forwarded_text: String::new(),
            assistant_message: None,
            cut_at: None,
        });
        driver.on_generation(ms(at), GenEvent::Done { speech, outcome, interrupted: false });
        driver.handle(None, now(at))
    }

    /// With the STT ending turns, it hears the agent speak from the say's authorization to its end,
    /// through its playout, once each way.
    #[test]
    fn the_stt_that_ends_turns_hears_a_reply_from_its_authorization_to_its_end() {
        let mut driver = session(TurnDetectionMode::Stt);
        let (speech, effects) = say(&mut driver, 0);
        assert_eq!(told(&effects), [(STT, true)]);
        assert_eq!(driver.deadline(Timer::AgentSpeakingWait), Some(ms(2_000)));

        driver.on_generation(ms(500), GenEvent::PlaybackStarted { speech });
        assert_eq!(told(&driver.handle(None, now(500))), []);
        assert_eq!(driver.deadline(Timer::AgentSpeakingWait), None, "playing has no wait");
        assert_eq!(told(&driver.handle(None, now(9_000))), [], "still playing");

        assert_eq!(told(&done(&mut driver, speech, 10_000)), [(STT, false)]);
        assert_eq!(told(&driver.handle(None, now(11_000))), []);
    }

    /// A reply whose audio is not heard within 2 s of its authorization is silence, at the wait's
    /// own deadline.
    #[test]
    fn a_reply_unheard_for_2_s_is_silence_at_the_waits_deadline() {
        let mut driver = session(TurnDetectionMode::Stt);
        let (_, effects) = say(&mut driver, 0);
        assert_eq!(told(&effects), [(STT, true)]);
        assert_eq!(driver.wake_at(), Some(ms(2_000)));
        assert_eq!(told(&driver.handle(None, now(2_000))), [(STT, false)]);
        assert_eq!(driver.deadline(Timer::AgentSpeakingWait), None);
    }

    /// Any other turn detection tells the STT nothing: the "mm-hm" is not its call.
    #[test]
    fn an_stt_that_does_not_end_turns_hears_nothing() {
        let mut driver = session(TurnDetectionMode::Vad);
        let (speech, effects) = say(&mut driver, 0);
        assert_eq!(told(&effects), []);
        driver.on_generation(ms(500), GenEvent::PlaybackStarted { speech });
        assert_eq!(told(&driver.handle(None, now(500))), []);
        assert_eq!(told(&done(&mut driver, speech, 1_000)), []);
        assert_eq!(driver.deadline(Timer::AgentSpeakingWait), None);
    }
}
