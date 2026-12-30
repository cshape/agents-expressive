//! The Fish Audio dialect: its session shape, and the replies it cuts itself.

use std::sync::Arc;

use super::testfix::{RealtimeMachine, Step};
use super::wire;
use crate::realtime::SessionOptions;
use crate::realtime::dialect::FISH_AUDIO;
use lk_agents_abi::RealtimeCommand as Command;
use lk_agents_abi::Ts;
use lk_agents_abi::llm::realtime::{Truncate, UpdateInstructions};
use lk_agents_abi::llm::realtime_options::{
    AudioTranscription, Eagerness, FishAudioClock, FishAudioSession, SemanticVad, TurnDetection,
    Voice,
};
use serde_json::{Value, json};

/// A machine on Fish's dialect with the options its plugin gives by default, `edit`ed.
fn fish(edit: impl FnOnce(&mut SessionOptions)) -> RealtimeMachine {
    let mut opts = SessionOptions::from_dialect(&FISH_AUDIO, false);
    opts.transcription = Some(AudioTranscription { model: None, language: None, prompt: None });
    opts.fish = Some(FishAudioSession::default());
    edit(&mut opts);
    let caps = FISH_AUDIO.capabilities(
        opts.turn_detection.as_ref(),
        false,
        true,
        opts.transcription.is_some(),
    );
    RealtimeMachine::new(
        FISH_AUDIO,
        opts,
        caps,
        Arc::new(wire::SeqIds::default()),
        Arc::new(crate::testkit::NoImages),
    )
}

fn session_of(step: &Step) -> &Value {
    assert_eq!(step.frames[0]["type"], "session.update");
    &step.frames[0]["session"]
}

fn recv(m: &mut RealtimeMachine, ev: Value) -> Step {
    m.incoming(Ts::ZERO, wire::decode(&ev))
}

fn types(step: &Step) -> Vec<&str> {
    step.frames.iter().map(|f| f["type"].as_str().unwrap_or("?")).collect()
}

/// The events of one spoken reply, `response.created` to `response.done`.
fn reply(response_id: &str, item_id: &str, status: &str) -> Vec<Value> {
    let message = json!({"id": item_id, "type": "message", "role": "assistant", "content": []});
    let audio = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, [0u8; 480]);
    vec![
        json!({"type": "response.created", "response": {"id": response_id}}),
        json!({"type": "conversation.item.added", "previous_item_id": null, "item": message}),
        json!({"type": "response.output_item.added", "response_id": response_id, "item": message}),
        json!({"type": "response.output_audio.delta", "response_id": response_id,
            "item_id": item_id, "content_index": 0, "delta": audio}),
        json!({"type": "response.output_item.done", "response_id": response_id, "item": message}),
        json!({"type": "response.done", "response": {"id": response_id, "status": status}}),
    ]
}

fn play(m: &mut RealtimeMachine, events: &[Value]) -> Step {
    let mut step = Step { frames: vec![], events: vec![], recycle: false, fatal: None };
    for ev in events {
        step.merge(recv(m, ev.clone()));
    }
    step
}

/// Nobody heard any of `message_id`; `transcript` is what the person read of it.
fn unheard(m: &mut RealtimeMachine, message_id: &str, transcript: Option<&str>) -> Step {
    m.command(
        Ts::ZERO,
        Command::Truncate(Truncate {
            message_id: message_id.into(),
            has_audio: true,
            audio_end_ms: 0,
            audio_transcript: transcript.map(str::to_owned),
        }),
    )
}

// Catches: OpenAI's session (model, output limit, tool choice, tracing, speed, noise reduction, an
// empty voice) sent to Fish, or the `fish` block left out.
#[test]
fn the_session_carries_only_what_fish_reads_and_its_own_settings() {
    let mut m = fish(|_| {});

    let step = m.open(Ts::ZERO);

    assert_eq!(
        *session_of(&step),
        json!({
            "type": "realtime",
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "turn_detection": {"type": "semantic_vad"},
                    "transcription": {},
                },
                "output": {"format": {"type": "audio/pcm", "rate": 24000}},
            },
            "fish": {"clock": "wall"},
        })
    );
}

// Catches: a given voice, language or clock not reaching the server, or transcription turned off
// by leaving the field out (which keeps the server's setting).
#[test]
fn the_session_carries_the_options_given() {
    let mut m = fish(|opts| {
        opts.voice = Voice::Name("0123456789abcdef0123456789abcdef".into());
        opts.transcription = None;
        opts.turn_detection = Some(TurnDetection::Semantic(SemanticVad {
            eagerness: Some(Eagerness::Low),
            create_response: None,
            interrupt_response: None,
        }));
        opts.fish =
            Some(FishAudioSession { clock: FishAudioClock::Input, language: Some("ja".into()) });
    });

    let step = m.open(Ts::ZERO);
    let session = session_of(&step);

    assert_eq!(session["audio"]["output"]["voice"], "0123456789abcdef0123456789abcdef");
    assert_eq!(
        session["audio"]["input"]["turn_detection"],
        json!({"type": "semantic_vad", "eagerness": "low"})
    );
    assert_eq!(session["audio"]["input"]["transcription"], Value::Null);
    assert_eq!(session["fish"], json!({"clock": "input", "language": "ja"}));
}

// Catches: a session without turn detection leaving the server's on.
#[test]
fn a_session_without_turn_detection_tells_the_server() {
    let mut m = fish(|opts| opts.turn_detection = None);

    let step = m.open(Ts::ZERO);

    assert_eq!(session_of(&step)["audio"]["input"]["turn_detection"], Value::Null);
    assert!(!m.capabilities().turn_detection);
}

// Catches: an instructions or tools update carrying the model or a `fish` block, which would put
// the server's other `fish` settings back to their defaults.
#[test]
fn partial_updates_carry_only_their_own_field() {
    let mut m = fish(|_| {});
    m.open(Ts::ZERO);

    let instructions = m.command(
        Ts::ZERO,
        Command::UpdateInstructions(UpdateInstructions { instructions: "Be brief.".into() }),
    );

    assert_eq!(
        *session_of(&instructions),
        json!({"type": "realtime", "instructions": "Be brief."})
    );
}

// Catches: the delete of a reply still in progress, which the server refuses
// (`item_delete_in_progress`) and then cuts itself.
#[test]
fn a_reply_nobody_heard_is_left_for_the_server_to_cut() {
    let mut m = fish(|_| {});
    m.open(Ts::ZERO);
    play(&mut m, &reply("resp_1", "item_reply", "completed")[..4]);

    assert!(types(&unheard(&mut m, "item_reply", None)).is_empty());
}

// Catches: deleting the reply of a response the server cancelled: it already cut it.
#[test]
fn a_reply_the_server_cancelled_is_left_for_it_to_cut() {
    let mut m = fish(|_| {});
    m.open(Ts::ZERO);
    play(&mut m, &reply("resp_1", "item_reply", "cancelled"));

    assert!(types(&unheard(&mut m, "item_reply", None)).is_empty());
}

// Catches: a finished reply nobody heard kept in the conversation, which the server holds as said.
#[test]
fn a_finished_reply_nobody_heard_is_deleted() {
    let mut m = fish(|_| {});
    m.open(Ts::ZERO);
    play(&mut m, &reply("resp_1", "item_reply", "completed"));

    let step = unheard(&mut m, "item_reply", None);

    assert_eq!(types(&step), ["conversation.item.delete"]);
    assert_eq!(step.frames[0]["item_id"], "item_reply");
}

// Catches: deleting a reply the person read part of, with no audio out.
#[test]
fn a_finished_reply_the_person_read_part_of_is_kept() {
    let mut m = fish(|_| {});
    m.open(Ts::ZERO);
    play(&mut m, &reply("resp_1", "item_reply", "completed"));

    assert!(types(&unheard(&mut m, "item_reply", Some("It's sunny"))).is_empty());
}

// Catches: a reply the cancel came too late for, which the server finishes and keeps as said
// though nobody heard it.
#[test]
fn an_unheard_reply_that_finishes_after_the_cut_is_deleted() {
    let mut m = fish(|_| {});
    m.open(Ts::ZERO);
    let events = reply("resp_1", "item_reply", "completed");
    play(&mut m, &events[..5]);
    assert!(types(&unheard(&mut m, "item_reply", None)).is_empty());

    let step = recv(&mut m, events[5].clone());

    assert_eq!(types(&step), ["conversation.item.delete"]);
    assert_eq!(step.frames[0]["item_id"], "item_reply");
}

// Catches: an item with a null `previous_item_id` placed first, which reorders the conversation.
#[test]
fn items_without_a_previous_item_go_at_the_end() {
    let mut m = fish(|_| {});
    m.open(Ts::ZERO);
    for id in ["item_user", "item_reply", "item_user_2"] {
        let role = if id == "item_reply" { "assistant" } else { "user" };
        let item = json!({"id": id, "type": "message", "role": role, "content": []});
        recv(
            &mut m,
            json!({"type": "conversation.item.added", "previous_item_id": null, "item": item}),
        );
    }

    let ids: Vec<String> = m.chat_ctx().items.iter().map(|item| item.id().to_owned()).collect();

    assert_eq!(ids, ["item_user", "item_reply", "item_user_2"]);
}
