// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::collections::VecDeque;
use std::sync::mpsc;

use wavo::hub::ModelInfo;

use super::batch::*;
use super::options::*;
use super::route::*;
use super::slots::*;
use super::speaker_context::*;
use super::transcribe::*;
use super::translate::*;
use super::upload::*;
use super::*;
use crate::output;

#[test]
fn model_names() {
  for name in ["", "whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "Whisper-Tiny"] {
    assert_eq!(wanted(name), None, "{name}");
  }
  assert_eq!(wanted("gigaam-v3").unwrap().name, "gigaam-v3");
  assert_eq!(wanted("gigaam-v3-e2e-rnnt").unwrap().name, "gigaam-v3", "a full name");
  assert_eq!(wanted("whisper-tiny").unwrap().name, "whisper-tiny");
  assert_eq!(wanted("whisper-tin"), None, "no typo suggestions");
  assert_eq!(wanted("gigaam-vad"), None, "not a speech-to-text model");
  assert_eq!(wanted("index-translate-2b"), None, "not a speech-to-text model");
  assert_eq!(wanted("redimnet2-plus"), None, "not a speech-to-text model");
  assert!(!is_speech_model(hub::lookup("redimnet2-plus").unwrap()));
  assert!(!is_speech_model(hub::lookup("gigaam-vad").unwrap()));
  assert!(!is_speech_model(hub::lookup("index-translate-2b").unwrap()));
  assert!(
    hub::MODELS
      .iter()
      .filter(|m| m._role() == models::ModelRole::Separation)
      .all(|m| !is_speech_model(m))
  );
  assert!(is_speech_model(hub::lookup("moss-transcribe").unwrap()));
}

#[test]
fn route_covers_explicit_language_missing_roles_and_diarize() {
  let whisper = hub::lookup("whisper-tiny").unwrap();
  let parakeet = hub::lookup("parakeet-v3").unwrap();
  let gigaam = hub::lookup("gigaam-v3").unwrap();
  let cohere = hub::lookup("cohere-v2").unwrap();
  let vad = hub::lookup("gigaam-vad").unwrap();
  let embed = hub::lookup("redimnet2-plus").unwrap();
  let translator = hub::lookup("index-translate-2b").unwrap();

  let empty: [String; 0] = [];
  let he_langs = vec!["en".to_string(), "he".to_string()];
  let given_whisper = [GivenModel { info: whisper, langs: &empty }];
  let given_cohere = [GivenModel { info: cohere, langs: &empty }];
  let given_finetune = [GivenModel { info: gigaam, langs: &he_langs }];
  let catalog: Vec<&'static ModelInfo> = hub::MODELS.iter().collect();

  // Explicit speech model: in `given` returns `Given`, otherwise `Model` with its request name.
  assert_eq!(
    route(&given_whisper, &[], &[], Some(whisper), "whisper-tiny", Some("en"), false),
    Route::Given { index: 0, info: whisper, check_language: true }
  );
  assert_eq!(
    route(&given_whisper, &[], &[], Some(gigaam), "gigaam-v3-e2e-rnnt", Some("ru"), false),
    Route::Model { info: gigaam, name: "gigaam-v3-e2e-rnnt", check_language: true }
  );
  // Explicit model incompatible with diarization returns `NeedsDiarize` (and `info()` is `None`).
  let needs_diarize = route(&given_whisper, &[], &[], Some(cohere), "cohere-v2", Some("en"), true);
  assert_eq!(needs_diarize, Route::NeedsDiarize(cohere));
  assert_eq!(needs_diarize.info(), None);

  // Non-speech roles are excluded both as explicit targets and from language candidate pools.
  for non_speech in [vad, embed, translator] {
    assert_eq!(
      route(
        &given_whisper,
        &[non_speech],
        &[non_speech],
        Some(non_speech),
        non_speech.name,
        None,
        false,
      ),
      Route::Given { index: 0, info: whisper, check_language: false }
    );
    assert_eq!(
      route(
        &[],
        &[non_speech],
        &[non_speech],
        Some(non_speech),
        non_speech.name,
        Some("en"),
        false
      ),
      Route::UnsupportedLanguage { code: "en" }
    );
  }

  // Default with no language selects `given[0]`, enforces diarization, and handles empty `given`.
  assert_eq!(
    route(&given_whisper, &[], &[], None, "", None, false),
    Route::Given { index: 0, info: whisper, check_language: false }
  );
  assert_eq!(
    route(&given_cohere, &[], &[], None, "whisper-1", None, true),
    Route::NeedsDiarize(cohere)
  );
  assert_eq!(route(&[], &[], &[], None, "", None, false), Route::NoModels);

  // Language routing: default/alias prefers `given`; `auto` picks lowest-WER downloaded model.
  assert_eq!(
    route(&given_whisper, &[parakeet], &catalog, None, "whisper-1", Some("en"), false),
    Route::Given { index: 0, info: whisper, check_language: true }
  );
  assert_eq!(
    route(&given_whisper, &[parakeet], &catalog, None, "auto", Some("en"), false),
    Route::Model { info: parakeet, name: parakeet.name, check_language: true }
  );
  // Fine-tune GGUF language cache allows routing without re-checking language.
  assert_eq!(
    route(&given_finetune, &[], &catalog, None, "", Some("he"), false),
    Route::Given { index: 0, info: gigaam, check_language: false }
  );

  // Diarization falls back to a compatible model, or reports `NeedsDiarize` when only an
  // incompatible model supports the language.
  assert_eq!(
    route(&given_cohere, &[whisper], &catalog, None, "", Some("en"), true),
    Route::Model { info: whisper, name: whisper.name, check_language: true }
  );
  assert_eq!(
    route(&given_cohere, &[], &catalog, None, "", Some("en"), true),
    Route::NeedsDiarize(cohere)
  );

  // Missing downloaded model suggests pulling from the catalog; unknown language is unsupported.
  let missing = route(&[], &[], &[parakeet, whisper], None, "auto", Some("en"), false);
  assert!(matches!(missing, Route::NotDownloaded { code: "en", .. }));
  assert_eq!(
    route(&given_whisper, &[parakeet], &[whisper], None, "", Some("zz"), false),
    Route::UnsupportedLanguage { code: "zz" }
  );
}

#[test]
fn upload_state_transitions_and_late_fields() {
  let used = Used {
    model_name: "whisper-tiny".into(),
    language: Some("en".into()),
    hotwords: None,
    window: Window::Auto,
    clean: false,
    parakeet_recovery: false,
    diarize: false,
  };
  let make_used = || Used {
    model_name: used.model_name.clone(),
    language: used.language.clone(),
    hotwords: used.hotwords.clone(),
    window: used.window,
    clean: used.clean,
    parakeet_recovery: used.parakeet_recovery,
    diarize: used.diarize,
  };

  // Buffering stays under cap, transitions atomically into Rolling once exceeded, preserves
  // chunk order without duplicating `pending`, and finishes with model + Used settings.
  let mut upload: Upload<&'static str, Vec<f32>> = Upload::buffering(Some(4));
  let mut started = 0usize;
  let cf = upload.push(
    &[1.0, 2.0, 3.0],
    || {
      started += 1;
      Ok(UploadStart::Stream {
        model: "m",
        stream: Vec::new(),
        used: make_used(),
        stream_context: None,
      })
    },
    |_, st, owned| {
      st.extend(owned);
      Ok(())
    },
    |_, st, chunk| {
      st.extend_from_slice(chunk);
      Ok(())
    },
  );
  assert!(cf.is_continue());
  assert_eq!(started, 0);
  assert!(
    matches!(upload, Upload::Buffering { ref pending, cap: Some(4), .. } if pending.len() == 3)
  );

  let cf = upload.push(
    &[4.0, 5.0],
    || {
      started += 1;
      Ok(UploadStart::Stream {
        model: "m",
        stream: Vec::new(),
        used: make_used(),
        stream_context: None,
      })
    },
    |_, st, owned| {
      st.extend(owned);
      Ok(())
    },
    |_, st, chunk| {
      st.extend_from_slice(chunk);
      Ok(())
    },
  );
  assert!(cf.is_continue());
  assert_eq!(started, 1);
  assert!(matches!(upload, Upload::Rolling { model: "m", .. }));

  let cf = upload.push(
    &[6.0],
    || unreachable!("already rolling"),
    |_, _, _| unreachable!("already rolling"),
    |_, st, chunk| {
      st.extend_from_slice(chunk);
      Ok(())
    },
  );
  assert!(cf.is_continue());
  let finished = upload
    .finish(|model, stream| {
      assert_eq!(*model, "m");
      assert_eq!(stream, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
      Ok((wavo::Transcript::default(), vec![0], stream.len(), None))
    })
    .unwrap();
  match finished {
    FinishedUpload::Rolled(r) => {
      assert_eq!(r.model, "m");
      assert_eq!(r.total, 6);
      assert_eq!(r.used, used);
    }
    FinishedUpload::Buffered { .. } => panic!("expected rolled upload"),
  }

  // Start returning Buffer disables the cap and keeps accumulating into Buffered.
  let mut upload: Upload<&'static str, Vec<f32>> = Upload::buffering(Some(2));
  let _ = upload.push(
    &[1.0, 2.0, 3.0],
    || Ok(UploadStart::Buffer(None)),
    |_, _, _| unreachable!(),
    |_, _, _| unreachable!(),
  );
  assert!(matches!(upload, Upload::Buffering { cap: None, .. }));
  let _ = upload.push(
    &[4.0, 5.0],
    || unreachable!("cap cleared after Buffer decision"),
    |_, _, _| unreachable!(),
    |_, _, _| unreachable!(),
  );
  match upload.finish(|_, _| unreachable!("buffered upload never finishes a stream")).unwrap() {
    FinishedUpload::Buffered { pcm, stream_context, channel_selection } => {
      assert_eq!(pcm, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
      assert!(stream_context.is_none());
      assert!(channel_selection.is_none());
    }
    FinishedUpload::Rolled(_) => panic!("expected buffered upload"),
  }

  // Failure during `push_owned` in Buffering->Rolling drops model and stream immediately.
  let model = Arc::new("m");
  let weak = Arc::downgrade(&model);
  let mut upload: Upload<Arc<&'static str>, Vec<f32>> = Upload::buffering(Some(1));
  let cf = upload.push(
    &[1.0, 2.0],
    || {
      Ok(UploadStart::Stream { model, stream: Vec::new(), used: make_used(), stream_context: None })
    },
    |_, _, _| Err(fail(500, "owned push failed")),
    |_, _, _| unreachable!(),
  );
  assert!(cf.is_break());
  assert!(weak.upgrade().is_none(), "failed start must drop model immediately");
  assert!(matches!(upload, Upload::Failed(ref e) if e.status == 500));

  // Failure during Rolling transitions to Failed, drops model/stream, and skips finish_stream.
  let mut upload: Upload<&'static str, Vec<f32>> = Upload::buffering(Some(1));
  let _ = upload.push(
    &[1.0, 2.0],
    || {
      Ok(UploadStart::Stream {
        model: "m",
        stream: Vec::new(),
        used: make_used(),
        stream_context: None,
      })
    },
    |_, st, owned| {
      st.extend(owned);
      Ok(())
    },
    |_, st, chunk| {
      st.extend_from_slice(chunk);
      Ok(())
    },
  );
  let cf = upload.push(
    &[3.0],
    || unreachable!(),
    |_, _, _| unreachable!(),
    |_, _, _| Err(fail(500, "stream push failed")),
  );
  assert!(cf.is_break());
  assert!(matches!(upload, Upload::Failed(ref e) if e.status == 500));
  let cf = upload.push(
    &[4.0],
    || unreachable!("failed upload must ignore chunks"),
    |_, _, _| unreachable!(),
    |_, _, _| unreachable!(),
  );
  assert!(cf.is_break());
  let err = match upload.finish(|_, _| unreachable!("failed upload never finishes a stream")) {
    Ok(_) => panic!("expected upload error"),
    Err(e) => e,
  };
  assert_eq!((err.status, err.message), (500, "stream push failed".into()));

  // Start error and WholeFile finish cleanly without panics.
  let mut upload: Upload<&'static str, Vec<f32>> = Upload::buffering(Some(1));
  let cf = upload.push(
    &[1.0, 2.0],
    || Err(fail(400, "bad speaker_context")),
    |_, _, _| unreachable!(),
    |_, _, _| unreachable!(),
  );
  assert!(cf.is_break());
  let err = match upload.finish(|_, _| unreachable!()) {
    Ok(_) => panic!("expected start error"),
    Err(e) => e,
  };
  assert_eq!((err.status, err.message), (400, "bad speaker_context".into()));

  let whole: Upload<&'static str, Vec<f32>> = Upload::whole_file(vec![7.0, 8.0], None);
  match whole.finish(|_, _| unreachable!()).unwrap() {
    FinishedUpload::Buffered { pcm, stream_context, channel_selection } => {
      assert_eq!(pcm, vec![7.0, 8.0]);
      assert!(stream_context.is_none());
      assert!(channel_selection.is_none());
    }
    FinishedUpload::Rolled(_) => panic!("expected buffered upload from whole file"),
  }
  let sel = audio::ChannelSelection {
    mode: audio::ChannelMode::AutoCenter,
    selected_source: audio::SelectedSource::Mix,
    fallback_reason: Some(audio::FallbackReason::NoFrontCenter),
    layout: "[FL,FR]".into(),
    channel_count: 2,
    sample_rate: 16_000,
    fallback_windows: 0,
    fallback_spans: 0,
    whole_track_fallback: true,
  };
  let whole_sel: Upload<&'static str, Vec<f32>> = Upload::whole_file(vec![7.0], Some(sel.clone()));
  match whole_sel.finish(|_, _| unreachable!()).unwrap() {
    FinishedUpload::Buffered { pcm, channel_selection, .. } => {
      assert_eq!(pcm, vec![7.0]);
      assert_eq!(channel_selection, Some(sel));
    }
    FinishedUpload::Rolled(_) => panic!("expected buffered upload from whole file"),
  }

  // Early/late multipart fields: fields matching the stream succeed; late conflicting fields
  // fail.
  let whisper = hub::lookup("whisper-tiny").unwrap();
  let whisper_langs: Vec<String> = whisper.langs.iter().map(|&s| s.to_string()).collect();
  let early = TranscribeRequest::from_form_pre_file(
    &[("model".into(), b"whisper-tiny".to_vec()), ("language".into(), b"en".to_vec())],
    RequestDefaults::default(),
  )
  .unwrap();
  let mut early_with_late_match = TranscribeRequest::from_form(
    &[
      ("model".into(), b"whisper-tiny".to_vec()),
      ("language".into(), b"en".to_vec()),
      ("response_format".into(), b"text".to_vec()),
    ],
    RequestDefaults::default(),
    false,
    false,
  )
  .unwrap();
  assert_eq!(early.model, "whisper-tiny");
  assert_eq!(early_with_late_match.format, ResponseFormat::Text);
  let routed = route(
    &[GivenModel { info: whisper, langs: &[] }],
    &[],
    &[],
    Some(whisper),
    &early_with_late_match.model,
    early_with_late_match.language.as_deref(),
    false,
  );
  assert!(
    check_streamed_effective(
      &used,
      whisper,
      false,
      true,
      &whisper_langs,
      &early_with_late_match,
      routed.info()
    )
    .is_ok()
  );

  early_with_late_match.language = Some("fr".into());
  let err = check_streamed_effective(
    &used,
    whisper,
    false,
    true,
    &whisper_langs,
    &early_with_late_match,
    Some(whisper),
  )
  .unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("after the audio"));
}

#[test]
#[ignore = "requires the cached redimnet2-plus model"]
fn profiles_include_event_only_speakers() {
  let embedder = load_cached(crate::CLUSTERER, |p| crate::load_clusterer(p, Backend::Cpu)).unwrap();
  let mut t = wavo::Transcript::default();
  let mut event = wavo::AcousticEvent::default();
  (event.speaker, event.label) = (Some(7), "laughter".into());
  t.events.push(event);

  let (_, profiles) = cluster_transcript(&mut t, &[], None, Some(&embedder), true).unwrap();
  let profiles = profiles.unwrap();
  assert_eq!(profiles.len(), 1);
  assert_eq!(Some(profiles[0].id), t.events[0].speaker);
  assert_eq!(profiles[0].speech_ms, 0);
  assert!(profiles[0].embedding.is_none());
}

#[test]
fn upload_needs_full_audio_buffers_when_required() {
  let needs = |pairs: &[(&str, &str)], vad_default: bool| -> bool {
    let fields: Vec<(String, Vec<u8>)> =
      pairs.iter().map(|&(k, v)| (k.to_string(), v.as_bytes().to_vec())).collect();
    let req = TranscribeRequest::from_form_pre_file(
      &fields,
      RequestDefaults { vad: vad_default, clean: false },
    )
    .unwrap();
    upload_needs_full_audio(&req)
  };
  assert!(!needs(&[], false));
  // Native-speaker models stream with `--cluster-speakers`, `include_embeddings`, and
  // `speaker_context` via a bounded clean-span reservoir; `stream_start` still buffers
  // models without native speakers.
  assert!(!needs(&[("model", "moss-transcribe")], false));
  assert!(needs(&[], true));
  assert!(!needs(&[("vad", "false")], true));
  assert!(needs(&[("window_ms", "0")], false));
  assert!(needs(&[("window_ms", "4294967295")], false));
  assert!(needs(&[("channel", "center")], false));
  assert!(needs(&[("separate", "true")], false));
  assert!(!needs(&[("separate", "false")], false));
  assert!(!needs(&[("include_embeddings", "true")], false));
  assert!(!needs(&[("include_embeddings", "false")], false));
  assert!(!needs(&[("speaker_context", "{}")], false));
}

#[test]
fn parse_speaker_context_validates_bootstrap_v1_and_errors() {
  let pin = output::clusterer_pin();
  let empty = parse_speaker_context("{}").unwrap();
  assert!(empty.voices.is_empty());
  empty.validate(pin.model, pin.revision).unwrap();

  let v1 = format!(
    "{{\"version\": 1, \"embedding_model\": {:?}, \"embedding_revision\": {:?}, \
     \"voices\": [{{\"id\": \"v1\", \"embedding\": [1.0, 0.0, 0.0]}}], \
     \"characters\": [{{\"id\": \"c1\", \"name\": \"Alice\", \"aliases\": [\"Al\"]}}, \
     {{\"id\": \"cG\", \"name\": \"Guest\"}}], \
     \"associations\": [{{\"voice_id\": \"v1\", \"character_id\": \"c1\", \"status\": \"confirmed\"}}]}}",
    pin.model, pin.revision
  );
  let dict = parse_speaker_context(&v1).unwrap();
  dict.validate(pin.model, pin.revision).unwrap();
  assert_eq!(dict.voices.len(), 1);
  assert_eq!(dict.characters.len(), 2);
  assert_eq!(dict.associations[0].status, wavo::AssociationStatus::Confirmed);

  for bad in [
    "not-json",
    "[]",
    "{\"version\": 2}",
    "{\"voices\": []}",
    "{\"version\": 1, \"voices\": \"nope\"}",
    "{\"version\": 1, \"voices\": [{\"id\": \"v1\", \"embedding\": [\"bad\"]}]}",
    "{\"version\": 1, \"associations\": [{\"voice_id\": \"v1\", \"character_id\": \"c1\", \"status\": \"bogus\"}]}",
  ] {
    assert!(parse_speaker_context(bad).is_err(), "expected error for {bad}");
  }

  let too_many_voices = format!(
    "{{\"version\": 1, \"voices\": [{}]}}",
    (0..=MAX_CONTEXT_VOICES)
      .map(|i| format!("{{\"id\": \"v{i}\", \"embedding\": [1.0, 0.0]}}"))
      .collect::<Vec<_>>()
      .join(",")
  );
  assert!(parse_speaker_context(&too_many_voices).is_err());

  let bad_pin = parse_speaker_context(
    "{\"version\": 1, \"embedding_model\": \"redimnet2-plus\", \"embedding_revision\": \"wrong\", \
     \"voices\": [{\"id\": \"v1\", \"embedding\": [1.0, 0.0]}]}",
  )
  .unwrap();
  assert_eq!(
    bad_pin.validate(pin.model, pin.revision).unwrap_err().to_string(),
    format!(
      "invalid model: incompatible embedding pin: dictionary has {}@wrong, expected {}@{}",
      pin.model, pin.model, pin.revision
    )
  );
}

#[test]
fn speaker_context_boundary_rejects_bad_dims_and_post_match_errors_are_500() {
  let pin = output::clusterer_pin();
  let bad_dim = format!(
    "{{\"version\": 1, \"embedding_model\": {:?}, \"embedding_revision\": {:?}, \
     \"voices\": [{{\"id\": \"v1\", \"embedding\": [1.0, 0.0, 0.0]}}]}}",
    pin.model, pin.revision
  );
  let err = validate_speaker_context(&bad_dim, pin, wavo::_SPEAKER_EMB_DIM).unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("embedding dimension 3 does not match expected 192"), "{err:?}");

  assert_eq!(check_speaker_context_opts(ResponseFormat::Json, None, true).unwrap_err().status, 400);
  assert_eq!(
    check_speaker_context_opts(ResponseFormat::DiarizedJson, Some(false), true).unwrap_err().status,
    400
  );
  assert_eq!(
    check_speaker_context_opts(ResponseFormat::DiarizedJson, None, false).unwrap_err().status,
    400
  );

  // Bootstrap empty dictionary passes boundary validation with the server embedding dimension.
  let validated = validate_speaker_context("{}", pin, wavo::_SPEAKER_EMB_DIM).unwrap();
  let mut bad_server_profile = wavo::SpeakerProfile::default();
  bad_server_profile.id = 0;
  bad_server_profile.clean_ms = 5_000;
  bad_server_profile.embedding = Some(vec![1.0, 0.0, 0.0]);
  let match_err =
    match_validated_profiles(Some(&validated), Some(&[bad_server_profile])).unwrap_err();
  assert_eq!(match_err.status, 500);
}

#[test]
fn speaker_context_validated_proposals_match_context_entries() {
  let pin = output::clusterer_pin();
  let mut emb = vec![0.0f32; wavo::_SPEAKER_EMB_DIM];
  emb[0] = 1.0;
  let emb_json = serde_json::to_string(&emb).unwrap();
  let raw = format!(
    "{{\"version\": 1, \"embedding_model\": {:?}, \"embedding_revision\": {:?}, \
     \"voices\": [{{\"id\": \"v1\", \"embedding\": {emb_json}}}], \
     \"characters\": [{{\"id\": \"c1\", \"name\": \"Alice\", \"aliases\": [\"Al\"]}}]}}",
    pin.model, pin.revision
  );
  let validated = validate_speaker_context(&raw, pin, wavo::_SPEAKER_EMB_DIM).unwrap();
  let mut profile = wavo::SpeakerProfile::default();
  profile.id = 0;
  profile.clean_ms = 5_000;
  profile.merged_from = 1;
  profile.embedding = Some(emb);
  let matches = match_validated_profiles(Some(&validated), Some(&[profile])).unwrap().unwrap();
  let mut u = wavo::Utterance::default();
  u.speaker = Some(0);
  u.end_ms = 2_000;
  u.text = "Hello, I'm Al.".into();
  let proposals = validated.propose_character_associations(&[u], &matches);
  assert_eq!(proposals.len(), 1);
  assert_eq!(proposals[0].voice_id, "v1");
  assert_eq!(proposals[0].character_id, "c1");
  assert_eq!(proposals[0].character_name, "Alice");
}

/// Exact HTTP status and message goldens for option validation rejections.
#[test]
fn option_errors_golden() {
  let err = |f: Fail| (f.status, f.message);
  assert_eq!(
    err(parse_channel(Some("left")).unwrap_err()),
    (400, "channel \"left\" is not one of mix, center, auto-center".into())
  );
  assert_eq!(
    err(parse_bool("clean", Some("yes")).unwrap_err()),
    (400, "clean \"yes\" is not true or false".into())
  );
  assert_eq!(
    err(parse_bool("diarize", Some("1")).unwrap_err()),
    (400, "diarize \"1\" is not true or false".into())
  );
  assert_eq!(
    err(parse_bool("include_embeddings", Some("maybe")).unwrap_err()),
    (400, "include_embeddings \"maybe\" is not true or false".into())
  );
  assert_eq!(
    err(parse_window(Some("-5"), None).unwrap_err()),
    (400, "window_ms \"-5\" is not a non-negative integer".into())
  );
  assert_eq!(
    err(parse_window(None, Some("abc")).unwrap_err()),
    (400, "segment \"abc\" is not a non-negative integer".into())
  );
  assert_eq!(parse_window(None, Some("5")).unwrap(), Some(5000));
  assert_eq!(parse_window(Some("0"), Some("5")).unwrap(), Some(0));

  let cohere = hub::lookup("cohere-v2").unwrap();
  assert_eq!(
    err(check_diarize(cohere, true).unwrap_err()),
    (
      400,
      "diarization needs the time of each word, which cohere-v2 doesn't give: \
       use Parakeet, GigaAM, Whisper or MOSS"
        .into()
    )
  );
  assert_eq!(
    err(check_language("parakeet-ultra", &["en".into(), "de".into()], Some("ja")).unwrap_err()),
    (400, "parakeet-ultra doesn't transcribe \"ja\": supported languages are en, de".into())
  );
  assert_eq!(
    err(check_language("custom", &[], Some("en")).unwrap_err()),
    (400, "custom doesn't transcribe \"en\": the model lists no languages".into())
  );
  assert_eq!(
    err(parse_speaker_context("{\"version\": 2}").unwrap_err()),
    (400, "unsupported speaker_context version 2".into())
  );
}

/// Effective trailing form fields are fine when they match what the stream started with
/// (including shadowed `segment` or matching duplicates), and a 400 when they would change it.
#[test]
fn streamed_fields_match_or_reject() {
  let whisper = hub::lookup("whisper-tiny").unwrap();
  let moonshine = hub::lookup("moonshine-tiny").unwrap();
  let whisper_langs: Vec<String> = whisper.langs.iter().map(|&s| s.to_string()).collect();
  let used = Used {
    model_name: "whisper-tiny".into(),
    language: Some("en".into()),
    hotwords: None,
    window: Window::Auto,
    clean: false,
    parakeet_recovery: false,
    diarize: false,
  };
  let parse = |pairs: &[(&str, &str)]| {
    let fields: Vec<(String, Vec<u8>)> =
      pairs.iter().map(|&(k, v)| (k.to_string(), v.as_bytes().to_vec())).collect();
    TranscribeRequest::from_form(&fields, RequestDefaults::default(), true, true).unwrap()
  };
  let check = |pairs: &[(&str, &str)], routed: Option<&'static ModelInfo>, diarize: bool| {
    let mut req = parse(pairs);
    if diarize && !req.speakers.is_diarized() {
      req.speakers = SpeakerRequest::Diarize { include_embeddings: false, speaker_context: None };
    }
    check_streamed_effective(&used, whisper, false, true, &whisper_langs, &req, routed)
  };

  let late = check(&[("parakeet_recovery", "true")], Some(whisper), false).unwrap_err();
  assert_eq!(late.status, 400);
  assert!(late.message.contains("parakeet_recovery"));
  // The same fields, sent before or after the file, are fine.
  assert_eq!(check(&[("model", "whisper-tiny"), ("language", "en")], Some(whisper), false), Ok(()));
  // A default model name or an alias routing to the same model is no contradiction.
  assert_eq!(check(&[("model", "whisper-1"), ("language", "en")], Some(whisper), false), Ok(()));
  // A shadowed `segment` does not contradict `window_ms` when effective `window` matches.
  let used_win = Used {
    window: Window::from_raw_ms(Some(15_000)),
    ..Used {
      model_name: "whisper-tiny".into(),
      language: None,
      hotwords: None,
      window: Window::Auto,
      clean: false,
      parakeet_recovery: false,
      diarize: false,
    }
  };
  let win_req = parse(&[("model", "whisper-tiny"), ("window_ms", "15000"), ("segment", "5")]);
  assert_eq!(
    check_streamed_effective(
      &used_win,
      whisper,
      false,
      true,
      &whisper_langs,
      &win_req,
      Some(whisper),
    ),
    Ok(())
  );

  // Changing any effective option—including `clean` or `model=auto` routing elsewhere—is 400.
  for (pairs, routed) in [
    (&[("model", "moonshine-tiny")][..], Some(moonshine)),
    (&[("model", "auto"), ("language", "en")][..], Some(moonshine)),
    (&[("language", "ja")][..], Some(whisper)),
    (&[("window_ms", "15000")][..], Some(whisper)),
    (&[("vad", "true")][..], Some(whisper)),
    (&[("separate", "true")][..], Some(whisper)),
    (&[("clean", "true")][..], Some(whisper)),
    (&[("hotwords", "QuirkQuid")][..], Some(whisper)),
  ] {
    let e = check(pairs, routed, false).unwrap_err();
    assert_eq!(e.status, 400, "{pairs:?}");
    assert!(e.message.contains("after the audio"), "{}", e.message);
  }

  // Diarization after the file needs native speakers.
  assert!(check(&[("language", "en")], Some(whisper), true).is_err());
  let diarize_req = parse(&[("model", "whisper-tiny"), ("language", "en"), ("diarize", "true")]);
  assert_eq!(
    check_streamed_effective(
      &used,
      whisper,
      true,
      true,
      &whisper_langs,
      &diarize_req,
      Some(whisper),
    ),
    Ok(())
  );

  // Self-detecting models (`!takes_language`) allow a supported trailing `language` when routing
  // is unchanged, while still rejecting unsupported languages or rerouting.
  let parakeet = hub::lookup("parakeet-v3").unwrap();
  let parakeet_langs: Vec<String> = parakeet.langs.iter().map(|&s| s.to_string()).collect();
  let used_auto = Used {
    model_name: "parakeet-v3".into(),
    language: None,
    hotwords: None,
    window: Window::Auto,
    clean: false,
    parakeet_recovery: false,
    diarize: false,
  };
  let auto_en = parse(&[("model", "parakeet-v3"), ("language", "en")]);
  assert_eq!(
    check_streamed_effective(
      &used_auto,
      parakeet,
      false,
      false,
      &parakeet_langs,
      &auto_en,
      Some(parakeet),
    ),
    Ok(())
  );
  let auto_ja = parse(&[("model", "parakeet-v3"), ("language", "ja")]);
  assert_eq!(
    check_streamed_effective(
      &used_auto,
      parakeet,
      false,
      false,
      &parakeet_langs,
      &auto_ja,
      Some(parakeet),
    )
    .unwrap_err()
    .status,
    400
  );
  let auto_reroute = parse(&[("model", "auto"), ("language", "en")]);
  assert_eq!(
    check_streamed_effective(
      &used_auto,
      parakeet,
      false,
      false,
      &parakeet_langs,
      &auto_reroute,
      Some(moonshine),
    )
    .unwrap_err()
    .status,
    400
  );
}

#[test]
fn response_format_parses_openai_and_asr_strictly() {
  for (raw, expected) in [
    (None, ResponseFormat::Json),
    (Some(""), ResponseFormat::Json),
    (Some("json"), ResponseFormat::Json),
    (Some("text"), ResponseFormat::Text),
    (Some("srt"), ResponseFormat::Srt),
    (Some("vtt"), ResponseFormat::Vtt),
    (Some("verbose_json"), ResponseFormat::VerboseJson),
    (Some("diarized_json"), ResponseFormat::DiarizedJson),
  ] {
    assert_eq!(ResponseFormat::parse_openai(raw).unwrap(), expected, "{raw:?}");
  }
  let err = ResponseFormat::parse_openai(Some("xml")).unwrap_err();
  assert_eq!(
    (err.status, err.message),
    (
      400,
      "response_format \"xml\" is not one of json, text, srt, vtt, verbose_json, diarized_json"
        .into()
    )
  );

  for (raw, expected) in [
    (None, ResponseFormat::Text),
    (Some(""), ResponseFormat::Text),
    (Some("txt"), ResponseFormat::Text),
    (Some("srt"), ResponseFormat::Srt),
    (Some("vtt"), ResponseFormat::Vtt),
    (Some("json"), ResponseFormat::VerboseJson),
    (Some("verbose_json"), ResponseFormat::VerboseJson),
    (Some("diarized_json"), ResponseFormat::DiarizedJson),
  ] {
    assert_eq!(ResponseFormat::parse_asr(raw).unwrap(), expected, "{raw:?}");
  }
  let err = ResponseFormat::parse_asr(Some("text")).unwrap_err();
  assert_eq!(
    (err.status, err.message),
    (400, "output \"text\" is not one of txt, srt, vtt, json, verbose_json, diarized_json".into())
  );
  assert!(ResponseFormat::DiarizedJson.is_diarized());
  assert!(!ResponseFormat::Json.is_diarized());
}

#[test]
fn window_eliminates_zero_and_max_sentinels() {
  assert_eq!(Window::parse(None, None).unwrap(), Window::Auto);
  assert_eq!(Window::Auto.segment_ms(), None);
  assert_eq!(Window::Auto.stream_ms(), None);
  assert!(!Window::Auto.is_whole());
  assert!(Window::Auto.fits_single(10_000_000));

  for (wms, seg) in
    [(Some("0"), None), (Some("4294967295"), None), (None, Some("0")), (None, Some("4294967295"))]
  {
    let w = Window::parse(wms, seg).unwrap();
    assert_eq!(w, Window::Whole, "{wms:?}/{seg:?}");
    assert!(w.is_whole());
    assert_eq!(w.segment_ms(), Some(0));
    assert_eq!(w.stream_ms(), Some(u32::MAX));
    assert!(w.fits_single(10_000_000));
  }

  let w = Window::parse(None, Some("15")).unwrap();
  assert_eq!(w, Window::Ms(std::num::NonZeroU32::new(15_000).unwrap()));
  assert!(!w.is_whole());
  assert_eq!(w.segment_ms(), Some(15_000));
  assert_eq!(w.stream_ms(), Some(15_000));
  assert!(w.fits_single(15_000 * 16));
  assert!(!w.fits_single(15_000 * 16 + 1));

  // window_ms takes precedence over segment.
  assert_eq!(Window::parse(Some("0"), Some("15")).unwrap(), Window::Whole);
  assert_eq!(Window::parse(Some("8000"), Some("15")).unwrap().segment_ms(), Some(8_000));
}

#[test]
fn parakeet_recovery_is_opt_in_on_both_routes() {
  let defaults = RequestDefaults::default();
  assert!(!wavo::Options::default().parakeet_recovery);
  assert!(!TranscribeRequest::from_query("", defaults).unwrap().to_options(&[]).parakeet_recovery);
  for flag in ["true", "false", "invalid"] {
    let fields = [("parakeet_recovery".into(), flag.as_bytes().to_vec())];
    let form = TranscribeRequest::from_form(&fields, defaults, true, true);
    let query = TranscribeRequest::from_query(&format!("parakeet_recovery={flag}"), defaults);
    for parsed in [form, query] {
      if flag == "invalid" {
        assert_eq!(parsed.unwrap_err().status, 400);
      } else {
        assert_eq!(parsed.unwrap().to_options(&[]).parakeet_recovery, flag == "true");
      }
    }
  }
}

#[test]
fn transcribe_request_form_and_query_parity() {
  let fields = [
    ("model", "gigaam-v3"),
    ("language", "ru"),
    ("hotwords", "Alpha,Beta"),
    ("clean", "true"),
    ("vad", "false"),
    ("window_ms", "15000"),
    ("channel", "center"),
    ("response_format", "verbose_json"),
    ("diarize", "true"),
  ]
  .map(|(k, v)| (k.to_string(), v.as_bytes().to_vec()));
  let defaults = RequestDefaults { vad: true, clean: false };
  let from_form = TranscribeRequest::from_form(&fields, defaults, true, true).unwrap();
  let from_query = TranscribeRequest::from_query(
    "model=gigaam-v3&language=ru&hotwords=Alpha%2CBeta&clean=true&vad=false&window_ms=15000&channel=center&output=verbose_json&diarize=true",
    defaults,
  )
  .unwrap();
  assert_eq!(from_form, from_query);
  assert_eq!(from_form.window, Window::Ms(std::num::NonZeroU32::new(15_000).unwrap()));
  assert_eq!(from_form.format, ResponseFormat::VerboseJson);
  assert_eq!(from_form.channel, audio::ChannelMode::Center);
  assert!(from_form.speakers.is_diarized());
  assert!(!from_form.speakers.include_embeddings());

  // Explicit empty hotwords overrides server defaults on both form and query.
  let default_hw = vec!["ServerDefault".to_string()];
  let empty_form = TranscribeRequest::from_form(
    &[("hotwords".into(), b"".to_vec())],
    RequestDefaults::default(),
    true,
    true,
  )
  .unwrap();
  let empty_query = TranscribeRequest::from_query("hotwords=", RequestDefaults::default()).unwrap();
  assert_eq!(empty_form.hotwords, Some(String::new()));
  assert_eq!(empty_query.hotwords, Some(String::new()));
  assert!(empty_form.to_options(&default_hw).hotwords.is_empty());
  assert!(empty_query.to_options(&default_hw).hotwords.is_empty());
  let omitted = TranscribeRequest::from_query("", RequestDefaults::default()).unwrap();
  assert_eq!(omitted.to_options(&default_hw).hotwords, default_hw);

  // Query rejects vad=true with Window::Whole (0 or u32::MAX).
  for raw in ["vad=true&window_ms=0", "vad=true&window_ms=4294967295"] {
    let err = TranscribeRequest::from_query(raw, RequestDefaults::default()).unwrap_err();
    assert_eq!(
      (err.status, err.message),
      (400, "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them".into())
    );
  }

  // Form and query reject include_embeddings outside diarized_json with endpoint-specific text.
  let err = TranscribeRequest::from_form(
    &[("include_embeddings".into(), b"true".to_vec())],
    RequestDefaults::default(),
    true,
    true,
  )
  .unwrap_err();
  assert_eq!(
    (err.status, err.message),
    (400, "include_embeddings requires response_format=diarized_json".into())
  );
  let err = TranscribeRequest::from_query("include_embeddings=true", RequestDefaults::default())
    .unwrap_err();
  assert_eq!(
    (err.status, err.message),
    (400, "include_embeddings requires output=diarized_json".into())
  );
}

#[test]
fn speakers_request_variants_and_order_rules() {
  let defaults = RequestDefaults::default();
  let pairs = |p: &[(&str, &str)]| -> Vec<(String, Vec<u8>)> {
    p.iter().map(|&(k, v)| (k.to_string(), v.as_bytes().to_vec())).collect()
  };

  // Pre-file include_embeddings=true without response_format stays pending until full parse.
  let pre =
    TranscribeRequest::from_form_pre_file(&pairs(&[("include_embeddings", "true")]), defaults)
      .unwrap();
  assert_eq!(pre.speakers, SpeakerRequest::PendingEmbeddings);
  assert!(!pre.speakers.is_diarized());
  assert!(pre.speakers.include_embeddings());
  assert_eq!(pre.finalize_form(true, true).unwrap_err().status, 400);

  // Full form with response_format=diarized_json arriving after file resolves cleanly.
  let full = TranscribeRequest::from_form(
    &pairs(&[("include_embeddings", "true"), ("response_format", "diarized_json")]),
    defaults,
    true,
    true,
  )
  .unwrap();
  assert_eq!(
    full.speakers,
    SpeakerRequest::Diarize { include_embeddings: true, speaker_context: None }
  );
  // Same fields with include_embeddings sent after file are rejected.
  let err = TranscribeRequest::from_form(
    &pairs(&[("response_format", "diarized_json"), ("include_embeddings", "true")]),
    defaults,
    false,
    true,
  )
  .unwrap_err();
  assert_eq!(
    (err.status, err.message),
    (400, "include_embeddings must be sent before file".into())
  );

  // speaker_context implies include_embeddings and conflicts with explicit false.
  let ctx = TranscribeRequest::from_form(
    &pairs(&[("response_format", "diarized_json"), ("speaker_context", "{}")]),
    defaults,
    false,
    true,
  )
  .unwrap();
  assert_eq!(
    ctx.speakers,
    SpeakerRequest::Diarize { include_embeddings: true, speaker_context: Some("{}".into()) }
  );
  let err = TranscribeRequest::from_form(
    &pairs(&[
      ("response_format", "diarized_json"),
      ("speaker_context", "{}"),
      ("include_embeddings", "false"),
    ]),
    defaults,
    true,
    true,
  )
  .unwrap_err();
  assert_eq!(
    (err.status, err.message),
    (400, "speaker_context conflicts with include_embeddings=false".into())
  );
  // format != diarized_json still takes precedence over ordering and include_embeddings=false.
  let err = TranscribeRequest::from_form(
    &pairs(&[
      ("response_format", "json"),
      ("speaker_context", "{}"),
      ("include_embeddings", "false"),
    ]),
    defaults,
    true,
    false,
  )
  .unwrap_err();
  assert_eq!(
    (err.status, err.message),
    (400, "speaker_context requires response_format=diarized_json".into())
  );

  // Speakers resolved pipeline batchability and diarizer invariants.
  let none = Speakers::from_parts(false, false, None, None);
  assert!(!none.is_diarized());
  assert!(none.diarizer().is_none());
  assert!(none.cluster().is_none());
  assert!(none.is_batchable());

  let native = Speakers::from_parts(true, true, None, None);
  assert!(native.is_diarized());
  assert!(native.diarizer().is_none());
  assert!(native.cluster().is_none());
  assert!(native.is_batchable());
}

#[test]
fn health_reports_max_concurrency() {
  let reply = health("Test GPU", &["whisper-tiny"], None, None, None);
  assert_eq!(reply.content_type, JSON);
  assert_eq!(
    reply.body,
    "{\"status\": \"ok\", \"device\": \"Test GPU\", \"models\": [\"whisper-tiny\"], \"warnings\": [], \"max_concurrency\": 1, \"streaming_multichannel\": true}\n"
  );

  let with_warning = health("llvmpipe", &[], Some("software GPU"), None, None);
  assert_eq!(
    with_warning.body,
    "{\"status\": \"ok\", \"device\": \"llvmpipe\", \"models\": [], \"warnings\": [\"software GPU\"], \"max_concurrency\": 1, \"streaming_multichannel\": true}\n"
  );

  let with_sep = health("Test GPU", &["whisper-tiny"], None, Some("dbs-tiger-dnr-F16.gguf"), None);
  assert_eq!(
    with_sep.body,
    "{\"status\": \"ok\", \"device\": \"Test GPU\", \"models\": [\"whisper-tiny\"], \"warnings\": [], \"max_concurrency\": 1, \"streaming_multichannel\": true, \"separator\": \"dbs-tiger-dnr-F16.gguf\"}\n"
  );

  let with_aligner =
    health("Test GPU", &["whisper-tiny"], None, None, Some("Qwen3-ForcedAligner-0.6B-Q8_0.gguf"));
  assert_eq!(
    with_aligner.body,
    "{\"status\": \"ok\", \"device\": \"Test GPU\", \"models\": [\"whisper-tiny\"], \"warnings\": [], \"max_concurrency\": 1, \"streaming_multichannel\": true, \"aligner\": \"Qwen3-ForcedAligner-0.6B-Q8_0.gguf\"}\n"
  );
}

#[test]
fn form_fields() {
  let body = format!("whisper-1{}", "x".repeat(257));
  let fields = |len: usize| [("model".into(), body.as_bytes()[..len].to_vec())];
  assert_eq!(form_field(&fields(9), "model"), Ok(Some("whisper-1".into())));
  assert_eq!(form_field(&fields(9), "language"), Ok(None));
  assert!(form_field(&fields(256), "model").is_ok());
  let e = fail(400, "the form field model is over 256 bytes");
  assert_eq!(form_field(&fields(257), "model"), Err(e));
  assert!(form_text(&fields(266), "model", MAX_HOTWORDS).is_ok());
}

/// Bazarr's `encode=false` audio: 16 kHz mono 16-bit little-endian PCM, without a header.
#[test]
fn raw_pcm() {
  // An odd last byte of a chunk is the first byte of the next sample.
  let (mut carry, mut pcm) = (None, Vec::new());
  pcm16(b"\x00\x80\xff", &mut carry, &mut pcm);
  assert_eq!(pcm, [-1.0]);
  assert_eq!(carry, Some(0xff));
  pcm.clear();
  pcm16(b"\x7f\x01\x00", &mut carry, &mut pcm);
  assert_eq!(pcm, [32767.0 / 32768.0, 1.0 / 32768.0]);
  assert_eq!(carry, None);
  assert!(ASR_FORMATS.iter().all(|f| FORMATS.contains(&f.1)));
  assert_eq!(parse_bool("vad", None), Ok(None));
  assert_eq!(parse_bool("vad", Some("")), Ok(None));
  assert_eq!(parse_bool("vad", Some("true")), Ok(Some(true)));
  assert_eq!(parse_bool("vad", Some("false")), Ok(Some(false)));
  assert!(parse_bool("vad", Some("yes")).is_err());
  assert_eq!(parse_bool("separate", Some("maybe")).unwrap_err().status, 400);
  assert_eq!(
    parse_bool("separate", Some("maybe")).unwrap_err().message,
    "separate \"maybe\" is not true or false"
  );
  assert_eq!(parse_window(None, None), Ok(None));
  assert_eq!(parse_window(Some("0"), None), Ok(Some(0)));
  assert_eq!(parse_window(Some("45000"), Some("10")), Ok(Some(45_000)));
  assert_eq!(parse_window(None, Some("60")), Ok(Some(60_000)));
  assert!(parse_window(Some("-5"), None).is_err());
  assert!(parse_window(None, Some("abc")).is_err());
}

/// A, B and A again while the first A is still in use share that A.
#[test]
fn models_in_use_are_shared() {
  let mut extra = Extra { last: None, used: Vec::new() };
  let mut loads = 0;
  let mut get = |extra: &mut Extra<&'static str>, name: &'static str| {
    let load = || {
      loads += 1;
      Ok(Arc::new(name))
    };
    extra.get(|&x| x == name, load).unwrap()
  };
  let a = get(&mut extra, "a");
  let b = get(&mut extra, "b");
  assert!(Arc::ptr_eq(&a, &get(&mut extra, "a")), "a still in use");
  assert!(Arc::ptr_eq(&a, &get(&mut extra, "a")), "the last one");
  drop((a, b));
  assert_eq!(Arc::strong_count(&get(&mut extra, "a")), 2, "kept as the last");
  get(&mut extra, "b");
  assert_eq!(extra.used.len(), 2);
  get(&mut extra, "c");
  assert_eq!((extra.used.len(), loads), (2, 4), "a was freed; a, b, b and c loaded");
}

#[test]
fn slot_keeps_in_use_entry_alive_until_dropped() {
  let slot = Slot::new("m", None::<Arc<&'static str>>);
  let held = slot.get_or_load(|| Ok(Arc::new("m"))).unwrap();
  assert_eq!(slot.loaded_name(), Some("m"));
  slot.free_idle(Duration::ZERO);
  assert_eq!(slot.loaded_name(), Some("m"), "active caller keeps slot alive");
  drop(held);
  slot.free_idle(Duration::ZERO);
  assert_eq!(slot.loaded_name(), None, "evicted once idle and unheld");
}

#[test]
fn durations() {
  for (s, secs) in [("0", 0), ("90", 90), ("30s", 30), ("10m", 600), ("2h", 7200)] {
    assert_eq!(duration(s), Some(Duration::from_secs(secs)), "{s}");
  }

  for bad in ["", "m", "-1", "1.5m", "5 m", "5min", "1d", "99999999999999999999h"] {
    assert_eq!(duration(bad), None, "{bad}");
  }
}

/// A client that reads a little at a time can't keep a response going past its deadline.
#[test]
fn writes_stop_at_the_deadline() {
  let listener = TcpListener::bind("127.0.0.1:0").unwrap();
  let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
  let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
  let reading = done.clone();
  let reader = std::thread::spawn(move || {
    let mut buf = [0; 4096];
    while !reading.load(Ordering::Relaxed) && client.read(&mut buf).is_ok_and(|n| n > 0) {
      std::thread::sleep(Duration::from_millis(10));
    }
  });
  let (stream, t) = (listener.accept().unwrap().0, Instant::now());
  let mut w = Timed { stream: &stream, until: t + Duration::from_millis(300), unlimited: None };
  let e = w.write_all(&vec![0; 64 << 20]).unwrap_err();
  assert!(matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock), "{e}");
  assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
  done.store(true, Ordering::Relaxed);
  reader.join().unwrap();
}

#[test]
fn api_keys() {
  assert!(authorized(None, None));
  assert!(authorized(None, Some("Bearer anything")));
  assert!(authorized(Some("k3y"), Some("Bearer k3y")));
  assert!(authorized(Some("k3y"), Some("bearer  k3y ")));
  for header in [None, Some(""), Some("Bearer"), Some("Bearer k3"), Some("Bearer k3yy")] {
    assert!(!authorized(Some("k3y"), header), "{header:?}");
  }
  assert!(!authorized(Some("k3y"), Some("Basic k3y")));
  assert!(!authorized(Some("k3y"), Some("k3y")));
}

#[test]
fn models_list_and_capabilities() {
  let pick = |name| hub::lookup(name).unwrap();
  let list = [
    pick("parakeet-ultra"),
    pick("whisper-turbo"),
    pick("whisper-tiny.en"),
    pick("moonshine-tiny"),
    pick("gigaam-v3"),
    pick("gigaam-v4"),
    pick("cohere-v2"),
    pick("qwen3-asr-0.6b"),
    pick("moss-transcribe"),
  ];

  // GET /v1/models stays strictly OpenAI-shaped (id, object, created, owned_by only).
  let openai: serde_json::Value = serde_json::from_str(&openai_models_json(&list)).unwrap();
  assert_eq!(openai["object"], "list");
  for item in openai["data"].as_array().unwrap() {
    let mut keys: Vec<&str> = item.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["created", "id", "object", "owned_by"]);
  }

  // GET /models exposes wavo's static ModelInfo capabilities and the translation pipeline.
  let body = wavo_models_json(&list, Some("parakeet-ultra"), Some("index-translate-2b"));
  let json: serde_json::Value = serde_json::from_str(&body).unwrap();
  let models = json["models"].as_array().unwrap();
  let entry = |id: &str| models.iter().find(|m| m["id"] == id).unwrap();
  assert!(json["translate_pipeline"].is_boolean());
  assert_eq!(json["translate_pipeline"], true);
  assert_eq!(json["translate_model"], "index-translate-2b");

  let parakeet = entry("parakeet-ultra");
  assert_eq!(parakeet["family"], "Parakeet");
  assert_eq!(parakeet["languages"].as_array().unwrap().len(), 25);
  assert!(parakeet["languages"].as_array().unwrap().iter().any(|l| l == "en"));
  assert_eq!(parakeet["takes_language"], false);
  assert_eq!(parakeet["word_times"], true);
  assert_eq!(parakeet["hotwords"], true);
  assert_eq!(parakeet["punctuated"], true);
  assert_eq!(parakeet["default"], true);

  let whisper = entry("whisper-turbo");
  assert_eq!(whisper["family"], "Whisper");
  assert_eq!(whisper["languages"].as_array().unwrap().len(), 100);
  assert_eq!(whisper["takes_language"], true);
  assert_eq!(whisper["word_times"], false);
  assert_eq!(whisper["hotwords"], false);
  assert_eq!(whisper["punctuated"], true);
  assert_eq!(whisper["default"], false);

  let whisper_en = entry("whisper-tiny.en");
  assert_eq!(whisper_en["family"], "Whisper");
  assert_eq!(whisper_en["languages"], serde_json::json!(["en"]));
  assert_eq!(whisper_en["takes_language"], true);
  assert_eq!(whisper_en["word_times"], false);
  assert_eq!(whisper_en["default"], false);

  let moonshine = entry("moonshine-tiny");
  assert_eq!(moonshine["family"], "Moonshine");
  assert_eq!(moonshine["languages"], serde_json::json!(["en"]));
  assert_eq!(moonshine["takes_language"], true);
  assert_eq!(moonshine["word_times"], false);
  assert_eq!(moonshine["hotwords"], false);
  assert_eq!(moonshine["default"], false);

  let gigaam = entry("gigaam-v3");
  assert_eq!(gigaam["family"], "GigaAM");
  assert_eq!(gigaam["languages"], serde_json::json!(["ru"]));
  assert_eq!(gigaam["takes_language"], true);
  assert_eq!(gigaam["word_times"], true);
  assert_eq!(gigaam["hotwords"], true);
  assert_eq!(gigaam["default"], false);

  let gigaam_v4 = entry("gigaam-v4");
  assert_eq!(gigaam_v4["takes_language"], false);
  assert_eq!(gigaam_v4["word_times"], true);

  let cohere = entry("cohere-v2");
  assert_eq!(cohere["family"], "Cohere");
  assert_eq!(cohere["takes_language"], true);
  assert_eq!(cohere["word_times"], false);

  let qwen = entry("qwen3-asr-0.6b");
  assert_eq!(qwen["family"], "Qwen3-ASR");
  assert_eq!(qwen["takes_language"], true);
  assert_eq!(qwen["word_times"], false);
  assert_eq!(qwen["hotwords"], true);
  assert_eq!(qwen["speakers"], false);

  let moss = entry("moss-transcribe");
  assert_eq!(moss["family"], "MOSS");
  assert_eq!(moss["languages"].as_array().unwrap().len(), 32);
  assert_eq!(moss["takes_language"], true);
  assert_eq!(moss["word_times"], false);
  assert_eq!(moss["hotwords"], true);
  assert_eq!(moss["speakers"], true);
  assert_eq!(moss["translation"], false);

  // Native speech translation stays false on every speech model: the pipeline translates.
  for model in models {
    assert_eq!(model["translation"], false, "{}", model["id"]);
  }

  // Without an available translation model the pipeline is off and names no model.
  let off = wavo_models_json(&list, Some("parakeet-ultra"), None);
  let off: serde_json::Value = serde_json::from_str(&off).unwrap();
  assert_eq!(off["translate_pipeline"], false);
  assert_eq!(off["translate_model"], serde_json::Value::Null);
}

/// A custom model path is reported by its file name, so clients never see the server's paths.
#[test]
fn translation_name_hides_paths() {
  assert_eq!(translate_name("index-translate-2b"), "index-translate-2b");
  assert_eq!(translate_name("/home/me/models/mt-Q8_0.gguf"), "mt-Q8_0.gguf");
  assert_eq!(translate_name("models/mt.gguf"), "mt.gguf");
  assert_eq!(translate_name("owner/repo"), "owner/repo");
}

#[test]
fn language_routing() {
  let pick = |name| hub::lookup(name).unwrap();
  let downloaded = [
    pick("parakeet-ultra"),
    pick("parakeet-v3"),
    pick("gigaam-v3"),
    pick("whisper-tiny"),
    pick("cohere-v2"),
    pick("moonshine-tiny"),
  ];

  // Omitted/alias model keeps the first CLI-given model when it lists the language.
  let given = [pick("parakeet-v3")];
  let route = |code, diarize, prefer| {
    choose_by_language(&given, &downloaded, code, diarize, prefer).map(|m| m.name)
  };
  assert_eq!(route("en", false, true), Some("parakeet-v3"));
  assert_eq!(route("uk", false, true), Some("parakeet-v3"));
  // When CLI-given models don't list the language, fall back to the lowest-WER downloaded model.
  assert_eq!(route("ja", false, true), Some("cohere-v2"));
  // diarized_json skips Cohere (no word/segment timings) and picks Whisper.
  assert_eq!(route("ja", true, true), Some("whisper-tiny"));
  assert_eq!(route("xx", false, true), None);

  // model=auto picks the lowest-WER downloaded model regardless of CLI order.
  assert_eq!(route("ru", false, false), Some("gigaam-v3"));
  assert_eq!(route("en", false, false), Some("cohere-v2"));
  assert_eq!(route("en", true, false), Some("parakeet-ultra"));

  // Multiple CLI-given models: prefer_given picks the first given model listing the language.
  let multi = [pick("gigaam-v3"), pick("parakeet-v3")];
  assert_eq!(
    choose_by_language(&multi, &downloaded, "en", false, true).map(|m| m.name),
    Some("parakeet-v3")
  );
  assert_eq!(
    choose_by_language(&multi, &downloaded, "ru", false, true).map(|m| m.name),
    Some("gigaam-v3")
  );

  // Ties on unmeasured languages (WER = None) prefer CLI-given models, then catalog order.
  let unmeasured = [pick("whisper-medium"), pick("whisper-large")];
  assert_eq!(
    choose_by_language(&[pick("whisper-large")], &unmeasured, "ja", false, false).map(|m| m.name),
    Some("whisper-large")
  );
  assert_eq!(
    choose_by_language(&[], &unmeasured, "ja", false, false).map(|m| m.name),
    Some("whisper-medium")
  );
}

#[test]
fn language_validation() {
  let langs = ["en", "de", "uk"].map(String::from);
  assert_eq!(check_language("parakeet-ultra", &langs, None), Ok(()));
  assert_eq!(check_language("parakeet-ultra", &langs, Some("en")), Ok(()));
  let err = check_language("parakeet-ultra", &langs, Some("ja")).unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("parakeet-ultra"), "{}", err.message);
  assert!(err.message.contains("ja"), "{}", err.message);
  assert!(err.message.contains("en, de, uk"), "{}", err.message);

  let empty: [String; 0] = [];
  let err = check_language("m", &empty, Some("en")).unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("no languages"), "{}", err.message);
}

#[test]
fn parses_channel_query_param() {
  let head = |query: &str| Head {
    method: "POST".into(),
    path: "/v1/audio/transcriptions".into(),
    query: query.into(),
    headers: Vec::new(),
  };
  assert_eq!(channel_mode(&head("")).unwrap(), audio::ChannelMode::Mix);
  assert_eq!(channel_mode(&head("channel=")).unwrap(), audio::ChannelMode::Mix);
  assert_eq!(channel_mode(&head("channel=mix")).unwrap(), audio::ChannelMode::Mix);
  assert_eq!(channel_mode(&head("channel=center")).unwrap(), audio::ChannelMode::Center);
  assert_eq!(
    channel_mode(&head("language=en&channel=auto-center")).unwrap(),
    audio::ChannelMode::AutoCenter
  );
  let err = channel_mode(&head("channel=bogus")).unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("mix, center, auto-center"), "{}", err.message);
}

#[test]
fn resolves_channel_from_query_and_form() {
  use audio::ChannelMode;
  let form = |val: &str| vec![("channel".to_string(), val.as_bytes().to_vec())];

  assert_eq!(parse_form_channel(&[]).unwrap(), None);
  assert_eq!(parse_form_channel(&form("")).unwrap(), None);
  assert_eq!(parse_form_channel(&form("auto-center")).unwrap(), Some(ChannelMode::AutoCenter));
  assert_eq!(parse_form_channel(&form("bad")).unwrap_err().status, 400);

  assert_eq!(resolve_channel(None, None).unwrap(), ChannelMode::Mix);
  assert_eq!(
    resolve_channel(Some(ChannelMode::AutoCenter), None).unwrap(),
    ChannelMode::AutoCenter
  );
  assert_eq!(
    resolve_channel(None, Some(ChannelMode::AutoCenter)).unwrap(),
    ChannelMode::AutoCenter
  );
  assert_eq!(
    resolve_channel(Some(ChannelMode::AutoCenter), Some(ChannelMode::AutoCenter)).unwrap(),
    ChannelMode::AutoCenter
  );
  let err = resolve_channel(Some(ChannelMode::Center), Some(ChannelMode::AutoCenter)).unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("conflicts"), "{}", err.message);
  let err = resolve_channel(Some(ChannelMode::AutoCenter), Some(ChannelMode::Mix)).unwrap_err();
  assert_eq!(err.status, 400);
}

#[test]
fn resolves_separate_and_validates_separator_path() {
  let form = |val: &str| vec![("separate".to_string(), val.as_bytes().to_vec())];
  assert_eq!(parse_form_separate(&[]).unwrap(), None);
  assert_eq!(parse_form_separate(&form("")).unwrap(), None);
  assert_eq!(parse_form_separate(&form("true")).unwrap(), Some(true));
  assert_eq!(parse_form_separate(&form("false")).unwrap(), Some(false));
  assert_eq!(parse_form_separate(&form("maybe")).unwrap_err().status, 400);

  assert!(!resolve_separate(None, None).unwrap());
  assert!(resolve_separate(Some(true), None).unwrap());
  assert!(resolve_separate(None, Some(true)).unwrap());
  assert!(resolve_separate(Some(true), Some(true)).unwrap());
  assert!(!resolve_separate(Some(false), Some(false)).unwrap());
  let err = resolve_separate(Some(true), Some(false)).unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("conflicts"), "{}", err.message);
  assert_eq!(resolve_separate(Some(false), Some(true)).unwrap_err().status, 400);

  // Query and form parity on TranscribeRequest.
  let from_form = TranscribeRequest::from_form(
    &[("separate".into(), b"true".to_vec()), ("response_format".into(), b"verbose_json".to_vec())],
    RequestDefaults::default(),
    true,
    true,
  )
  .unwrap();
  let from_query =
    TranscribeRequest::from_query("separate=true&output=verbose_json", RequestDefaults::default())
      .unwrap();
  assert!(from_form.separate);
  assert_eq!(from_form, from_query);
  assert_eq!(
    TranscribeRequest::from_query("separate=maybe", RequestDefaults::default()).unwrap_err().status,
    400
  );

  // Valid synthetic dbs_tiger GGUF passes startup validation; wrong role and missing fail.
  let ok_path = std::env::temp_dir().join(format!("wavo-serve-sep-ok-{}.gguf", std::process::id()));
  let mut gguf = b"GGUF\x03\0\0\0".to_vec();
  gguf.extend(0u64.to_le_bytes()); // tensors
  gguf.extend(1u64.to_le_bytes()); // keys
  gguf.extend(20u64.to_le_bytes());
  gguf.extend(b"general.architecture");
  gguf.extend(8u32.to_le_bytes());
  gguf.extend(9u64.to_le_bytes());
  gguf.extend(b"dbs_tiger");
  std::fs::write(&ok_path, &gguf).unwrap();
  let res = validate_separator_path(&ok_path);
  let role = models::role(&ok_path);
  std::fs::remove_file(&ok_path).unwrap();
  res.unwrap();
  assert_eq!(role, models::ModelRole::Separation);
  assert_eq!(
    separator_display_name(std::path::Path::new("/tmp/models/dbs-tiger-dnr-F16.gguf")),
    "dbs-tiger-dnr-F16.gguf"
  );

  // Missing --separator config rejects separate=true with 400 naming --separator PATH.
  let err = ensure_separator_configured(None).unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("--separator PATH"), "{}", err.message);
  assert!(ensure_separator_configured(Some(std::path::Path::new("/x.gguf"))).is_ok());

  // Post-file separate=true on a streamed multipart request fails with HTTP 400.
  let err = check_final_separate(None, &form("true"), false).unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("before file"), "{}", err.message);
  assert!(check_final_separate(None, &form("false"), false).is_ok());
  assert!(check_final_separate(None, &form("true"), true).is_ok());
  assert_eq!(check_final_separate(Some(true), &form("false"), true).unwrap_err().status, 400);
  assert_eq!(check_final_separate(None, &form("false"), true).unwrap_err().status, 400);
}

#[test]
fn validates_aligner_path_and_unconfigured_error() {
  let ok_path =
    std::env::temp_dir().join(format!("wavo-serve-align-ok-{}.gguf", std::process::id()));
  let mut gguf = b"GGUF\x03\0\0\0".to_vec();
  gguf.extend(0u64.to_le_bytes()); // tensors
  gguf.extend(1u64.to_le_bytes()); // keys
  gguf.extend(20u64.to_le_bytes());
  gguf.extend(b"general.architecture");
  gguf.extend(8u32.to_le_bytes());
  gguf.extend((wavo::_ALIGNER_ARCH.len() as u64).to_le_bytes());
  gguf.extend(wavo::_ALIGNER_ARCH.as_bytes());
  std::fs::write(&ok_path, &gguf).unwrap();
  let res = validate_aligner_path(&ok_path);
  let arch = models::architecture(&ok_path);
  std::fs::remove_file(&ok_path).unwrap();
  res.unwrap();
  assert_eq!(arch.as_deref(), Some(wavo::_ALIGNER_ARCH));
  assert_eq!(
    aligner_display_name(std::path::Path::new("/models/Qwen3-ForcedAligner-0.6B-Q8_0.gguf")),
    "Qwen3-ForcedAligner-0.6B-Q8_0.gguf"
  );

  let err = ensure_aligner_configured(None).unwrap_err();
  assert_eq!(err.status, 503);
  assert!(err.message.contains("--aligner PATH"), "{}", err.message);
  assert!(ensure_aligner_configured(Some(std::path::Path::new("/x.gguf"))).is_ok());
}

#[test]
fn stream_form_audio_returns_selection_only_for_auto_center() {
  let mut wav = std::io::Cursor::new(Vec::new());
  let spec = hound::WavSpec {
    channels: 2,
    sample_rate: 16_000,
    bits_per_sample: 16,
    sample_format: hound::SampleFormat::Int,
  };
  let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
  for _ in 0..160 {
    writer.write_sample(1000i16).unwrap();
    writer.write_sample(1000i16).unwrap();
  }
  writer.finalize().unwrap();
  let wav = wav.into_inner();

  let run = |mode| {
    let mut body = Vec::new();
    body.extend_from_slice(
      b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"s.wav\"\r\n\r\n",
    );
    body.extend_from_slice(&wav);
    body.extend_from_slice(b"\r\n--b--\r\n");
    let raw_head = format!(
      "POST /v1/audio/transcriptions HTTP/1.1\r\n\
       Content-Type: multipart/form-data; boundary=b\r\n\
       Content-Length: {}\r\n\r\n",
      body.len()
    );
    let mut reader = BufReader::new(io::Cursor::new(
      raw_head.into_bytes().into_iter().chain(body).collect::<Vec<_>>(),
    ));
    let head = http::head(&mut reader).unwrap().unwrap();
    let mut out = Vec::new();
    let mut fields = Vec::new();
    stream_form_audio(&mut reader, &mut out, &head, "file", false, mode, &mut fields).unwrap()
  };

  let (pcm_mix, sel_mix) = run(audio::ChannelMode::Mix);
  let (pcm_center, sel_center) = run(audio::ChannelMode::Center);
  let (pcm_auto, sel_auto) = run(audio::ChannelMode::AutoCenter);
  assert_eq!(pcm_mix.len(), 160);
  assert_eq!(pcm_center.len(), 160);
  assert_eq!(pcm_auto.len(), 160);
  assert!(sel_mix.is_none());
  assert!(sel_center.is_none());
  let sel = sel_auto.expect("auto-center must return selection metadata");
  assert_eq!(sel.mode, audio::ChannelMode::AutoCenter);
  assert_eq!(sel.selected_source, audio::SelectedSource::Mix);
  assert_eq!(sel.fallback_reason, Some(audio::FallbackReason::NoFrontCenter));
  assert!(sel.whole_track_fallback);
}

#[test]
fn unescapes_form_encoded_query_values() {
  assert_eq!(unescape_query("mjc%2Fmodel.gguf"), "mjc/model.gguf");
  assert_eq!(unescape_query("New+York,Quirk%20Quid"), "New York,Quirk Quid");
  assert_eq!(unescape_query("100%+ok%ZZ"), "100% ok%ZZ");
}

#[test]
fn translate_json_requires_target_language() {
  let err = parse_translate_json(br#"{"text":"hello"}"#, "").unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("\"to\""), "{}", err.message);

  let err = parse_translate_json(br#"{"to":"","text":"hello"}"#, "").unwrap_err();
  assert_eq!(err.status, 400);

  let ok = parse_translate_json(br#"{"text":"hello"}"#, "to=en").unwrap();
  assert_eq!(ok.to, "en");
}

#[test]
fn translate_json_rejects_malformed_or_ambiguous_payloads() {
  let err = parse_translate_json(br#"{not json"#, "to=en").unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("invalid JSON"), "{}", err.message);

  let err = parse_translate_json(br#"{"to":"en"}"#, "").unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("text"), "{}", err.message);

  let err = parse_translate_json(br#"{"to":"en","text":"hi","texts":["hi"]}"#, "").unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("only one"), "{}", err.message);

  let err = parse_translate_json(br#"["en"]"#, "to=en").unwrap_err();
  assert_eq!(err.status, 400);
  assert!(err.message.contains("object"), "{}", err.message);
}

#[test]
fn translate_json_parses_text_texts_and_cues() {
  let text = parse_translate_json(
    r#"{"to":"en","source":"ru","context":"prev","glossary":["Резидентура=Rezidentura"],"text":"привет"}"#
      .as_bytes(),
    "",
  )
  .unwrap();
  assert_eq!(text.to, "en");
  assert_eq!(text.source.as_deref(), Some("ru"));
  assert_eq!(text.context.as_deref(), Some("prev"));
  assert_eq!(text.glossary, vec![("Резидентура".to_string(), "Rezidentura".to_string())]);
  assert_eq!(text.payload, TranslatePayload::Text("привет".to_string()));

  let texts = parse_translate_json(br#"{"to":"en","texts":["a","b"]}"#, "").unwrap();
  assert_eq!(texts.payload, TranslatePayload::Texts(vec!["a".into(), "b".into()]));

  let cues = parse_translate_json(
    br#"{"to":"en","cues":[{"start_ms":0,"end_ms":1000,"speaker":1,"text":"hi"},{"start_ms":1000,"end_ms":2000,"speaker":null,"text":"yo"}]}"#,
    "",
  )
  .unwrap();
  assert_eq!(
    cues.payload,
    TranslatePayload::Cues(vec![
      TranslateCue { start_ms: 0, end_ms: 1000, speaker: Some(1), text: "hi".into() },
      TranslateCue { start_ms: 1000, end_ms: 2000, speaker: None, text: "yo".into() },
    ])
  );
}

#[test]
fn translate_json_parses_glossary_forms_and_query_fallback() {
  let req = parse_translate_json(
    br#"{"to":"en","text":"hi","glossary":["A=B",["C","D"]]}"#,
    "glossary=E%3DF",
  )
  .unwrap();
  assert_eq!(req.glossary, vec![("A".into(), "B".into()), ("C".into(), "D".into())]);

  let req =
    parse_translate_json(br#"{"to":"en","text":"hi"}"#, "glossary=E%3DF&source=ru").unwrap();
  assert_eq!(req.source.as_deref(), Some("ru"));
  assert_eq!(req.glossary, vec![("E".into(), "F".into())]);

  let err =
    parse_translate_json(br#"{"to":"en","text":"hi","glossary":[{"bad":1}]}"#, "").unwrap_err();
  assert_eq!(err.status, 400);
}

#[test]
fn translate_mode_detects_format() {
  assert_eq!(translate_mode("application/json", None, br#"{"a":1}"#), TranslateHttpMode::Json);
  assert_eq!(translate_mode("", None, br#"  {"a":1}"#), TranslateHttpMode::Json);
  assert_eq!(translate_mode("text/plain", None, b"hello"), TranslateHttpMode::Text);
  assert_eq!(translate_mode("text/vtt; charset=utf-8", None, b"WEBVTT"), TranslateHttpMode::Vtt);
  assert_eq!(
    translate_mode("application/x-subrip", None, b"1\n00:00:00,000 --> 00:00:01,000\nhi\n"),
    TranslateHttpMode::Srt
  );
  assert_eq!(translate_mode("application/json", Some("srt"), br#"{}"#), TranslateHttpMode::Srt);
  assert_eq!(translate_mode("application/json", Some("vtt"), br#"{}"#), TranslateHttpMode::Vtt);
  assert_eq!(translate_mode("application/json", Some("txt"), br#"{}"#), TranslateHttpMode::Text);
}

fn short_reply(note: &str) -> Reply {
  Reply { content_type: TEXT, body: String::new(), note: note.to_string() }
}

fn short_model() -> &'static ModelInfo {
  hub::lookup("gigaam-v3").unwrap()
}

/// A queued job, and the receiver of the reply it will send.
fn short_job(model: &'static ModelInfo, samples: usize) -> (ShortJob, mpsc::Receiver<Res<Reply>>) {
  let (done, reply) = mpsc::sync_channel(1);
  let job = ShortJob {
    model: Some(model),
    key: None,
    samples,
    work: JobWork::Task(Box::new(|_| Ok(short_reply("")))),
    done,
  };
  (job, reply)
}

fn clip_key(language: Option<&str>, hotwords: &[&str]) -> Option<BatchKey> {
  Some(BatchKey {
    language: language.map(str::to_string),
    hotwords: hotwords.iter().map(|s| s.to_string()).collect(),
  })
}

/// Two short requests queued for the same model and a similar length run as one batch.
#[test]
fn queued_short_requests_batch() {
  let (a, _a) = short_job(short_model(), 16_000);
  let (b, _b) = short_job(short_model(), 17_000);
  let mut queue: VecDeque<_> = [a, b].into();
  let batch = take_batch(&mut queue);
  assert_eq!(batch.len(), 2);
  assert!(queue.is_empty(), "both were taken");
}

/// A request that arrives alone runs immediately: no partner is waited for.
#[test]
fn a_lone_request_runs_at_once() {
  let batcher = Arc::new(ShortBatcher::new(true));
  let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
  let flag = ran.clone();
  let reply = batcher.run(short_model(), 16_000, move |_| {
    flag.store(true, Ordering::Relaxed);
    Ok(short_reply("lone"))
  });
  assert_eq!(reply.unwrap().note, "lone");
  assert!(ran.load(Ordering::Relaxed), "it runs before `run` returns");
}

/// Without the opt-in, or for long audio, a request runs on its own thread and takes no lane.
#[test]
fn off_or_long_audio_bypasses_the_lane() {
  for (enabled, samples) in [(false, 16_000), (true, SHORT_MAX + 1)] {
    let batcher = Arc::new(ShortBatcher::new(enabled));
    let probe = batcher.clone();
    let seen = Arc::new(Mutex::new(None));
    let record = seen.clone();
    let reply = batcher.run(short_model(), samples, move |_| {
      let lane = probe.lane.lock().unwrap();
      *record.lock().unwrap() = Some((lane.running, lane.queue.len()));
      Ok(short_reply("direct"))
    });
    assert_eq!(reply.unwrap().note, "direct");
    assert_eq!(*seen.lock().unwrap(), Some((false, 0)), "no lane was taken");
  }
}

/// Only the same model and a similar length combine; others wait for their own batch.
#[test]
fn only_matching_model_and_length_batch() {
  let gigaam = short_model();
  let whisper = hub::lookup("whisper-tiny").unwrap();
  let jobs = [
    short_job(gigaam, 16_000),
    short_job(whisper, 16_000),
    short_job(gigaam, 16_000 + SHORT_SPREAD + 1),
    short_job(gigaam, 17_000),
  ];
  let mut queue: VecDeque<_> = jobs.into_iter().map(|(job, _)| job).collect();
  let batch = take_batch(&mut queue);
  assert_eq!(batch.len(), 2);
  assert_eq!(batch[1].samples, 17_000);
  assert_eq!(queue.len(), 2, "the other model and the far longer clip wait");

  // A clip past `SHORT_MAX` runs alone even when others are queued.
  let (a, _a) = short_job(gigaam, SHORT_MAX + 1);
  let (b, _b) = short_job(gigaam, SHORT_MAX + 1);
  let mut queue: VecDeque<_> = [a, b].into();
  assert_eq!(take_batch(&mut queue).len(), 1);
}

/// Every request of a batch gets the same batch number.
#[test]
fn a_batch_shares_its_number() {
  let batcher = Arc::new(ShortBatcher::new(true));
  let seen = Arc::new(Mutex::new(Vec::new()));
  let mut replies = Vec::new();
  {
    let mut lane = batcher.lane.lock().unwrap();
    lane.running = true;
    for samples in [16_000, 17_000] {
      let seen = seen.clone();
      let (done, reply) = mpsc::sync_channel(1);
      replies.push(reply);
      let task = Box::new(move |id| {
        seen.lock().unwrap().push(id);
        Ok(short_reply(""))
      });
      lane.queue.push_back(ShortJob {
        model: Some(short_model()),
        key: None,
        samples,
        work: JobWork::Task(task),
        done,
      });
    }
  }
  Arc::clone(&batcher).work();
  let ids = seen.lock().unwrap().clone();
  assert_eq!(ids.len(), 2);
  assert_eq!(ids[0], ids[1], "one batch");
  assert!(!batcher.lane.lock().unwrap().running, "the lane is freed");
  for reply in replies {
    assert!(reply.recv().unwrap().is_ok());
  }
}

/// The request whose reply is ready returns it without running the queued ones on its thread.
#[test]
fn a_queued_request_does_not_run_on_the_first_requests_thread() {
  let batcher = Arc::new(ShortBatcher::new(true));
  let model = short_model();
  let (first_thread, second_thread) = (Arc::new(Mutex::new(None)), Arc::new(Mutex::new(None)));
  let (ran, first, second) = (batcher.clone(), first_thread.clone(), second_thread.clone());
  let (ran_tx, ran_rx) = mpsc::channel();
  let queued = Arc::new(Mutex::new(None));
  let wait = queued.clone();
  let reply = batcher.run(model, 16_000, move |_| {
    *first.lock().unwrap() = Some(std::thread::current().id());
    let batcher = ran.clone();
    let second = second.clone();
    let spawned = std::thread::spawn(move || {
      batcher.run(model, 17_000, move |_| {
        *second.lock().unwrap() = Some(std::thread::current().id());
        ran_tx.send(()).unwrap();
        Ok(short_reply("second"))
      })
    });
    // Wait until the second request is queued, so it cannot take the lane itself.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while ran.lane.lock().unwrap().queue.is_empty() {
      assert!(std::time::Instant::now() < deadline, "second request never queued");
      std::thread::yield_now();
    }
    *wait.lock().unwrap() = Some(spawned);
    Ok(short_reply("first"))
  });
  assert_eq!(reply.unwrap().note, "first");
  ran_rx.recv_timeout(Duration::from_secs(10)).expect("the queued request runs");
  let first = first_thread.lock().unwrap().unwrap();
  let second = second_thread.lock().unwrap().unwrap();
  assert_ne!(first, second, "the worker ran the queued request");
  queued.lock().unwrap().take().unwrap().join().unwrap().unwrap();
}

/// Spread is bounded across the whole batch (min to max), not just from the oldest request.
#[test]
fn batch_spread_checks_min_to_max() {
  let model = &crate::hub::MODELS[0];
  let mut queue = VecDeque::new();
  for samples in [3 * 16_000, 16_000, 5 * 16_000] {
    let (done, _) = std::sync::mpsc::sync_channel(1);
    queue.push_back(ShortJob {
      model: Some(model),
      key: None,
      samples,
      work: JobWork::Task(Box::new(|_| Ok(short_reply("ok")))),
      done,
    });
  }
  let batch = take_batch(&mut queue);
  let lens: Vec<usize> = batch.iter().map(|j| j.samples).collect();
  assert_eq!(lens, vec![3 * 16_000, 16_000]);
  assert_eq!(queue.len(), 1);
  assert_eq!(queue[0].samples, 5 * 16_000);
}

/// Rolling staging buffers grow geometrically up to `limit` without doubling to 2× `limit`.
#[test]
fn extend_capped_never_doubles_past_limit() {
  let limit = 3_840_000usize; // 2 * 120s * 16 kHz = 15.36 MiB of f32
  let chunk = vec![0.25f32; 16_000];
  let mut buf = Vec::new();
  for _ in 0..(limit / chunk.len()) {
    extend_capped(&mut buf, &chunk, Some(limit));
  }
  assert_eq!(buf.len(), limit);
  assert!(buf.capacity() <= limit, "capacity {} exceeded limit {limit}", buf.capacity());
}

/// Upload concurrency gate admits up to `limit` holders and releases slots on drop.
#[test]
fn upload_gate_bounds_concurrency_and_releases() {
  let counter = AtomicUsize::new(0);
  let a = try_acquire_slot(&counter, 2).expect("slot 1");
  let b = try_acquire_slot(&counter, 2).expect("slot 2");
  assert!(try_acquire_slot(&counter, 2).is_none());
  drop(a);
  let _c = try_acquire_slot(&counter, 2).expect("slot released");
  assert!(try_acquire_slot(&counter, 2).is_none());
  drop((b, _c));
  assert_eq!(counter.load(Ordering::Relaxed), 0);
}

/// Only `1`, `true` or `yes`, any case, turn the opt-in on.
#[test]
fn batch_short_opt_in_is_strict() {
  for on in ["1", "true", "TRUE", " yes "] {
    assert!(batch_short(Some(on)), "{on}");
  }
  for off in ["", "0", "false", "off", "no", "on", "y", "2", "truee"] {
    assert!(!batch_short(Some(off)), "{off}");
  }
  assert!(!batch_short(None));
}

/// Clips with different language hints or hotwords never share one GPU batch.
#[test]
fn batch_separates_mismatched_language_or_hotwords() {
  let model = hub::lookup("moss-transcribe").unwrap();
  let mk = |key, samples| {
    let (done, _) = mpsc::sync_channel(1);
    ShortJob {
      model: Some(model),
      key,
      samples,
      work: JobWork::Task(Box::new(|_| Ok(short_reply("")))),
      done,
    }
  };
  let mut queue: VecDeque<_> = [
    mk(clip_key(Some("en"), &[]), 16_000),
    mk(clip_key(Some("ru"), &[]), 16_000),
    mk(clip_key(Some("en"), &["wavo"]), 16_000),
    mk(None, 16_000),
    mk(clip_key(Some("en"), &[]), 17_000),
  ]
  .into();
  let batch = take_batch(&mut queue);
  let lens: Vec<usize> = batch.iter().map(|j| j.samples).collect();
  assert_eq!(lens, vec![16_000, 17_000]);
  assert_eq!(queue.len(), 3, "mismatched lang, hotwords, and untagged task wait");
}

#[test]
fn exclusive_jobs_never_batch_with_speech_clips() {
  let (speech, _) = short_job(short_model(), 16_000);
  let (done, _) = mpsc::sync_channel(1);
  let exclusive = ShortJob {
    model: None,
    key: None,
    samples: 16_000,
    work: JobWork::Task(Box::new(|_| Ok(short_reply("")))),
    done,
  };
  let mut queue: VecDeque<_> = [exclusive, speech].into();
  let first = take_batch(&mut queue);
  assert_eq!(first.len(), 1);
  assert!(first[0].model.is_none());
  let second = take_batch(&mut queue);
  assert_eq!(second.len(), 1);
  assert_eq!(second[0].model, Some(short_model()));
  assert!(queue.is_empty());
}

/// `run_group` calls the batch executor once for 2+ items and uses the single path for 1 item.
#[test]
fn run_group_batches_multiple_and_skips_for_single() {
  let batch_calls = AtomicUsize::new(0);
  let single_calls = AtomicUsize::new(0);

  let (tx0, rx0) = mpsc::sync_channel(1);
  run_group(
    vec![("solo", tx0)],
    |item| {
      single_calls.fetch_add(1, Ordering::Relaxed);
      Ok(short_reply(item))
    },
    |_| {
      batch_calls.fetch_add(1, Ordering::Relaxed);
      vec![]
    },
  );
  assert_eq!(rx0.recv().unwrap().unwrap().note, "solo");
  assert_eq!(single_calls.load(Ordering::Relaxed), 1);
  assert_eq!(batch_calls.load(Ordering::Relaxed), 0);

  let (tx1, rx1) = mpsc::sync_channel(1);
  let (tx2, rx2) = mpsc::sync_channel(1);
  let (tx3, rx3) = mpsc::sync_channel(1);
  run_group(
    vec![("a", tx1), ("b", tx2), ("c", tx3)],
    |_| {
      single_calls.fetch_add(1, Ordering::Relaxed);
      Ok(short_reply("bad"))
    },
    |items| {
      batch_calls.fetch_add(1, Ordering::Relaxed);
      assert_eq!(items.len(), 3);
      items.iter().map(|s| Ok(short_reply(s))).collect()
    },
  );
  assert_eq!(rx1.recv().unwrap().unwrap().note, "a");
  assert_eq!(rx2.recv().unwrap().unwrap().note, "b");
  assert_eq!(rx3.recv().unwrap().unwrap().note, "c");
  assert_eq!(single_calls.load(Ordering::Relaxed), 1);
  assert_eq!(batch_calls.load(Ordering::Relaxed), 1);
}

/// If the worker exits via panic, `WorkerGuard` frees the lane and fails every queued caller.
#[test]
fn worker_guard_releases_lane_and_drains_queue_on_unwind() {
  let batcher = Arc::new(ShortBatcher::new(true));
  let (job, rx) = short_job(short_model(), 16_000);
  {
    let mut lane = batcher.lane.lock().unwrap();
    lane.running = true;
    lane.queue.push_back(job);
  }
  let res = catch_unwind(AssertUnwindSafe(|| {
    let _guard = WorkerGuard { batcher: &batcher, active: true };
    panic!("simulated worker panic");
  }));
  assert!(res.is_err());
  let lane = batcher.lane.lock().unwrap();
  assert!(!lane.running, "lane must be released on unwind");
  assert!(lane.queue.is_empty(), "queued callers must be drained");
  drop(lane);
  let Err(err) = rx.recv().unwrap() else { panic!("expected 500 error") };
  assert_eq!(err.status, 500);
}

/// `run_value` holds the lane only during the GPU step and releases it before post-processing.
#[test]
fn run_value_releases_lane_before_post_processing() {
  let batcher = Arc::new(ShortBatcher::new(true));
  let model = short_model();
  let seen = Arc::new(Mutex::new(Vec::new()));

  let probe = Arc::clone(&batcher);
  let log = Arc::clone(&seen);
  let value = batcher
    .run_value(model, 16_000, move |_| {
      let running = probe.lane.lock().unwrap().running;
      log.lock().unwrap().push(("gpu1", running));
      Ok(42usize)
    })
    .unwrap();
  assert_eq!(value, 42);

  let running = batcher.lane.lock().unwrap().running;
  seen.lock().unwrap().push(("cpu", running));

  let probe = Arc::clone(&batcher);
  let log = Arc::clone(&seen);
  let reply = batcher
    .run(model, 16_000, move |_| {
      let running = probe.lane.lock().unwrap().running;
      log.lock().unwrap().push(("gpu2", running));
      Ok(short_reply("done"))
    })
    .unwrap();
  assert_eq!(reply.note, "done");
  assert!(!batcher.lane.lock().unwrap().running);
  assert_eq!(*seen.lock().unwrap(), vec![("gpu1", true), ("cpu", false), ("gpu2", true)]);

  let err =
    batcher.run_value::<usize>(model, 16_000, |_| Err(fail(500, "diarizing: boom"))).unwrap_err();
  assert_eq!(err, fail(500, "diarizing: boom"));
  assert!(!batcher.lane.lock().unwrap().running);

  let panicked = batcher.run_value::<usize>(model, 16_000, |_| panic!("boom")).unwrap_err();
  assert_eq!(panicked, fail(500, "wavo panicked"));
  assert!(!batcher.lane.lock().unwrap().running);
}

#[test]
fn multichannel_stream_headers_and_eligibility() {
  let mk = |headers: &[(&str, &str)]| Head {
    method: "POST".into(),
    path: "/v1/audio/transcriptions".into(),
    query: String::new(),
    headers: headers.iter().map(|&(k, v)| (k.into(), v.into())).collect(),
  };
  assert_eq!(known_content_length(&mk(&[("content-length", "6000000000")])), Some(6_000_000_000));
  assert_eq!(
    known_content_length(&mk(&[
      ("content-length", "6000000000"),
      ("transfer-encoding", "chunked"),
    ])),
    None
  );
  assert_eq!(known_content_length(&mk(&[("content-length", "bad")])), None);
  assert_eq!(known_content_length(&mk(&[])), None);
  assert!(is_multipart_form(&mk(&[("content-type", "Multipart/Form-Data; boundary=abc")])));
  assert!(!is_multipart_form(&mk(&[("content-type", "application/json")])));

  let parse = |pairs: &[(&str, &str)]| {
    let fields: Vec<(String, Vec<u8>)> =
      pairs.iter().map(|&(k, v)| (k.to_string(), v.as_bytes().to_vec())).collect();
    TranscribeRequest::from_form_pre_file(&fields, RequestDefaults::default()).unwrap()
  };
  let parakeet = hub::lookup("parakeet-v3").unwrap();
  let moss = hub::lookup("moss-transcribe").unwrap();

  // Non-diarized parakeet-v3 with verbose_json, window_ms=4000, and any language qualifies.
  let pk_req =
    parse(&[("response_format", "verbose_json"), ("window_ms", "4000"), ("language", "fr")]);
  assert!(multichannel_stream_eligible_for(&pk_req, audio::ChannelMode::Center, Some(parakeet)));
  assert!(multichannel_stream_eligible_for(
    &pk_req,
    audio::ChannelMode::AutoCenter,
    Some(parakeet)
  ));
  assert!(!multichannel_stream_eligible_for(&pk_req, audio::ChannelMode::Mix, Some(parakeet)));

  // Diarization, embeddings, or speaker_context require native speakers (MOSS, not parakeet).
  for pairs in [
    &[("response_format", "diarized_json")][..],
    &[("diarize", "true")][..],
    &[("include_embeddings", "true")][..],
    &[("response_format", "diarized_json"), ("speaker_context", "{}")][..],
  ] {
    let req = parse(pairs);
    assert!(!multichannel_stream_eligible_for(
      &req,
      audio::ChannelMode::AutoCenter,
      Some(parakeet)
    ));
    assert!(multichannel_stream_eligible_for(&req, audio::ChannelMode::AutoCenter, Some(moss)));
  }

  // Whole-track features and oversized windows stay ineligible.
  for pairs in [
    &[("window_ms", "0")][..],
    &[("window_ms", "4294967295")][..],
    &[("window_ms", "300001")][..],
    &[("vad", "true")][..],
    &[("separate", "true")][..],
    &[("stream", "true")][..],
  ] {
    let req = parse(pairs);
    assert!(
      !multichannel_stream_eligible_for(&req, audio::ChannelMode::Center, Some(moss)),
      "{pairs:?}"
    );
  }

  // Missing routed model is ineligible.
  let req = parse(&[("response_format", "verbose_json")]);
  assert!(!multichannel_stream_eligible_for(&req, audio::ChannelMode::Center, None));
}

#[test]
fn pending_pcm_preserves_i16_and_full_f32_precision() {
  let mut p = PendingPcm::Empty;
  p.push_i16(&[-32768, 0, 1234, 32767], Some(8));
  assert!(matches!(p, PendingPcm::I16(_)));
  assert_eq!(p.len(), 4);
  let expanded = p.into_f32();
  assert_eq!(expanded, vec![-1.0, 0.0, 1234.0 / 32768.0, 32767.0 / 32768.0]);

  // Non-PCM16 values are never quantized to i16.
  let exact = [0.123_456_79_f32, -0.000_001_23_f32, 0.999_999_94_f32];
  let mut pf = PendingPcm::Empty;
  pf.push_f32(&exact, Some(8));
  assert!(matches!(pf, PendingPcm::F32(_)));
  assert_eq!(pf.into_f32(), exact);
}
