// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Stateless cross-episode speaker matching against caller-supplied voice dictionaries.
//!
//! Callers own persistence, series scoping, and human corrections. Given [`SpeakerProfile`]
//! observations (either directly from [`SpeakerEmbedder::relink_profiles`] or loaded from saved
//! JSON without re-decoding audio) and an immutable [`VoiceDictionary`], [`match_profiles`]
//! ranks candidate voices by cosine similarity, abstains on weak or ambiguous evidence, resolves
//! authoritative character associations, and proposes conservative enrollment updates without
//! mutating the input dictionary.

use std::collections::{HashMap, HashSet};

use crate::error::{Result, bail};
use crate::redimnet::{SpeakerProfile, cosine};

/// Tolerance around `1.0` when validating that input embeddings are L2-normalized.
const NORM_TOL: f64 = 1e-2;

/// A known recurring voice supplied by the caller.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct KnownVoice {
  /// Stable caller-assigned voice identifier (distinct from recording-local `S1`..`Sn`).
  pub id: String,
  /// L2-normalized embedding matching the dictionary's pinned model and revision.
  pub embedding: Vec<f32>,
}

/// A character or real-person entry supplied by the caller.
///
/// Entries do not require a matching [`KnownVoice`], allowing callers to pass one-off episode
/// guests alongside recurring cast.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct CharacterEntry {
  /// Stable caller-assigned character identifier (distinct from [`KnownVoice::id`]).
  pub id: String,
  /// Display name for this character.
  pub name: String,
  /// Optional aliases, nicknames, or titles.
  pub aliases: Vec<String>,
}

/// Status of a [`VoiceAssociation`] between a voice and a character.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AssociationStatus {
  /// Manually or authoritatively confirmed association used for name resolution.
  Confirmed,
  /// Explicitly rejected association; never resolved automatically.
  Rejected,
  /// Unconfirmed hypothesis; retained for caller context without resolving a name.
  #[default]
  Proposed,
}

impl AssociationStatus {
  /// Stable snake_case wire label for JSON responses.
  pub const fn as_str(self) -> &'static str {
    match self {
      Self::Confirmed => "confirmed",
      Self::Rejected => "rejected",
      Self::Proposed => "proposed",
    }
  }
}

/// Relationship linking a [`KnownVoice`] to a [`CharacterEntry`].
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct VoiceAssociation {
  /// Caller-assigned voice identifier (`KnownVoice::id`).
  pub voice_id: String,
  /// Caller-assigned character identifier (`CharacterEntry::id`).
  pub character_id: String,
  /// Whether the association is confirmed, rejected, or proposed.
  pub status: AssociationStatus,
}

/// Immutable caller-supplied dictionary of known voices, characters, and associations.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct VoiceDictionary {
  /// Catalog name of the embedding model that produced `voices` (required when `voices` is
  /// non-empty).
  pub embedding_model: String,
  /// Full pinned repository revision commit of the embedding model (required when `voices` is
  /// non-empty).
  pub embedding_revision: String,
  /// Known recurring voices for one show and audio edition.
  pub voices: Vec<KnownVoice>,
  /// Known characters or cast entries (may include unassociated episode guests).
  pub characters: Vec<CharacterEntry>,
  /// Associations linking `voices` and `characters`.
  pub associations: Vec<VoiceAssociation>,
}

/// Thresholds controlling voice matching and separate enrollment proposals.
///
/// [`Default::default`] uses the conservative operating point calibrated on multi-episode
/// dialogue: matching requires cosine `>= 0.50`, margin `>= 0.08`, and `>= 1000 ms` of clean
/// speech; enrollment requires `>= 4000 ms` of clean speech, `min_pair_cos >= 0.55`, cosine
/// `>= 0.65`, and margin `>= 0.15`.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct MatchOptions {
  /// Minimum cosine similarity required to match a known voice.
  pub match_cos: f64,
  /// Minimum cosine gap between the top-1 and top-2 candidate voices.
  pub match_margin: f64,
  /// Minimum clean non-overlapping speech required to match a profile, in milliseconds.
  pub min_clean_ms: u64,
  /// Minimum clean non-overlapping speech required to propose enrollment, in milliseconds.
  pub enroll_min_clean_ms: u64,
  /// Minimum pairwise cosine among merged raw IDs required to propose enrollment.
  pub enroll_min_pair_cos: f64,
  /// Minimum match cosine required to propose enrollment.
  pub enroll_min_cos: f64,
  /// Minimum margin to the second-best voice required to propose enrollment.
  pub enroll_min_margin: f64,
  /// Whether canonical profiles merged from multiple raw IDs may propose enrollment (subject to
  /// `enroll_min_pair_cos`).
  pub allow_merged: bool,
}

impl Default for MatchOptions {
  fn default() -> Self {
    Self {
      match_cos: 0.50,
      match_margin: 0.08,
      min_clean_ms: 1_000,
      enroll_min_clean_ms: 4_000,
      enroll_min_pair_cos: 0.55,
      enroll_min_cos: 0.65,
      enroll_min_margin: 0.15,
      allow_merged: true,
    }
  }
}

/// Why [`match_profiles`] abstained from assigning a voice ID to a speaker profile.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbstainReason {
  /// The speaker profile had no embedding (`None`).
  NoEmbedding,
  /// The speaker profile had less clean speech than [`MatchOptions::min_clean_ms`].
  ShortCleanSpeech,
  /// The supplied dictionary contained no candidate voices.
  NoCandidateVoices,
  /// The best cosine similarity fell below [`MatchOptions::match_cos`].
  BelowThreshold,
  /// The gap to the second-best candidate fell below [`MatchOptions::match_margin`].
  AmbiguousMargin,
}

impl AbstainReason {
  /// Stable snake_case wire label for JSON responses.
  pub const fn as_str(self) -> &'static str {
    match self {
      Self::NoEmbedding => "no_embedding",
      Self::ShortCleanSpeech => "short_clean_speech",
      Self::NoCandidateVoices => "no_candidate_voices",
      Self::BelowThreshold => "below_threshold",
      Self::AmbiguousMargin => "ambiguous_margin",
    }
  }
}

/// Proposed dictionary update for a matched speaker profile.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnrollAction {
  /// The caller may append this observation to the matched voice.
  AddObservation,
  /// Leave the matched voice unchanged.
  Skip,
}

impl EnrollAction {
  /// Stable snake_case wire label for JSON responses.
  pub const fn as_str(self) -> &'static str {
    match self {
      Self::AddObservation => "add_observation",
      Self::Skip => "skip",
    }
  }
}

/// Reason supporting an [`EnrollAction`] proposal.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnrollReason {
  /// Passed all matching and purity gates.
  Eligible,
  /// Profile did not match a known voice.
  Unmatched,
  /// Profile had less clean speech than [`MatchOptions::enroll_min_clean_ms`].
  ShortCleanSpeech,
  /// Merged clusters are disabled by [`MatchOptions::allow_merged`].
  MergedCluster,
  /// `min_pair_cos` fell below [`MatchOptions::enroll_min_pair_cos`].
  LowMinPairCos,
  /// Best cosine fell below [`MatchOptions::enroll_min_cos`].
  LowMatchCos,
  /// Margin fell below [`MatchOptions::enroll_min_margin`].
  LowMargin,
}

impl EnrollReason {
  /// Stable snake_case wire label for JSON responses.
  pub const fn as_str(self) -> &'static str {
    match self {
      Self::Eligible => "eligible",
      Self::Unmatched => "unmatched",
      Self::ShortCleanSpeech => "short_clean_ms",
      Self::MergedCluster => "merged_cluster",
      Self::LowMinPairCos => "low_min_pair_cos",
      Self::LowMatchCos => "low_match_cos",
      Self::LowMargin => "low_margin",
    }
  }
}

/// Matching decision and separate enrollment proposal for one [`SpeakerProfile`].
///
/// [`Self::cosine`] is a raw similarity measurement, not a calibrated probability.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileMatch {
  /// Canonical 0-based speaker ID matching [`SpeakerProfile::id`].
  pub speaker_id: u32,
  /// Matched caller-assigned voice ID, or `None` when abstaining.
  pub voice_id: Option<String>,
  /// Highest cosine similarity against `dict.voices`, when scored.
  pub cosine: Option<f64>,
  /// Second-highest cosine similarity against `dict.voices`, when at least two voices exist.
  pub second_cosine: Option<f64>,
  /// `cosine - second_cosine`, when at least two voices exist.
  pub margin: Option<f64>,
  /// Reason for abstaining when `voice_id` is `None`.
  pub abstain_reason: Option<AbstainReason>,
  /// Resolved character ID from a confirmed association, if any.
  pub character_id: Option<String>,
  /// Resolved character display name, matching `character_id`.
  pub character_name: Option<String>,
  /// Status of the resolved association (`Confirmed` when `character_id` is `Some`).
  pub association_status: Option<AssociationStatus>,
  /// Whether this observation is safe to propose for updating the matched voice.
  pub enroll_action: EnrollAction,
  /// Reason supporting `enroll_action`.
  pub enroll_reason: EnrollReason,
}

fn validate_unit_vector(vec: &[f32], expected_dim: &mut Option<usize>, label: &str) -> Result<()> {
  if vec.is_empty() {
    bail!("{label}: embedding must not be empty");
  }
  match *expected_dim {
    Some(dim) if vec.len() != dim => {
      bail!("{label}: embedding dimension {} does not match expected {dim}", vec.len());
    }
    None => *expected_dim = Some(vec.len()),
    _ => {}
  }
  let mut norm_sq = 0.0f64;
  for &v in vec {
    if !v.is_finite() {
      bail!("{label}: embedding contains non-finite value");
    }
    let vf = v as f64;
    norm_sq += vf * vf;
  }
  let norm = norm_sq.sqrt();
  if (norm - 1.0).abs() > NORM_TOL {
    bail!("{label}: embedding is not L2-normalized (norm={norm:.4})");
  }
  Ok(())
}

impl VoiceDictionary {
  /// Validates IDs, associations, model pin, and normalized vectors against the expected
  /// `embedding_model` and `embedding_revision`.
  ///
  /// When `voices` is empty, `embedding_model` and `embedding_revision` may be omitted (empty) to
  /// bootstrap a dictionary for a first episode.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Model`](crate::Error::Model) if the pin disagrees, an ID is empty or
  /// duplicated, an association dangles, or a vector is empty, non-finite, mismatched in dimension,
  /// or not L2-normalized.
  pub fn validate(&self, expected_model: &str, expected_revision: &str) -> Result<()> {
    if !self.voices.is_empty() {
      if self.embedding_model.is_empty() || self.embedding_revision.is_empty() {
        bail!("voice dictionary with voices requires embedding_model and embedding_revision");
      }
      if self.embedding_model != expected_model || self.embedding_revision != expected_revision {
        bail!(
          "incompatible embedding pin: dictionary has {}@{}, expected {expected_model}@{expected_revision}",
          self.embedding_model,
          self.embedding_revision
        );
      }
    } else if (!self.embedding_model.is_empty() && self.embedding_model != expected_model)
      || (!self.embedding_revision.is_empty() && self.embedding_revision != expected_revision)
    {
      bail!(
        "incompatible embedding pin: dictionary has {}@{}, expected {expected_model}@{expected_revision}",
        self.embedding_model,
        self.embedding_revision
      );
    }

    let mut voice_ids = HashSet::with_capacity(self.voices.len());
    let mut dim = None;
    for v in &self.voices {
      if v.id.trim().is_empty() {
        bail!("voice dictionary contains an empty voice id");
      }
      if !voice_ids.insert(v.id.as_str()) {
        bail!("duplicate voice id {:?}", v.id);
      }
      validate_unit_vector(&v.embedding, &mut dim, &format!("voice {:?}", v.id))?;
    }

    let mut char_ids = HashSet::with_capacity(self.characters.len());
    for c in &self.characters {
      if c.id.trim().is_empty() {
        bail!("voice dictionary contains an empty character id");
      }
      if c.name.trim().is_empty() {
        bail!("character {:?} has an empty name", c.id);
      }
      if !char_ids.insert(c.id.as_str()) {
        bail!("duplicate character id {:?}", c.id);
      }
    }

    let mut assoc_pairs = HashSet::with_capacity(self.associations.len());
    for a in &self.associations {
      if !voice_ids.contains(a.voice_id.as_str()) {
        bail!("association references unknown voice id {:?}", a.voice_id);
      }
      if !char_ids.contains(a.character_id.as_str()) {
        bail!("association references unknown character id {:?}", a.character_id);
      }
      if !assoc_pairs.insert((a.voice_id.as_str(), a.character_id.as_str())) {
        bail!(
          "duplicate association between voice {:?} and character {:?}",
          a.voice_id,
          a.character_id
        );
      }
    }
    Ok(())
  }
}

fn evaluate_enrollment(
  profile: &SpeakerProfile,
  voice_id: Option<&str>,
  best_cos: Option<f64>,
  margin: Option<f64>,
  options: &MatchOptions,
) -> (EnrollAction, EnrollReason) {
  if voice_id.is_none() || profile.embedding.is_none() {
    return (EnrollAction::Skip, EnrollReason::Unmatched);
  }
  if profile.clean_ms < options.enroll_min_clean_ms {
    return (EnrollAction::Skip, EnrollReason::ShortCleanSpeech);
  }
  if !options.allow_merged && profile.merged_from > 1 {
    return (EnrollAction::Skip, EnrollReason::MergedCluster);
  }
  if let Some(mpc) = profile.min_pair_cos
    && mpc < options.enroll_min_pair_cos
  {
    return (EnrollAction::Skip, EnrollReason::LowMinPairCos);
  }
  if best_cos.is_none_or(|c| c < options.enroll_min_cos) {
    return (EnrollAction::Skip, EnrollReason::LowMatchCos);
  }
  if let Some(m) = margin
    && m < options.enroll_min_margin
  {
    return (EnrollAction::Skip, EnrollReason::LowMargin);
  }
  (EnrollAction::AddObservation, EnrollReason::Eligible)
}

/// Matches episode `profiles` against an immutable caller-supplied `dict`, returning one
/// [`ProfileMatch`] per input profile in order.
///
/// Works identically on live profiles from [`SpeakerEmbedder::relink_profiles`](crate::SpeakerEmbedder::relink_profiles)
/// and on saved profiles deserialized without re-decoding audio. Never mutates `dict`, stores no
/// state across calls, and breaks exact cosine ties deterministically by `voice_id`.
///
/// # Errors
///
/// Returns [`Error::Model`](crate::Error::Model) if `dict` or any non-null profile embedding
/// fails validation (incompatible model/revision pin, duplicate IDs, dangling associations,
/// dimension mismatch, non-finite values, or non-normalized vectors).
///
/// # Examples
///
/// ```
/// use wavo::{
///   CharacterEntry, KnownVoice, MatchOptions, SpeakerProfile, VoiceAssociation,
///   AssociationStatus, VoiceDictionary, match_profiles,
/// };
///
/// let mut p = SpeakerProfile::default();
/// p.id = 0;
/// p.clean_ms = 5_000;
/// p.merged_from = 1;
/// p.embedding = Some(vec![1.0, 0.0, 0.0]);
///
/// let mut dict = VoiceDictionary::default();
/// dict.embedding_model = "redimnet2-plus".into();
/// dict.embedding_revision = "rev1".into();
/// let mut v = KnownVoice::default();
/// v.id = "v1".into();
/// v.embedding = vec![0.96, 0.28, 0.0];
/// dict.voices.push(v);
///
/// let out = match_profiles(&[p], "redimnet2-plus", "rev1", &dict, &MatchOptions::default())?;
/// assert_eq!(out[0].voice_id.as_deref(), Some("v1"));
/// # Ok::<(), wavo::Error>(())
/// ```
pub fn match_profiles(
  profiles: &[SpeakerProfile],
  embedding_model: &str,
  embedding_revision: &str,
  dict: &VoiceDictionary,
  options: &MatchOptions,
) -> Result<Vec<ProfileMatch>> {
  dict.validate(embedding_model, embedding_revision)?;

  let mut dim = dict.voices.first().map(|v| v.embedding.len());
  for p in profiles {
    if let Some(emb) = p.embedding.as_deref() {
      validate_unit_vector(emb, &mut dim, &format!("speaker S{}", p.id + 1))?;
    }
  }

  let char_by_id: HashMap<&str, &CharacterEntry> =
    dict.characters.iter().map(|c| (c.id.as_str(), c)).collect();
  // Resolve only authoritative confirmed associations; pick lowest character_id on duplicates.
  let mut confirmed_by_voice: HashMap<&str, &CharacterEntry> = HashMap::new();
  for a in &dict.associations {
    if a.status != AssociationStatus::Confirmed {
      continue;
    }
    let Some(&ch) = char_by_id.get(a.character_id.as_str()) else { continue };
    match confirmed_by_voice.get(a.voice_id.as_str()) {
      Some(existing) if existing.id <= ch.id => {}
      _ => {
        confirmed_by_voice.insert(a.voice_id.as_str(), ch);
      }
    }
  }

  let mut out = Vec::with_capacity(profiles.len());
  for p in profiles {
    let Some(emb) = p.embedding.as_deref() else {
      out.push(ProfileMatch {
        speaker_id: p.id,
        voice_id: None,
        cosine: None,
        second_cosine: None,
        margin: None,
        abstain_reason: Some(AbstainReason::NoEmbedding),
        character_id: None,
        character_name: None,
        association_status: None,
        enroll_action: EnrollAction::Skip,
        enroll_reason: EnrollReason::Unmatched,
      });
      continue;
    };
    if p.clean_ms < options.min_clean_ms {
      out.push(ProfileMatch {
        speaker_id: p.id,
        voice_id: None,
        cosine: None,
        second_cosine: None,
        margin: None,
        abstain_reason: Some(AbstainReason::ShortCleanSpeech),
        character_id: None,
        character_name: None,
        association_status: None,
        enroll_action: EnrollAction::Skip,
        enroll_reason: EnrollReason::Unmatched,
      });
      continue;
    }
    if dict.voices.is_empty() {
      out.push(ProfileMatch {
        speaker_id: p.id,
        voice_id: None,
        cosine: None,
        second_cosine: None,
        margin: None,
        abstain_reason: Some(AbstainReason::NoCandidateVoices),
        character_id: None,
        character_name: None,
        association_status: None,
        enroll_action: EnrollAction::Skip,
        enroll_reason: EnrollReason::Unmatched,
      });
      continue;
    }

    let mut scored: Vec<(f64, &str)> =
      dict.voices.iter().map(|v| (cosine(emb, &v.embedding), v.id.as_str())).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));

    let (best_cos, best_vid) = scored[0];
    let second_cosine = scored.get(1).map(|&(c, _)| c);
    let margin = second_cosine.map(|s| best_cos - s);
    let (voice_id, abstain_reason) = if best_cos < options.match_cos {
      (None, Some(AbstainReason::BelowThreshold))
    } else if margin.is_some_and(|m| m < options.match_margin) {
      (None, Some(AbstainReason::AmbiguousMargin))
    } else {
      (Some(best_vid.to_string()), None)
    };

    let (character_id, character_name, association_status) = match voice_id.as_deref() {
      Some(vid) => match confirmed_by_voice.get(vid) {
        Some(ch) => {
          (Some(ch.id.clone()), Some(ch.name.clone()), Some(AssociationStatus::Confirmed))
        }
        None => (None, None, None),
      },
      None => (None, None, None),
    };
    let (enroll_action, enroll_reason) =
      evaluate_enrollment(p, voice_id.as_deref(), Some(best_cos), margin, options);

    out.push(ProfileMatch {
      speaker_id: p.id,
      voice_id,
      cosine: Some(best_cos),
      second_cosine,
      margin,
      abstain_reason,
      character_id,
      character_name,
      association_status,
      enroll_action,
      enroll_reason,
    });
  }
  Ok(out)
}

/// Conservative character-name proposal backed by self-identification evidence.
///
/// Returned alongside [`ProfileMatch`] results without mutating the caller's
/// dictionary or rewriting speaker IDs or transcript text.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ProposedAssociation {
  /// Canonical 0-based speaker ID matching [`SpeakerProfile::id`].
  pub speaker_id: u32,
  /// Matched caller-assigned voice ID (`KnownVoice::id`).
  pub voice_id: String,
  /// Matched caller-assigned character ID (`CharacterEntry::id`).
  pub character_id: String,
  /// Canonical display name for `character_id`.
  pub character_name: String,
  /// Heuristic evidence confidence in `[0.0, 1.0]` (not a calibrated probability).
  pub confidence: f64,
  /// Summary of evidence strength / remaining uncertainty.
  pub uncertainty: &'static str,
  /// References to supporting transcript utterances (e.g. `"self_intro:S1:seg_0"`).
  pub evidence: Vec<String>,
}

const INTRO_EXCLUDED_PREV: &[&str] = &[
  "like",
  "pretend",
  "as",
  "if",
  "called",
  "named",
  "playing",
  "play",
  "say",
  "saying",
  "said",
  "told",
  "asked",
  "not",
  "never",
  "wasn't",
  "isn't",
  "weren't",
  "aren't",
  "be",
  "being",
  "impersonating",
];

fn normalize_name_key(raw: &str) -> String {
  raw
    .split_whitespace()
    .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-'))
    .filter(|w| !w.is_empty())
    .collect::<Vec<_>>()
    .join(" ")
    .to_ascii_lowercase()
}

fn find_intro_matches<'a>(
  text: &str,
  name_to_char: &HashMap<String, &'a CharacterEntry>,
) -> Vec<&'a CharacterEntry> {
  const PREFIXES: &[&str] = &["i'm ", "i am ", "my name is ", "this is "];
  let lower = text.to_ascii_lowercase();
  let mut found = Vec::new();
  let mut search_from = 0usize;

  while search_from < lower.len() {
    let slice = &lower[search_from..];
    let mut best: Option<(usize, usize)> = None;
    for prefix in PREFIXES {
      if let Some(pos) = slice.find(prefix) {
        let abs = search_from + pos;
        let starts_word = abs == 0 || !lower.as_bytes()[abs - 1].is_ascii_alphanumeric();
        if starts_word && best.is_none_or(|(b, _)| abs < b) {
          best = Some((abs, prefix.len()));
        }
      }
    }
    let Some((start, plen)) = best else { break };
    let prev_word = lower[..start]
      .split_whitespace()
      .next_back()
      .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\''))
      .unwrap_or("");
    let after = start + plen;
    if !INTRO_EXCLUDED_PREV.contains(&prev_word) {
      let rest = text[after..].trim_start();
      let candidate_words: Vec<&str> = rest
        .split_whitespace()
        .take(3)
        .take_while(|w| {
          let cleaned = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
          !cleaned.is_empty() && cleaned.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        })
        .collect();
      // Match longest capitalized phrase first (e.g. "First Last Jr" before "First Last").
      for len in (1..=candidate_words.len()).rev() {
        let key = normalize_name_key(&candidate_words[..len].join(" "));
        if let Some(&ch) = name_to_char.get(&key) {
          found.push(ch);
          break;
        }
        // Stop stripping after a phrase terminator inside the candidate word.
        if candidate_words[len - 1].ends_with(['.', ',', '!', '?', ';', ':']) && len == 1 {
          break;
        }
      }
    }
    search_from = after.min(lower.len());
  }
  found
}

/// Proposes voice-to-character associations for matched voices from first-person
/// self-introductions in `utterances`, grounded exclusively in `dict.characters`
/// and their aliases.
///
/// Respects existing `Confirmed` overrides and explicit `Rejected` pairs, leaves
/// conflicting or weak evidence unproposed, and stores no state across calls.
pub fn propose_character_associations(
  utterances: &[crate::Utterance],
  dict: &VoiceDictionary,
  matches: &[ProfileMatch],
) -> Vec<ProposedAssociation> {
  if dict.characters.is_empty() || matches.is_empty() || utterances.is_empty() {
    return Vec::new();
  }

  let mut name_to_char: HashMap<String, &CharacterEntry> = HashMap::new();
  let mut ambiguous_keys: HashSet<String> = HashSet::new();
  for ch in &dict.characters {
    for raw in std::iter::once(ch.name.as_str()).chain(ch.aliases.iter().map(String::as_str)) {
      let key = normalize_name_key(raw);
      if key.is_empty() {
        continue;
      }
      match name_to_char.get(&key) {
        Some(existing) if existing.id != ch.id => {
          ambiguous_keys.insert(key);
        }
        None => {
          name_to_char.insert(key, ch);
        }
        _ => {}
      }
    }
  }
  for key in ambiguous_keys {
    name_to_char.remove(&key);
  }
  if name_to_char.is_empty() {
    return Vec::new();
  }

  let confirmed_voices: HashSet<&str> = dict
    .associations
    .iter()
    .filter(|a| a.status == AssociationStatus::Confirmed)
    .map(|a| a.voice_id.as_str())
    .collect();
  let rejected_pairs: HashSet<(&str, &str)> = dict
    .associations
    .iter()
    .filter(|a| a.status == AssociationStatus::Rejected)
    .map(|a| (a.voice_id.as_str(), a.character_id.as_str()))
    .collect();

  let match_by_speaker: HashMap<u32, &ProfileMatch> =
    matches.iter().map(|m| (m.speaker_id, m)).collect();

  let mut evidence_by_speaker: HashMap<u32, HashMap<&str, (&CharacterEntry, Vec<String>)>> =
    HashMap::new();
  for (seg_idx, u) in utterances.iter().enumerate() {
    let Some(speaker_id) = u.speaker else { continue };
    let Some(m) = match_by_speaker.get(&speaker_id) else { continue };
    let Some(voice_id) = m.voice_id.as_deref() else { continue };
    if confirmed_voices.contains(voice_id) {
      continue;
    }
    for ch in find_intro_matches(&u.text, &name_to_char) {
      let entry = evidence_by_speaker
        .entry(speaker_id)
        .or_default()
        .entry(ch.id.as_str())
        .or_insert_with(|| (ch, Vec::new()));
      entry.1.push(format!("self_intro:S{}:seg_{seg_idx}", speaker_id + 1));
    }
  }

  let mut proposals = Vec::new();
  let mut speaker_ids: Vec<u32> = evidence_by_speaker.keys().copied().collect();
  speaker_ids.sort_unstable();
  for speaker_id in speaker_ids {
    let Some(by_char) = evidence_by_speaker.get(&speaker_id) else { continue };
    // Conflicting self-introductions for one speaker leave the name unknown.
    if by_char.len() != 1 {
      continue;
    }
    let Some((ch, evidence)) = by_char.values().next() else { continue };
    let Some(voice_id) = match_by_speaker.get(&speaker_id).and_then(|m| m.voice_id.as_deref())
    else {
      continue;
    };
    if rejected_pairs.contains(&(voice_id, ch.id.as_str())) {
      continue;
    }
    let (confidence, uncertainty) = if evidence.len() >= 2 {
      (0.95, "corroborated_self_intro")
    } else {
      (0.85, "single_self_intro")
    };
    proposals.push(ProposedAssociation {
      speaker_id,
      voice_id: voice_id.to_string(),
      character_id: ch.id.clone(),
      character_name: ch.name.clone(),
      confidence,
      uncertainty,
      evidence: evidence.clone(),
    });
  }
  proposals
}

#[cfg(test)]
mod tests {
  use super::*;

  fn norm(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    for x in &mut v {
      *x = (*x as f64 / n) as f32;
    }
    v
  }

  fn profile(
    id: u32,
    clean_ms: u64,
    merged_from: usize,
    min_pair_cos: Option<f64>,
    emb: Option<Vec<f32>>,
  ) -> SpeakerProfile {
    SpeakerProfile {
      id,
      speech_ms: clean_ms,
      clean_ms,
      merged_from,
      min_pair_cos,
      embedding: emb,
      members: Vec::new(),
    }
  }

  fn dict_two() -> VoiceDictionary {
    VoiceDictionary {
      embedding_model: "redimnet2-plus".into(),
      embedding_revision: "rev1".into(),
      voices: vec![
        KnownVoice { id: "vA".into(), embedding: norm(vec![1.0, 0.0, 0.0, 0.0]) },
        KnownVoice { id: "vB".into(), embedding: norm(vec![0.0, 1.0, 0.0, 0.0]) },
      ],
      characters: vec![
        CharacterEntry { id: "cA".into(), name: "Alice".into(), aliases: vec!["Al".into()] },
        CharacterEntry { id: "cB".into(), name: "Bob".into(), aliases: Vec::new() },
        // Unassociated guest character allowed.
        CharacterEntry { id: "cG".into(), name: "Guest".into(), aliases: Vec::new() },
      ],
      associations: vec![
        VoiceAssociation {
          voice_id: "vA".into(),
          character_id: "cA".into(),
          status: AssociationStatus::Confirmed,
        },
        VoiceAssociation {
          voice_id: "vB".into(),
          character_id: "cB".into(),
          status: AssociationStatus::Rejected,
        },
      ],
    }
  }

  #[test]
  fn bootstrap_empty_dictionary() {
    let d = VoiceDictionary::default();
    let p = profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0])));
    let out = match_profiles(&[p], "redimnet2-plus", "rev1", &d, &MatchOptions::default()).unwrap();
    assert_eq!(out[0].voice_id, None);
    assert_eq!(out[0].abstain_reason, Some(AbstainReason::NoCandidateVoices));
    assert_eq!(out[0].enroll_action, EnrollAction::Skip);
  }

  #[test]
  fn matches_known_abstains_guest_ambig_null_and_short() {
    let d = dict_two();
    let profiles = [
      profile(0, 5_000, 1, None, Some(norm(vec![0.95, 0.05, 0.3, 0.0]))), // vA + Confirmed Alice
      profile(1, 5_000, 1, None, Some(norm(vec![0.05, 0.95, 0.3, 0.0]))), /* vB + Rejected Bob
                                                                           * -> no name */
      profile(2, 5_000, 1, None, Some(norm(vec![0.0, 0.0, 1.0, 0.0]))), // guest
      profile(3, 5_000, 1, None, Some(norm(vec![0.71, 0.70, 0.0, 0.0]))), // ambiguous tie
      profile(4, 5_000, 1, None, None),                                 // null embedding
      profile(5, 500, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0]))),   // too short
    ];
    let out =
      match_profiles(&profiles, "redimnet2-plus", "rev1", &d, &MatchOptions::default()).unwrap();
    assert_eq!(out[0].voice_id.as_deref(), Some("vA"));
    assert_eq!(out[0].character_id.as_deref(), Some("cA"));
    assert_eq!(out[0].character_name.as_deref(), Some("Alice"));
    assert_eq!(out[0].association_status, Some(AssociationStatus::Confirmed));
    assert_eq!(out[0].enroll_action, EnrollAction::AddObservation);

    assert_eq!(out[1].voice_id.as_deref(), Some("vB"));
    assert_eq!(out[1].character_id, None);
    assert_eq!(out[1].character_name, None);
    assert_eq!(out[1].association_status, None);

    assert_eq!(out[2].voice_id, None);
    assert_eq!(out[2].abstain_reason, Some(AbstainReason::BelowThreshold));
    assert_eq!(out[2].enroll_action, EnrollAction::Skip);

    assert_eq!(out[3].voice_id, None);
    assert_eq!(out[3].abstain_reason, Some(AbstainReason::AmbiguousMargin));
    assert!(out[3].second_cosine.is_some() && out[3].margin.unwrap() < 0.08);

    assert_eq!(out[4].abstain_reason, Some(AbstainReason::NoEmbedding));
    assert_eq!(out[5].abstain_reason, Some(AbstainReason::ShortCleanSpeech));
  }

  #[test]
  fn enrollment_blocks_low_purity_short_and_merged_when_disabled() {
    let d = dict_two();
    let opts = MatchOptions { allow_merged: false, ..Default::default() };
    let profiles = [
      profile(0, 5_000, 2, Some(0.80), Some(norm(vec![1.0, 0.0, 0.0, 0.0]))),
      profile(1, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0]))),
      profile(2, 2_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0]))),
      profile(3, 5_000, 1, None, Some(norm(vec![0.58, 0.0, 0.81, 0.0]))), /* matches >=0.50,
                                                                           * <0.65 enroll */
    ];
    let out = match_profiles(&profiles, "redimnet2-plus", "rev1", &d, &opts).unwrap();
    assert_eq!(out[0].enroll_reason, EnrollReason::MergedCluster);
    assert_eq!(out[1].enroll_reason, EnrollReason::Eligible);
    assert_eq!(out[2].enroll_reason, EnrollReason::ShortCleanSpeech);
    assert_eq!(out[3].voice_id.as_deref(), Some("vA"));
    assert_eq!(out[3].enroll_reason, EnrollReason::LowMatchCos);

    let low_pair = profile(0, 5_000, 2, Some(0.35), Some(norm(vec![1.0, 0.0, 0.0, 0.0])));
    let out2 =
      match_profiles(&[low_pair], "redimnet2-plus", "rev1", &d, &MatchOptions::default()).unwrap();
    assert_eq!(out2[0].enroll_reason, EnrollReason::LowMinPairCos);
  }

  #[test]
  fn validation_rejects_bad_pins_vectors_dupes_and_dangling() {
    let p = profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0])));
    let d = dict_two();
    assert!(
      match_profiles(
        std::slice::from_ref(&p),
        "redimnet2-plus",
        "wrong-rev",
        &d,
        &MatchOptions::default(),
      )
      .is_err()
    );

    let mut dup = dict_two();
    dup.voices.push(KnownVoice { id: "vA".into(), embedding: norm(vec![0.0, 0.0, 1.0, 0.0]) });
    assert!(dup.validate("redimnet2-plus", "rev1").is_err());

    let mut dangling = dict_two();
    dangling.associations.push(VoiceAssociation {
      voice_id: "vMissing".into(),
      character_id: "cA".into(),
      status: AssociationStatus::Confirmed,
    });
    assert!(dangling.validate("redimnet2-plus", "rev1").is_err());

    let mut unnorm = dict_two();
    unnorm.voices[0].embedding = vec![2.0, 0.0, 0.0, 0.0];
    assert!(unnorm.validate("redimnet2-plus", "rev1").is_err());

    let mut dim_bad = dict_two();
    dim_bad.voices[0].embedding = vec![1.0, 0.0];
    assert!(dim_bad.validate("redimnet2-plus", "rev1").is_err());

    let mut nan_p = p;
    nan_p.embedding = Some(vec![f32::NAN, 0.0, 0.0, 0.0]);
    assert!(
      match_profiles(&[nan_p], "redimnet2-plus", "rev1", &d, &MatchOptions::default()).is_err()
    );
  }

  #[test]
  fn permutation_invariant_and_repeat_deterministic() {
    let mut d1 = dict_two();
    let mut d2 = dict_two();
    d2.voices.reverse();
    d2.characters.reverse();
    d2.associations.reverse();
    let profiles = [
      profile(0, 5_000, 1, None, Some(norm(vec![0.8, 0.6, 0.0, 0.0]))),
      profile(1, 5_000, 1, None, Some(norm(vec![0.707, 0.707, 0.0, 0.0]))),
    ];
    let o1 =
      match_profiles(&profiles, "redimnet2-plus", "rev1", &d1, &MatchOptions::default()).unwrap();
    let o2 =
      match_profiles(&profiles, "redimnet2-plus", "rev1", &d2, &MatchOptions::default()).unwrap();
    let o3 =
      match_profiles(&profiles, "redimnet2-plus", "rev1", &d1, &MatchOptions::default()).unwrap();
    assert_eq!(o1, o2);
    assert_eq!(o1, o3);
    d1.associations.push(VoiceAssociation {
      voice_id: "vA".into(),
      character_id: "cB".into(),
      status: AssociationStatus::Proposed,
    });
    let o4 =
      match_profiles(&profiles, "redimnet2-plus", "rev1", &d1, &MatchOptions::default()).unwrap();
    assert_eq!(o4[0].character_id.as_deref(), Some("cA"));
  }

  #[test]
  fn propose_character_associations_handles_aliases_address_conflicts_and_overrides() {
    use crate::Utterance;

    let mut dict = VoiceDictionary {
      embedding_model: "redimnet2-plus".into(),
      embedding_revision: "rev1".into(),
      voices: vec![
        KnownVoice { id: "v1".into(), embedding: norm(vec![1.0, 0.0, 0.0, 0.0]) },
        KnownVoice { id: "v2".into(), embedding: norm(vec![0.0, 1.0, 0.0, 0.0]) },
      ],
      characters: vec![
        CharacterEntry {
          id: "c1".into(),
          name: "Michael Kosta".into(),
          aliases: vec!["Michael Costa".into()],
        },
        CharacterEntry { id: "c2".into(), name: "Desi Lydic".into(), aliases: vec![] },
      ],
      associations: vec![],
    };
    let profiles = [
      profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0]))),
      profile(1, 5_000, 1, None, Some(norm(vec![0.0, 1.0, 0.0, 0.0]))),
      profile(2, 5_000, 1, None, Some(norm(vec![0.0, 0.0, 1.0, 0.0]))),
    ];
    let matches =
      match_profiles(&profiles, "redimnet2-plus", "rev1", &dict, &MatchOptions::default()).unwrap();

    // 1. Alias match + direct address ignored + unmatched guest ignored + corroborated confidence.
    let utts = vec![
      Utterance {
        speaker: Some(0),
        start_ms: 0,
        end_ms: 2000,
        text: "I'm Michael Costa.".into(),
        tokens: 0..0,
      },
      Utterance {
        speaker: Some(0),
        start_ms: 2000,
        end_ms: 4000,
        text: "Welcome, Desi Lydic! My name is Michael Kosta.".into(),
        tokens: 0..0,
      },
      Utterance {
        speaker: Some(1),
        start_ms: 4000,
        end_ms: 6000,
        text: "Pretend I'm Michael Kosta, like I'm Desi Lydic.".into(),
        tokens: 0..0,
      },
      Utterance {
        speaker: Some(2),
        start_ms: 6000,
        end_ms: 8000,
        text: "I'm Desi Lydic.".into(),
        tokens: 0..0,
      },
    ];
    let props = propose_character_associations(&utts, &dict, &matches);
    assert_eq!(props.len(), 1);
    assert_eq!(props[0].speaker_id, 0);
    assert_eq!(props[0].voice_id, "v1");
    assert_eq!(props[0].character_id, "c1");
    assert_eq!(props[0].character_name, "Michael Kosta");
    assert_eq!(props[0].confidence, 0.95);
    assert_eq!(props[0].uncertainty, "corroborated_self_intro");
    assert_eq!(props[0].evidence, vec!["self_intro:S1:seg_0", "self_intro:S1:seg_1"]);

    // 2. Conflicting self-introductions for the same speaker leave the name unknown.
    let conflict = vec![
      Utterance {
        speaker: Some(0),
        start_ms: 0,
        end_ms: 1000,
        text: "I'm Michael Kosta.".into(),
        tokens: 0..0,
      },
      Utterance {
        speaker: Some(0),
        start_ms: 1000,
        end_ms: 2000,
        text: "I'm Desi Lydic.".into(),
        tokens: 0..0,
      },
    ];
    assert!(propose_character_associations(&conflict, &dict, &matches).is_empty());

    // 3. Explicit rejection suppresses re-proposal.
    dict.associations.push(VoiceAssociation {
      voice_id: "v1".into(),
      character_id: "c1".into(),
      status: AssociationStatus::Rejected,
    });
    assert!(propose_character_associations(&utts, &dict, &matches).is_empty());

    // 4. Confirmed override on v1 suppresses any competing character proposal.
    dict.associations = vec![VoiceAssociation {
      voice_id: "v1".into(),
      character_id: "c2".into(),
      status: AssociationStatus::Confirmed,
    }];
    assert!(propose_character_associations(&utts, &dict, &matches).is_empty());
  }
}
