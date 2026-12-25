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
use crate::redimnet::{SpeakerProfile, UnitVec};

/// Catalog model and pinned commit revision identifying an embedding space.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingPin<'a> {
  /// Catalog name of the embedding model (e.g. `"redimnet2-plus"`).
  pub model: &'a str,
  /// Full pinned repository revision commit of the embedding model.
  pub revision: &'a str,
}

impl<'a> EmbeddingPin<'a> {
  /// Creates an embedding pin for `model` at commit `revision`.
  pub const fn new(model: &'a str, revision: &'a str) -> Self {
    Self { model, revision }
  }
}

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
      Self::ShortCleanSpeech => "short_clean_speech",
      Self::MergedCluster => "merged_cluster",
      Self::LowMinPairCos => "low_min_pair_cos",
      Self::LowMatchCos => "low_match_cos",
      Self::LowMargin => "low_margin",
    }
  }
}

/// Exhaustive match or abstain outcome for one [`SpeakerProfile`].
///
/// Any `cosine` field is a raw similarity measurement, not a calibrated probability.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum MatchOutcome {
  /// The speaker profile matched a known voice above threshold and margin.
  Matched {
    /// Matched caller-assigned voice ID.
    voice_id: String,
    /// Highest cosine similarity against the dictionary's voices.
    cosine: f64,
    /// Second-highest cosine similarity against the dictionary's voices, when at least two exist.
    second_cosine: Option<f64>,
    /// `cosine - second_cosine`, when at least two voices exist.
    margin: Option<f64>,
    /// Resolved character ID from a confirmed association, if any.
    character_id: Option<String>,
    /// Resolved character display name, matching `character_id`.
    character_name: Option<String>,
    /// Status of the resolved association (`Confirmed` when `character_id` is `Some`).
    association_status: Option<AssociationStatus>,
  },
  /// No known voice was assigned.
  Abstained {
    /// Reason matching abstained.
    reason: AbstainReason,
    /// Highest cosine similarity against the dictionary's voices, when scored.
    cosine: Option<f64>,
    /// Second-highest cosine similarity against the dictionary's voices, when at least two exist.
    second_cosine: Option<f64>,
    /// `cosine - second_cosine`, when at least two voices exist.
    margin: Option<f64>,
  },
}

/// Matching decision and separate enrollment proposal for one [`SpeakerProfile`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileMatch {
  /// Canonical 0-based speaker ID matching [`SpeakerProfile::id`].
  pub speaker_id: u32,
  /// Exhaustive match or abstain outcome for this speaker profile.
  pub outcome: MatchOutcome,
  /// Whether this observation is safe to propose for updating the matched voice.
  pub enroll_action: EnrollAction,
  /// Reason supporting `enroll_action`.
  pub enroll_reason: EnrollReason,
}

impl ProfileMatch {
  fn abstained(
    speaker_id: u32,
    reason: AbstainReason,
    cosine: Option<f64>,
    second_cosine: Option<f64>,
    margin: Option<f64>,
  ) -> Self {
    Self {
      speaker_id,
      outcome: MatchOutcome::Abstained { reason, cosine, second_cosine, margin },
      enroll_action: EnrollAction::Skip,
      enroll_reason: EnrollReason::Unmatched,
    }
  }
}

/// A [`VoiceDictionary`] validated once against an [`EmbeddingPin`].
///
/// Guarantees a compatible pin, unique non-empty IDs, non-dangling associations, and finite
/// L2-normalized voice embeddings sharing a single dimension.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ValidatedDictionary {
  dim: Option<usize>,
  voices: Vec<(String, UnitVec)>,
  confirmed_by_voice: HashMap<String, (String, String)>,
}

fn validate_unit_dim(
  vec: &[f32],
  expected_dim: &mut Option<usize>,
  label: &str,
) -> Result<UnitVec> {
  let unit = UnitVec::from_normalized(vec, label)?;
  match *expected_dim {
    Some(dim) if unit.len() != dim => {
      bail!("{label}: embedding dimension {} does not match expected {dim}", unit.len());
    }
    None => *expected_dim = Some(unit.len()),
    _ => {}
  }
  Ok(unit)
}

impl ValidatedDictionary {
  /// Validates `dict` against `pin` with no fixed embedding dimension beyond consistency across
  /// voices.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Model`](crate::Error::Model) if the pin disagrees, an ID is empty or
  /// duplicated, an association dangles, or a vector is empty, non-finite, mismatched in dimension,
  /// or not L2-normalized.
  pub fn new(dict: &VoiceDictionary, pin: EmbeddingPin<'_>) -> Result<Self> {
    Self::build(dict, pin, None)
  }

  /// Validates `dict` against `pin`, requiring every voice embedding to have dimension
  /// `expected_dim`.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Model`](crate::Error::Model) if the pin disagrees, an ID is empty or
  /// duplicated, an association dangles, or a vector is empty, non-finite, not of dimension
  /// `expected_dim`, or not L2-normalized.
  pub fn new_with_dim(
    dict: &VoiceDictionary,
    pin: EmbeddingPin<'_>,
    expected_dim: usize,
  ) -> Result<Self> {
    Self::build(dict, pin, Some(expected_dim))
  }

  fn build(
    dict: &VoiceDictionary,
    pin: EmbeddingPin<'_>,
    expected_dim: Option<usize>,
  ) -> Result<Self> {
    if !dict.voices.is_empty() {
      if dict.embedding_model.is_empty() || dict.embedding_revision.is_empty() {
        bail!("voice dictionary with voices requires embedding_model and embedding_revision");
      }
      if dict.embedding_model != pin.model || dict.embedding_revision != pin.revision {
        bail!(
          "incompatible embedding pin: dictionary has {}@{}, expected {}@{}",
          dict.embedding_model,
          dict.embedding_revision,
          pin.model,
          pin.revision
        );
      }
    } else if (!dict.embedding_model.is_empty() && dict.embedding_model != pin.model)
      || (!dict.embedding_revision.is_empty() && dict.embedding_revision != pin.revision)
    {
      bail!(
        "incompatible embedding pin: dictionary has {}@{}, expected {}@{}",
        dict.embedding_model,
        dict.embedding_revision,
        pin.model,
        pin.revision
      );
    }

    let mut voice_ids = HashSet::with_capacity(dict.voices.len());
    let mut dim = expected_dim;
    let mut voices = Vec::with_capacity(dict.voices.len());
    for v in &dict.voices {
      if v.id.trim().is_empty() {
        bail!("voice dictionary contains an empty voice id");
      }
      if !voice_ids.insert(v.id.as_str()) {
        bail!("duplicate voice id {:?}", v.id);
      }
      let unit = validate_unit_dim(&v.embedding, &mut dim, &format!("voice {:?}", v.id))?;
      voices.push((v.id.clone(), unit));
    }

    let mut char_ids = HashSet::with_capacity(dict.characters.len());
    let mut char_by_id: HashMap<&str, &CharacterEntry> =
      HashMap::with_capacity(dict.characters.len());
    for c in &dict.characters {
      if c.id.trim().is_empty() {
        bail!("voice dictionary contains an empty character id");
      }
      if c.name.trim().is_empty() {
        bail!("character {:?} has an empty name", c.id);
      }
      if !char_ids.insert(c.id.as_str()) {
        bail!("duplicate character id {:?}", c.id);
      }
      char_by_id.insert(c.id.as_str(), c);
    }

    let mut assoc_pairs = HashSet::with_capacity(dict.associations.len());
    let mut confirmed_by_voice: HashMap<String, (String, String)> = HashMap::new();
    for a in &dict.associations {
      if !voice_ids.contains(a.voice_id.as_str()) {
        bail!("association references unknown voice id {:?}", a.voice_id);
      }
      let Some(&ch) = char_by_id.get(a.character_id.as_str()) else {
        bail!("association references unknown character id {:?}", a.character_id);
      };
      if !assoc_pairs.insert((a.voice_id.as_str(), a.character_id.as_str())) {
        bail!(
          "duplicate association between voice {:?} and character {:?}",
          a.voice_id,
          a.character_id
        );
      }
      if a.status == AssociationStatus::Confirmed {
        match confirmed_by_voice.get(a.voice_id.as_str()) {
          Some((existing_id, _)) if existing_id.as_str() <= ch.id.as_str() => {}
          _ => {
            confirmed_by_voice.insert(a.voice_id.clone(), (ch.id.clone(), ch.name.clone()));
          }
        }
      }
    }

    Ok(Self { dim, voices, confirmed_by_voice })
  }

  /// Matches episode `profiles` against this pre-validated dictionary without re-validating it.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Model`](crate::Error::Model) if any non-null profile embedding is empty,
  /// non-finite, not L2-normalized, or mismatched in dimension.
  pub fn match_profiles(
    &self,
    profiles: &[SpeakerProfile],
    options: &MatchOptions,
  ) -> Result<Vec<ProfileMatch>> {
    let mut dim = self.dim;
    let mut profile_embs: Vec<Option<UnitVec>> = Vec::with_capacity(profiles.len());
    for p in profiles {
      let unit = match p.embedding.as_deref() {
        Some(emb) => Some(validate_unit_dim(emb, &mut dim, &format!("speaker S{}", p.id + 1))?),
        None => None,
      };
      profile_embs.push(unit);
    }

    let mut out = Vec::with_capacity(profiles.len());
    for (p, emb) in profiles.iter().zip(&profile_embs) {
      let Some(emb) = emb.as_ref() else {
        out.push(ProfileMatch::abstained(p.id, AbstainReason::NoEmbedding, None, None, None));
        continue;
      };
      if p.clean_ms < options.min_clean_ms {
        out.push(ProfileMatch::abstained(p.id, AbstainReason::ShortCleanSpeech, None, None, None));
        continue;
      }
      if self.voices.is_empty() {
        out.push(ProfileMatch::abstained(p.id, AbstainReason::NoCandidateVoices, None, None, None));
        continue;
      }

      let mut scored: Vec<(f64, &str)> =
        self.voices.iter().map(|(id, v)| (emb.cosine(v), id.as_str())).collect();
      scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));

      let (best_cos, best_vid) = scored[0];
      let second_cosine = scored.get(1).map(|&(c, _)| c);
      let margin = second_cosine.map(|s| best_cos - s);
      if best_cos < options.match_cos {
        out.push(ProfileMatch::abstained(
          p.id,
          AbstainReason::BelowThreshold,
          Some(best_cos),
          second_cosine,
          margin,
        ));
        continue;
      }
      if margin.is_some_and(|m| m < options.match_margin) {
        out.push(ProfileMatch::abstained(
          p.id,
          AbstainReason::AmbiguousMargin,
          Some(best_cos),
          second_cosine,
          margin,
        ));
        continue;
      }

      let (character_id, character_name, association_status) =
        match self.confirmed_by_voice.get(best_vid) {
          Some((cid, cname)) => {
            (Some(cid.clone()), Some(cname.clone()), Some(AssociationStatus::Confirmed))
          }
          None => (None, None, None),
        };
      let (enroll_action, enroll_reason) = evaluate_enrollment(p, best_cos, margin, options);

      out.push(ProfileMatch {
        speaker_id: p.id,
        outcome: MatchOutcome::Matched {
          voice_id: best_vid.to_string(),
          cosine: best_cos,
          second_cosine,
          margin,
          character_id,
          character_name,
          association_status,
        },
        enroll_action,
        enroll_reason,
      });
    }
    Ok(out)
  }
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
    ValidatedDictionary::new(self, EmbeddingPin::new(expected_model, expected_revision)).map(|_| ())
  }
}

fn evaluate_enrollment(
  profile: &SpeakerProfile,
  best_cos: f64,
  margin: Option<f64>,
  options: &MatchOptions,
) -> (EnrollAction, EnrollReason) {
  if profile.embedding.is_none() {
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
  if best_cos < options.enroll_min_cos {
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
///   AssociationStatus, CharacterEntry, KnownVoice, MatchOptions, MatchOutcome, SpeakerProfile,
///   VoiceAssociation, VoiceDictionary, match_profiles,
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
/// assert!(matches!(&out[0].outcome, MatchOutcome::Matched { voice_id, .. } if voice_id == "v1"));
/// # Ok::<(), wavo::Error>(())
/// ```
pub fn match_profiles(
  profiles: &[SpeakerProfile],
  embedding_model: &str,
  embedding_revision: &str,
  dict: &VoiceDictionary,
  options: &MatchOptions,
) -> Result<Vec<ProfileMatch>> {
  let validated =
    ValidatedDictionary::new(dict, EmbeddingPin::new(embedding_model, embedding_revision))?;
  validated.match_profiles(profiles, options)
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
    assert!(matches!(
      out[0].outcome,
      MatchOutcome::Abstained { reason: AbstainReason::NoCandidateVoices, .. }
    ));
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
    assert!(matches!(
      &out[0].outcome,
      MatchOutcome::Matched {
        voice_id,
        character_id: Some(cid),
        character_name: Some(cname),
        association_status: Some(AssociationStatus::Confirmed),
        ..
      } if voice_id == "vA" && cid == "cA" && cname == "Alice"
    ));
    assert_eq!(out[0].enroll_action, EnrollAction::AddObservation);

    assert!(matches!(
      &out[1].outcome,
      MatchOutcome::Matched {
        voice_id,
        character_id: None,
        character_name: None,
        association_status: None,
        ..
      } if voice_id == "vB"
    ));

    assert!(matches!(
      out[2].outcome,
      MatchOutcome::Abstained { reason: AbstainReason::BelowThreshold, .. }
    ));
    assert_eq!(out[2].enroll_action, EnrollAction::Skip);

    match &out[3].outcome {
      MatchOutcome::Abstained { reason, second_cosine, margin, .. } => {
        assert_eq!(*reason, AbstainReason::AmbiguousMargin);
        assert!(second_cosine.is_some() && margin.unwrap() < 0.08);
      }
      other => panic!("expected abstained, got {other:?}"),
    }

    assert!(matches!(
      out[4].outcome,
      MatchOutcome::Abstained { reason: AbstainReason::NoEmbedding, .. }
    ));
    assert!(matches!(
      out[5].outcome,
      MatchOutcome::Abstained { reason: AbstainReason::ShortCleanSpeech, .. }
    ));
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
    assert!(matches!(&out[3].outcome, MatchOutcome::Matched { voice_id, .. } if voice_id == "vA"));
    assert_eq!(out[3].enroll_reason, EnrollReason::LowMatchCos);

    let low_pair = profile(0, 5_000, 2, Some(0.35), Some(norm(vec![1.0, 0.0, 0.0, 0.0])));
    let out2 =
      match_profiles(&[low_pair], "redimnet2-plus", "rev1", &d, &MatchOptions::default()).unwrap();
    assert_eq!(out2[0].enroll_reason, EnrollReason::LowMinPairCos);
  }

  #[test]
  fn short_clean_speech_wire_label_matches_abstain_reason() {
    assert_eq!(EnrollReason::ShortCleanSpeech.as_str(), "short_clean_speech");
    assert_eq!(EnrollReason::ShortCleanSpeech.as_str(), AbstainReason::ShortCleanSpeech.as_str());
  }

  #[test]
  fn validated_dictionary_enforces_expected_dim_and_reuses_pin() {
    let d = dict_two();
    let pin = EmbeddingPin::new("redimnet2-plus", "rev1");
    assert!(ValidatedDictionary::new_with_dim(&d, pin, 192).is_err());
    let validated = ValidatedDictionary::new_with_dim(&d, pin, 4).unwrap();
    let bad_profile = profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0])));
    assert!(validated.match_profiles(&[bad_profile], &MatchOptions::default()).is_err());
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
    assert!(matches!(
      &o4[0].outcome,
      MatchOutcome::Matched { character_id: Some(cid), .. } if cid == "cA"
    ));
  }
}
