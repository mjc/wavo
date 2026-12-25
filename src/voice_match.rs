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
  proposals: ProposalIndex,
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

    let proposals = ProposalIndex::new(&dict.characters, &dict.associations);
    Ok(Self { dim, voices, confirmed_by_voice, proposals })
  }

  /// Proposes voice-to-character associations for matched voices from first-person
  /// self-introductions in `utterances`, using this pre-validated dictionary without re-validating
  /// it.
  ///
  /// Matches [`propose_character_associations`] exactly without mutating this dictionary or
  /// storing state across calls.
  pub fn propose_character_associations(
    &self,
    utterances: &[crate::Utterance],
    matches: &[ProfileMatch],
  ) -> Vec<ProposedAssociation> {
    self.proposals.propose(utterances, matches)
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

/// Conservative character-name proposal backed by self-identification evidence.
///
/// Returned alongside [`ProfileMatch`] results without mutating the caller's dictionary or
/// rewriting recording-local speaker IDs or transcript text.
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
  /// Summary of evidence strength and remaining uncertainty (`"single_self_intro"` or
  /// `"corroborated_self_intro"`).
  pub uncertainty: &'static str,
  /// References to supporting transcript utterances (e.g. `"self_intro:S1:seg_0"`).
  pub evidence: Vec<String>,
}

/// Words inside the same clause before an intro prefix that mark hypothetical, negated, or
/// reported contexts rather than a direct self-introduction.
const INTRO_EXCLUDED_CLAUSE: &[&str] = &[
  "like",
  "pretend",
  "pretending",
  "imagine",
  "suppose",
  "assume",
  "assuming",
  "as",
  "if",
  "unless",
  "whether",
  "when",
  "whenever",
  "called",
  "named",
  "play",
  "playing",
  "played",
  "act",
  "acting",
  "role",
  "character",
  "impersonate",
  "impersonating",
  "impression",
  "say",
  "says",
  "saying",
  "said",
  "tell",
  "tells",
  "told",
  "telling",
  "ask",
  "asks",
  "asked",
  "asking",
  "reply",
  "replies",
  "replied",
  "whisper",
  "whispered",
  "shout",
  "shouted",
  "yell",
  "yelled",
  "joke",
  "joked",
  "quote",
  "quoted",
  "hear",
  "hears",
  "heard",
  "read",
  "reads",
  "write",
  "writes",
  "wrote",
  "written",
  "think",
  "thinks",
  "thought",
  "guess",
  "wonder",
  "doubt",
  "maybe",
  "perhaps",
  "probably",
  "wish",
  "not",
  "never",
  "wasn't",
  "isn't",
  "weren't",
  "aren't",
  "ain't",
  "don't",
  "doesn't",
  "didn't",
  "can't",
  "couldn't",
  "wouldn't",
  "shouldn't",
  "won't",
  "might",
  "could",
  "would",
  "should",
  "be",
  "being",
];

/// Reporting words ending the previous clause right before `,` or `:` that introduce unquoted
/// reported speech (e.g. `He said, I'm Bob.` or `She was like, I'm Bob.`).
const INTRO_EXCLUDED_REPORTING_PREV: &[&str] = &[
  "say",
  "says",
  "said",
  "saying",
  "ask",
  "asks",
  "asked",
  "asking",
  "reply",
  "replies",
  "replied",
  "whisper",
  "whispered",
  "shout",
  "shouted",
  "yell",
  "yelled",
  "joke",
  "joked",
  "quote",
  "quoted",
  "read",
  "reads",
  "write",
  "writes",
  "wrote",
  "written",
  "goes",
  "went",
  "like",
];

/// Capitalized sentence-starting words that stop name capture when punctuation is omitted.
const CANDIDATE_STOP_WORDS: &[&str] = &[
  "i", "i'm", "i've", "i'll", "i'd", "we", "we're", "you", "you're", "he", "she", "they", "it",
  "it's", "my", "our", "your", "here", "there", "welcome", "thanks", "thank", "yes", "no", "well",
  "so", "and", "but", "or", "today", "tonight", "now", "this", "that", "please", "sorry", "just",
  "let", "let's", "how", "what", "where", "when", "why", "who",
];

/// Question-clause starters allowed after a comma following a self-introduction (e.g.
/// `"I'm Alice, how are you?"`).
const QUESTION_CLAUSE_STARTERS: &[&str] = &[
  "how", "what", "what's", "where", "where's", "who", "who's", "when", "why", "can", "could",
  "would", "will",
];

const TITLE_ABBREVS: &[&str] = &["dr.", "mr.", "mrs.", "ms.", "prof.", "st."];

#[derive(Debug, Clone)]
struct CharRef {
  id: String,
  name: String,
}

#[derive(Debug, Clone)]
struct ProposalIndex {
  characters: Vec<CharRef>,
  name_to_char: HashMap<String, usize>,
  max_name_words: usize,
  confirmed_voices: HashSet<String>,
  rejected_pairs: HashSet<(String, String)>,
}

fn normalize_name_key(raw: &str) -> String {
  raw
    .split_whitespace()
    .map(|w| {
      w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}' && c != '-')
        .replace('\u{2019}', "'")
    })
    .filter(|w| !w.is_empty())
    .collect::<Vec<_>>()
    .join(" ")
    .to_lowercase()
}

fn is_title_abbrev(word: &str) -> bool {
  let lower = word.to_ascii_lowercase();
  if TITLE_ABBREVS.contains(&lower.as_str()) {
    return true;
  }
  let mut chars = word.chars();
  matches!((chars.next(), chars.next(), chars.next()), (Some(c), Some('.'), None) if c.is_uppercase())
}

fn is_clause_delim(c: char) -> bool {
  matches!(
    c,
    '.' | '!' | '?' | ';' | ',' | ':' | '\n' | '—' | '–' | '(' | ')' | '"' | '“' | '”' | '«' | '»'
  )
}

fn is_quoted_context(text: &str, pos: usize) -> bool {
  let mut straight_double = false;
  let mut curly_double_depth = 0usize;
  let mut single_depth = 0usize;
  let mut prev: Option<char> = None;
  let mut iter = text[..pos].chars().peekable();
  while let Some(c) = iter.next() {
    let next = iter.peek().copied();
    let prev_alnum = prev.is_some_and(char::is_alphanumeric);
    let next_alnum = next.is_some_and(char::is_alphanumeric);
    match c {
      '"' => straight_double = !straight_double,
      '“' | '«' => curly_double_depth += 1,
      '”' | '»' => curly_double_depth = curly_double_depth.saturating_sub(1),
      '‘' if !prev_alnum => single_depth += 1,
      '’' if single_depth > 0 && !next_alnum => single_depth -= 1,
      '\'' => {
        if prev_alnum && next_alnum {
          // Contraction or possessive apostrophe (e.g. `I'm`, `don't`, `Bob's`).
        } else if single_depth > 0 && !next_alnum {
          single_depth -= 1;
        } else if !prev_alnum && next.is_some_and(|n| !n.is_whitespace()) {
          single_depth += 1;
        }
      }
      _ => {}
    }
    prev = Some(c);
  }
  if straight_double || curly_double_depth > 0 {
    return true;
  }
  if single_depth > 0 {
    // Require either an immediate opening single quote or a closing single quote later in the
    // utterance so colloquial elisions like `'em` do not suppress later self-introductions.
    let immediate = text[..pos].trim_end().ends_with(['\'', '‘']);
    let has_close = text[pos..].char_indices().any(|(i, c)| {
      if c != '\'' && c != '’' {
        return false;
      }
      let next_c = text[pos + i + c.len_utf8()..].chars().next();
      !next_c.is_some_and(char::is_alphanumeric)
    });
    return immediate || has_close;
  }
  false
}

fn is_excluded_before(lower: &str, start: usize) -> bool {
  let prefix = &lower[..start];
  let (clause_delim, clause) = match prefix.rfind(is_clause_delim) {
    Some(idx) => {
      let ch = prefix[idx..].chars().next();
      (ch, &prefix[idx + ch.map_or(0, char::len_utf8)..])
    }
    None => (None, prefix),
  };

  for raw in clause.split_whitespace() {
    let word = raw.trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'');
    if INTRO_EXCLUDED_CLAUSE.contains(&word) {
      return true;
    }
  }

  if matches!(clause_delim, Some(',' | ':')) {
    let delim_idx = prefix.rfind(is_clause_delim).unwrap_or(0);
    if let Some(prev_raw) = prefix[..delim_idx].split_whitespace().next_back() {
      let prev_word = prev_raw.trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'');
      if INTRO_EXCLUDED_REPORTING_PREV.contains(&prev_word) {
        return true;
      }
    }
  }
  false
}

fn is_question_context(text: &str, after_match: usize) -> bool {
  let tail = &text[after_match..];
  let mut comma_offset: Option<usize> = None;
  let mut chars = tail.char_indices().peekable();
  while let Some((idx, c)) = chars.next() {
    match c {
      ',' | ';' | '—' | '–' if comma_offset.is_none() => {
        comma_offset = Some(idx + c.len_utf8())
      }
      '!' | '\n' => return false,
      '.' => {
        let next = chars.peek().map(|&(_, n)| n);
        if next.is_none() || next.is_some_and(char::is_whitespace) {
          return false;
        }
      }
      '?' => {
        let Some(after_comma) = comma_offset else {
          return true;
        };
        let first_word = tail[after_comma..idx]
          .split_whitespace()
          .next()
          .map(|w| {
            w.trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '\'' && ch != '\u{2019}')
              .replace('\u{2019}', "'")
              .to_ascii_lowercase()
          })
          .unwrap_or_default();
        return !QUESTION_CLAUSE_STARTERS.contains(&first_word.as_str());
      }
      _ => {}
    }
  }
  false
}

fn extract_candidate(text: &str, after_prefix: usize, max_words: usize) -> Option<(String, usize)> {
  let rest = text[after_prefix..].trim_start();
  let rest_start = text.len() - rest.len();
  let mut words = Vec::new();
  let mut end_byte = rest_start;
  let mut offset_in_rest = 0usize;

  for (idx, chunk) in rest.split_inclusive(|c: char| c.is_whitespace()).enumerate() {
    if idx >= max_words {
      break;
    }
    let chunk_offset = offset_in_rest;
    offset_in_rest += chunk.len();
    let core = chunk.trim_end();
    if core.is_empty() {
      break;
    }

    let mut term_at: Option<usize> = None;
    let mut stop_after = false;
    for (ci, c) in core.char_indices() {
      if matches!(c, ',' | ';' | ':' | '!' | '?' | '"' | '”' | '»' | '—' | '–' | ')' | '\n')
      {
        term_at = Some(ci);
        stop_after = true;
        break;
      }
      if c == '.' {
        let candidate_so_far = &core[..ci + 1];
        let rest_after_dot = &core[ci + 1..];
        let at_word_end = rest_after_dot.is_empty()
          || rest_after_dot.starts_with(['"', '”', '»', '\'', '’', ')', '.']);
        if at_word_end && is_title_abbrev(candidate_so_far) {
          continue;
        }
        term_at = Some(ci);
        stop_after = true;
        break;
      }
    }

    let piece = term_at.map_or(core, |i| &core[..i]).trim_end_matches(['\'', '’']);
    let cleaned = piece
      .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}' && c != '-')
      .replace('\u{2019}', "'");
    if cleaned.is_empty() || !cleaned.chars().next().is_some_and(char::is_uppercase) {
      break;
    }
    let lower_word = cleaned.to_lowercase();
    if !words.is_empty() && CANDIDATE_STOP_WORDS.contains(&lower_word.as_str()) {
      break;
    }

    words.push(lower_word);
    end_byte = rest_start + chunk_offset + piece.len();
    if stop_after {
      break;
    }
  }

  if words.is_empty() { None } else { Some((words.join(" "), end_byte)) }
}

impl ProposalIndex {
  fn new(characters: &[CharacterEntry], associations: &[VoiceAssociation]) -> Self {
    let mut chars = Vec::with_capacity(characters.len());
    let mut name_to_char: HashMap<String, usize> = HashMap::new();
    let mut ambiguous_keys: HashSet<String> = HashSet::new();

    for ch in characters {
      if ch.id.trim().is_empty() || ch.name.trim().is_empty() {
        continue;
      }
      let idx = chars.len();
      chars.push(CharRef { id: ch.id.clone(), name: ch.name.clone() });
      for raw in std::iter::once(ch.name.as_str()).chain(ch.aliases.iter().map(String::as_str)) {
        let key = normalize_name_key(raw);
        if key.is_empty() {
          continue;
        }
        match name_to_char.get(&key) {
          Some(&existing_idx) if chars[existing_idx].id != ch.id => {
            ambiguous_keys.insert(key);
          }
          None => {
            name_to_char.insert(key, idx);
          }
          _ => {}
        }
      }
    }
    for key in ambiguous_keys {
      name_to_char.remove(&key);
    }
    let max_name_words = name_to_char.keys().map(|k| k.split(' ').count()).max().unwrap_or(0);

    let confirmed_voices = associations
      .iter()
      .filter(|a| a.status == AssociationStatus::Confirmed)
      .map(|a| a.voice_id.clone())
      .collect();
    let rejected_pairs = associations
      .iter()
      .filter(|a| a.status == AssociationStatus::Rejected)
      .map(|a| (a.voice_id.clone(), a.character_id.clone()))
      .collect();

    Self { characters: chars, name_to_char, max_name_words, confirmed_voices, rejected_pairs }
  }

  fn find_intro_matches(&self, text: &str) -> Vec<&CharRef> {
    const PREFIXES: &[&str] = &["i'm ", "i\u{2019}m ", "i am ", "my name is ", "this is "];
    // `to_ascii_lowercase` preserves byte offsets into `text`.
    let lower = text.to_ascii_lowercase();
    let mut found = Vec::new();
    let mut search_from = 0usize;
    let max_words = self.max_name_words.saturating_add(1);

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
      let after = start + plen;

      if !is_quoted_context(text, start)
        && !is_excluded_before(&lower, start)
        && let Some((key, end_byte)) = extract_candidate(text, after, max_words)
        && !is_question_context(text, end_byte)
        && let Some(&char_idx) = self.name_to_char.get(&key)
      {
        found.push(&self.characters[char_idx]);
      }

      search_from = after.min(lower.len());
    }
    found
  }

  fn propose(
    &self,
    utterances: &[crate::Utterance],
    matches: &[ProfileMatch],
  ) -> Vec<ProposedAssociation> {
    if self.name_to_char.is_empty() || matches.is_empty() || utterances.is_empty() {
      return Vec::new();
    }

    let mut voice_by_speaker: HashMap<u32, &str> = HashMap::new();
    for m in matches {
      match &m.outcome {
        MatchOutcome::Matched { voice_id, association_status, .. }
          if *association_status != Some(AssociationStatus::Confirmed)
            && !self.confirmed_voices.contains(voice_id.as_str()) =>
        {
          voice_by_speaker.insert(m.speaker_id, voice_id.as_str());
        }
        MatchOutcome::Matched { .. } | MatchOutcome::Abstained { .. } => {
          voice_by_speaker.remove(&m.speaker_id);
        }
      }
    }
    if voice_by_speaker.is_empty() {
      return Vec::new();
    }

    struct CharEvidence<'a> {
      ch: &'a CharRef,
      seen: HashSet<(u32, u32, String)>,
      refs: Vec<String>,
    }

    let mut evidence_by_speaker: HashMap<u32, HashMap<&str, CharEvidence<'_>>> = HashMap::new();
    for (seg_idx, u) in utterances.iter().enumerate() {
      let Some(speaker_id) = u.speaker else { continue };
      if !voice_by_speaker.contains_key(&speaker_id) {
        continue;
      }
      let found = self.find_intro_matches(&u.text);
      if found.is_empty() {
        continue;
      }
      // Deduplicate repeated mentions within one segment and exact repeated segments on retries.
      let seg_key = normalize_name_key(&u.text);
      for ch in found {
        let entry = evidence_by_speaker
          .entry(speaker_id)
          .or_default()
          .entry(ch.id.as_str())
          .or_insert_with(|| CharEvidence { ch, seen: HashSet::new(), refs: Vec::new() });
        if entry.seen.insert((u.start_ms, u.end_ms, seg_key.clone())) {
          entry.refs.push(format!("self_intro:S{}:seg_{seg_idx}", speaker_id + 1));
        }
      }
    }

    let mut proposals = Vec::new();
    let mut speaker_ids: Vec<u32> = evidence_by_speaker.keys().copied().collect();
    speaker_ids.sort_unstable();
    for speaker_id in speaker_ids {
      let Some(by_char) = evidence_by_speaker.get(&speaker_id) else { continue };
      // Conflicting self-introductions for the same speaker leave the name unknown.
      if by_char.len() != 1 {
        continue;
      }
      let Some(ev) = by_char.values().next() else { continue };
      let Some(&voice_id) = voice_by_speaker.get(&speaker_id) else { continue };
      if self.rejected_pairs.contains(&(voice_id.to_string(), ev.ch.id.clone())) {
        continue;
      }
      let (confidence, uncertainty) = if ev.refs.len() >= 2 {
        (0.95, "corroborated_self_intro")
      } else {
        (0.85, "single_self_intro")
      };
      proposals.push(ProposedAssociation {
        speaker_id,
        voice_id: voice_id.to_string(),
        character_id: ev.ch.id.clone(),
        character_name: ev.ch.name.clone(),
        confidence,
        uncertainty,
        evidence: ev.refs.clone(),
      });
    }
    proposals
  }
}

/// Proposes voice-to-character associations for matched voices from first-person
/// self-introductions (`I'm`, `I am`, `my name is`, `this is`) in `utterances`, grounded
/// exclusively in `dict.characters` and their aliases.
///
/// Respects existing [`AssociationStatus::Confirmed`] overrides and explicit
/// [`AssociationStatus::Rejected`] pairs, excludes direct address, hypothetical, quoted, and
/// question contexts, deduplicates repeated mentions and exact duplicate segments, leaves
/// conflicting or unmatched speakers unproposed, and stores no state across calls.
///
/// `matches` should come from [`match_profiles`] or [`ValidatedDictionary::match_profiles`];
/// utterance timestamps are in milliseconds and `confidence` is a heuristic evidence score in
/// `[0.0, 1.0]` (not a calibrated probability). This function never fails and never mutates
/// `dict`, `utterances`, or `matches`.
///
/// # Examples
///
/// ```
/// use wavo::{
///   CharacterEntry, KnownVoice, MatchOptions, SpeakerProfile, Utterance, VoiceDictionary,
///   match_profiles, propose_character_associations,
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
/// v.embedding = vec![1.0, 0.0, 0.0];
/// dict.voices.push(v);
/// let mut c = CharacterEntry::default();
/// c.id = "c1".into();
/// c.name = "Alice".into();
/// c.aliases = vec!["Al".into()];
/// dict.characters.push(c);
///
/// let mut u = Utterance::default();
/// u.speaker = Some(0);
/// u.end_ms = 2_000;
/// u.text = "Hello, I'm Al.".into();
///
/// let matches =
///   match_profiles(&[p], "redimnet2-plus", "rev1", &dict, &MatchOptions::default())?;
/// let proposals = propose_character_associations(&[u], &dict, &matches);
/// assert_eq!(proposals.len(), 1);
/// assert_eq!(proposals[0].character_id, "c1");
/// assert_eq!(proposals[0].character_name, "Alice");
/// # Ok::<(), wavo::Error>(())
/// ```
pub fn propose_character_associations(
  utterances: &[crate::Utterance],
  dict: &VoiceDictionary,
  matches: &[ProfileMatch],
) -> Vec<ProposedAssociation> {
  ProposalIndex::new(&dict.characters, &dict.associations).propose(utterances, matches)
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

  fn utt(speaker: Option<u32>, start_ms: u32, end_ms: u32, text: &str) -> crate::Utterance {
    crate::Utterance { speaker, start_ms, end_ms, text: text.into(), tokens: 0..0 }
  }

  fn proposal_dict() -> VoiceDictionary {
    VoiceDictionary {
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
        CharacterEntry { id: "c2".into(), name: "Desi Lydic".into(), aliases: vec!["Desi".into()] },
        CharacterEntry { id: "c3".into(), name: "Bob".into(), aliases: vec![] },
        CharacterEntry {
          id: "c4".into(),
          name: "Élodie O'Connor".into(),
          aliases: vec!["Élodie".into()],
        },
        CharacterEntry {
          id: "c5".into(),
          name: "Dr. Alice Jones".into(),
          aliases: vec!["Alice".into()],
        },
      ],
      associations: vec![],
    }
  }

  #[test]
  fn propose_self_intros_aliases_unicode_and_validated_dictionary_parity() {
    let dict = proposal_dict();
    let pin = EmbeddingPin::new("redimnet2-plus", "rev1");
    let validated = ValidatedDictionary::new(&dict, pin).unwrap();
    let profiles = [
      profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0]))),
      profile(1, 5_000, 1, None, Some(norm(vec![0.0, 1.0, 0.0, 0.0]))),
      profile(2, 5_000, 1, None, Some(norm(vec![0.0, 0.0, 1.0, 0.0]))),
    ];
    let matches = validated.match_profiles(&profiles, &MatchOptions::default()).unwrap();

    let utts = vec![
      utt(Some(0), 0, 2_000, "I'm Michael Costa."),
      utt(Some(0), 2_000, 4_000, "Welcome, Desi Lydic! My name is Michael Kosta."),
      // Curly apostrophe, Unicode uppercase name, and greeting question after comma.
      utt(Some(1), 4_000, 6_000, "Hi, I\u{2019}m Élodie, how are you?"),
      // Unmatched guest speaker must never yield a proposal.
      utt(Some(2), 6_000, 8_000, "I'm Bob."),
      // Unattributed speaker must never yield a proposal.
      utt(None, 8_000, 9_000, "I'm Bob."),
    ];

    let props = propose_character_associations(&utts, &dict, &matches);
    let validated_props = validated.propose_character_associations(&utts, &matches);
    assert_eq!(props, validated_props);
    assert_eq!(props.len(), 2);

    assert_eq!(props[0].speaker_id, 0);
    assert_eq!(props[0].voice_id, "v1");
    assert_eq!(props[0].character_id, "c1");
    assert_eq!(props[0].character_name, "Michael Kosta");
    assert_eq!(props[0].confidence, 0.95);
    assert_eq!(props[0].uncertainty, "corroborated_self_intro");
    assert_eq!(props[0].evidence, vec!["self_intro:S1:seg_0", "self_intro:S1:seg_1"]);

    assert_eq!(props[1].speaker_id, 1);
    assert_eq!(props[1].voice_id, "v2");
    assert_eq!(props[1].character_id, "c4");
    assert_eq!(props[1].character_name, "Élodie O'Connor");
    assert_eq!(props[1].confidence, 0.85);
    assert_eq!(props[1].uncertainty, "single_self_intro");
    assert_eq!(props[1].evidence, vec!["self_intro:S2:seg_2"]);

    // Title abbreviations, `I am`, `this is`, curly apostrophe in surname, and stop words.
    let title_utts = vec![
      utt(Some(0), 0, 1_500, "Hello, I am Dr. Alice Jones."),
      utt(Some(1), 1_500, 3_000, "This is Élodie O\u{2019}Connor Today we talk."),
    ];
    let tp = validated.propose_character_associations(&title_utts, &matches);
    assert_eq!(tp.len(), 2);
    assert_eq!(tp[0].character_id, "c5");
    assert_eq!(tp[1].character_id, "c4");

    // Partial alias prefix followed by a different surname must not falsely match `Alice`.
    let partial = vec![utt(Some(0), 0, 1_500, "I'm Alice Smith.")];
    assert!(validated.propose_character_associations(&partial, &matches).is_empty());

    // Possessive must not match `Bob`.
    let possessive = vec![utt(Some(0), 0, 1_500, "This is Bob's jacket.")];
    assert!(validated.propose_character_associations(&possessive, &matches).is_empty());

    // Local speaker tags and transcript text are never rewritten; repeated call is identical.
    assert_eq!(utts[0].speaker, Some(0));
    assert_eq!(utts[0].text, "I'm Michael Costa.");
    assert_eq!(props, validated.propose_character_associations(&utts, &matches));
  }

  #[test]
  fn propose_excludes_direct_address_hypothetical_quoted_and_question_contexts() {
    let dict = proposal_dict();
    let pin = EmbeddingPin::new("redimnet2-plus", "rev1");
    let validated = ValidatedDictionary::new(&dict, pin).unwrap();
    let profiles = [profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0])))];
    let matches = validated.match_profiles(&profiles, &MatchOptions::default()).unwrap();

    for line in [
      // Direct address
      "Hey, Bob.",
      "Thanks for joining, Bob.",
      "Bob, what do you think?",
      "I'm sorry, Bob.",
      "I am talking to Bob.",
      "This is for you, Bob.",
      // Hypothetical / negated / roleplay
      "Pretend I'm Michael Kosta, like I'm Desi Lydic.",
      "If I'm Bob, we have a problem.",
      "If I am Desi Lydic, I'll leave.",
      "Suppose I'm Bob.",
      "Maybe I'm Bob.",
      "He told me I'm Bob.",
      "You think that I'm Bob.",
      "Whether I'm Bob or not.",
      "When I'm Bob, I wear a hat.",
      "I'm not Bob.",
      // Quoted / reported (with and without quotes, including multi-byte UTF-8)
      "He said, \"I'm Bob.\"",
      "\"I'm Bob,\" she replied.",
      "“I\u{2019}m Bob,” she laughed.",
      "He whispered, 'Hi, I'm Élodie.'",
      "Don't tell 'em I'm Élodie.",
      "She said, I'm Bob.",
      "Then he goes, I'm Bob.",
      "The note reads: My name is Bob.",
      // Quoted nickname
      "I'm \"Bob\".",
      // Question contexts
      "Do you think I'm Bob?",
      "So I'm Bob?",
      "This is Bob, right?",
      "My name is Bob?",
      "Wait, I'm Bob, isn't it?",
      "I'm Bob, are you sure?",
    ] {
      let out = validated.propose_character_associations(&[utt(Some(0), 0, 2_000, line)], &matches);
      assert!(out.is_empty(), "expected exclusion for {line:?}, got {out:?}");
    }

    // Valid self-intro after an excluded sentence, question, closed quote, or colloquial `'em`.
    for (line, expected_id) in [
      ("Hey, how are you? I'm Bob.", "c3"),
      ("I'm Bob. How are you?", "c3"),
      ("He said \"I'm Desi.\" Actually, I'm Bob.", "c3"),
      ("Wait, I'm Desi? No, I'm Bob.", "c3"),
      ("I'm not Desi, I'm Bob.", "c3"),
      ("He said 'hi.' I'm Bob.", "c3"),
      ("Give 'em a break, I'm Élodie.", "c4"),
      ("Don't worry, I'm Bob.", "c3"),
      ("James' dog is loud. I'm Bob.", "c3"),
      ("Hey, Bob, I'm Desi.", "c2"),
      ("I'm Bob—wait no, I'm Bob.", "c3"),
      ("My name is Bob, wait no.", "c3"),
    ] {
      let out = validated.propose_character_associations(&[utt(Some(0), 0, 2_000, line)], &matches);
      assert_eq!(out.len(), 1, "expected proposal for {line:?}, got {out:?}");
      assert_eq!(out[0].character_id, expected_id, "wrong char for {line:?}");
    }
  }

  #[test]
  fn propose_handles_conflicts_ambiguous_aliases_and_independent_ids() {
    let mut dict = proposal_dict();
    // Ambiguous alias shared by two distinct characters must be excluded.
    dict.characters.push(CharacterEntry {
      id: "c6".into(),
      name: "Desi Other".into(),
      aliases: vec!["Desi".into()],
    });
    let profiles = [
      profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0]))),
      profile(1, 5_000, 1, None, Some(norm(vec![0.0, 1.0, 0.0, 0.0]))),
    ];
    let matches =
      match_profiles(&profiles, "redimnet2-plus", "rev1", &dict, &MatchOptions::default()).unwrap();

    // Ambiguous alias `"Desi"` produces no proposal, while full name `"Desi Lydic"` still does.
    assert!(
      propose_character_associations(&[utt(Some(0), 0, 1_000, "I'm Desi.")], &dict, &matches)
        .is_empty()
    );
    let full =
      propose_character_associations(&[utt(Some(0), 0, 1_000, "I'm Desi Lydic.")], &dict, &matches);
    assert_eq!(full.len(), 1);
    assert_eq!(full[0].character_id, "c2");

    // Conflicting self-introductions across or within segments leave the speaker unknown.
    let conflict_scenes =
      [utt(Some(0), 0, 1_000, "I'm Michael Kosta."), utt(Some(0), 1_000, 2_000, "I'm Desi Lydic.")];
    assert!(propose_character_associations(&conflict_scenes, &dict, &matches).is_empty());
    let conflict_same_seg = [utt(Some(0), 0, 1_000, "This is Bob, and this is Desi Lydic.")];
    assert!(propose_character_associations(&conflict_same_seg, &dict, &matches).is_empty());

    // Voice IDs and character IDs are independent: two distinct voices can both propose `c3`.
    let shared_char = [utt(Some(0), 0, 1_000, "I'm Bob."), utt(Some(1), 1_000, 2_000, "I'm Bob.")];
    let both = propose_character_associations(&shared_char, &dict, &matches);
    assert_eq!(both.len(), 2);
    assert_eq!((both[0].voice_id.as_str(), both[0].character_id.as_str()), ("v1", "c3"));
    assert_eq!((both[1].voice_id.as_str(), both[1].character_id.as_str()), ("v2", "c3"));

    // Confirming v1 -> c3 does not block v2 -> c3 (one character, several voices).
    dict.associations.push(VoiceAssociation {
      voice_id: "v1".into(),
      character_id: "c3".into(),
      status: AssociationStatus::Confirmed,
    });
    let rematched =
      match_profiles(&profiles, "redimnet2-plus", "rev1", &dict, &MatchOptions::default()).unwrap();
    let after_confirm = propose_character_associations(&shared_char, &dict, &rematched);
    assert_eq!(after_confirm.len(), 1);
    assert_eq!(
      (after_confirm[0].voice_id.as_str(), after_confirm[0].character_id.as_str()),
      ("v2", "c3")
    );
  }

  #[test]
  fn propose_deduplicates_repeated_evidence_and_corroborates_distinct_segments() {
    let dict = proposal_dict();
    let pin = EmbeddingPin::new("redimnet2-plus", "rev1");
    let validated = ValidatedDictionary::new(&dict, pin).unwrap();
    let profiles = [profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0])))];
    let matches = validated.match_profiles(&profiles, &MatchOptions::default()).unwrap();

    // Repeated mention inside one segment stays single_self_intro (0.85).
    let same_seg = [utt(Some(0), 0, 2_000, "I'm Bob. My name is Bob.")];
    let p_same = validated.propose_character_associations(&same_seg, &matches);
    assert_eq!(p_same.len(), 1);
    assert_eq!(p_same[0].confidence, 0.85);
    assert_eq!(p_same[0].uncertainty, "single_self_intro");
    assert_eq!(p_same[0].evidence, vec!["self_intro:S1:seg_0"]);

    // Exact duplicate segment on retry / overlap stays single_self_intro (0.85).
    let dup_seg = [utt(Some(0), 0, 2_000, "I'm Bob."), utt(Some(0), 0, 2_000, "I'm Bob.")];
    let p_dup = validated.propose_character_associations(&dup_seg, &matches);
    assert_eq!(p_dup.len(), 1);
    assert_eq!(p_dup[0].confidence, 0.85);
    assert_eq!(p_dup[0].uncertainty, "single_self_intro");
    assert_eq!(p_dup[0].evidence, vec!["self_intro:S1:seg_0"]);

    // Distinct time windows corroborate to 0.95.
    let distinct = [utt(Some(0), 0, 2_000, "I'm Bob."), utt(Some(0), 60_000, 62_000, "I'm Bob.")];
    let p_dist = validated.propose_character_associations(&distinct, &matches);
    assert_eq!(p_dist.len(), 1);
    assert_eq!(p_dist[0].confidence, 0.95);
    assert_eq!(p_dist[0].uncertainty, "corroborated_self_intro");
    assert_eq!(p_dist[0].evidence, vec!["self_intro:S1:seg_0", "self_intro:S1:seg_1"]);

    // Calling repeatedly across requests is stateless and idempotent.
    let p_retry = validated.propose_character_associations(&distinct, &matches);
    assert_eq!(p_dist, p_retry);
  }

  #[test]
  fn propose_respects_rejections_confirmed_overrides_and_saved_profile_rematching() {
    let mut dict = proposal_dict();
    let saved_profiles = [profile(0, 5_000, 1, None, Some(norm(vec![1.0, 0.0, 0.0, 0.0])))];
    let utts = [utt(Some(0), 0, 2_000, "I'm Michael Costa.")];

    // 1. Initial match of saved profile has no name, so self-intro proposes v1 -> c1.
    let m1 =
      match_profiles(&saved_profiles, "redimnet2-plus", "rev1", &dict, &MatchOptions::default())
        .unwrap();
    assert!(matches!(&m1[0].outcome, MatchOutcome::Matched { character_id: None, .. }));
    let p1 = propose_character_associations(&utts, &dict, &m1);
    assert_eq!(p1.len(), 1);
    assert_eq!(p1[0].character_id, "c1");

    // 2. Prior `Proposed` association in dict does not block fresh evidence proposal.
    dict.associations = vec![VoiceAssociation {
      voice_id: "v1".into(),
      character_id: "c1".into(),
      status: AssociationStatus::Proposed,
    }];
    let m_prop =
      match_profiles(&saved_profiles, "redimnet2-plus", "rev1", &dict, &MatchOptions::default())
        .unwrap();
    assert_eq!(propose_character_associations(&utts, &dict, &m_prop).len(), 1);

    // 3. Explicit rejection suppresses re-proposal for (v1, c1), but not another character (v1,
    //    c3).
    dict.associations = vec![VoiceAssociation {
      voice_id: "v1".into(),
      character_id: "c1".into(),
      status: AssociationStatus::Rejected,
    }];
    let v_rej =
      ValidatedDictionary::new(&dict, EmbeddingPin::new("redimnet2-plus", "rev1")).unwrap();
    let m_rej = v_rej.match_profiles(&saved_profiles, &MatchOptions::default()).unwrap();
    assert!(matches!(&m_rej[0].outcome, MatchOutcome::Matched { character_id: None, .. }));
    assert!(v_rej.propose_character_associations(&utts, &m_rej).is_empty());
    let alt = [utt(Some(0), 0, 2_000, "I'm Bob.")];
    let p_alt = v_rej.propose_character_associations(&alt, &m_rej);
    assert_eq!(p_alt.len(), 1);
    assert_eq!(p_alt[0].character_id, "c3");

    // 4. Rematching the same saved profile after confirming v1 -> c2 resolves c2 and suppresses c1.
    dict.associations = vec![VoiceAssociation {
      voice_id: "v1".into(),
      character_id: "c2".into(),
      status: AssociationStatus::Confirmed,
    }];
    let v_conf =
      ValidatedDictionary::new(&dict, EmbeddingPin::new("redimnet2-plus", "rev1")).unwrap();
    let m_conf = v_conf.match_profiles(&saved_profiles, &MatchOptions::default()).unwrap();
    assert!(matches!(
      &m_conf[0].outcome,
      MatchOutcome::Matched {
        character_id: Some(cid),
        character_name: Some(cname),
        association_status: Some(AssociationStatus::Confirmed),
        ..
      } if cid == "c2" && cname == "Desi Lydic"
    ));
    assert!(v_conf.propose_character_associations(&utts, &m_conf).is_empty());
    // Even if stale unconfirmed `m1` matches are passed with the corrected dictionary.
    assert!(v_conf.propose_character_associations(&utts, &m1).is_empty());
  }
}
