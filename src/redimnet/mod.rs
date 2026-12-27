// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! ReDimNet2+ speaker embedding extraction and cross-segment speaker relinking.

mod change;
mod gpu;
mod load;
mod model;
mod ops;
mod recovery;
mod relink;
mod reservoir;
mod types;

#[cfg(test)]
use std::collections::HashMap;
#[cfg(test)]
use std::path::Path;

pub use change::{ChangeConfidence, SpeakerChange};
#[cfg(test)]
use load::{fold_depthwise_affine, pack_down_w};
pub use model::SpeakerEmbedder;
#[cfg(test)]
use model::{
  AttnBlock, CX_KERNELS, ConvNeXt1d, EmbedScratch, HEAD_OUT, LayerNorm, Linear, N_FREQ, N_MELS,
  ResBlock, Stage, Stem, TimeContext, WIN_LEN,
};
#[cfg(test)]
use ops::{gelu_exact, to1d, to2d};
pub use recovery::RecoveredSpeech;
#[cfg(test)]
pub(crate) use relink::cluster_embeddings;
use relink::collect_clean_spans;
pub(crate) use relink::cosine;
#[cfg(test)]
use relink::{
  SpeakerObservations, build_speaker_profiles, embed_jobs, relink_from_reservoir, relink_speakers,
};
pub use reservoir::SpanReservoir;
#[cfg(test)]
use types::DEFAULT_CLUSTER_COS;
pub(crate) use types::{EMB_DIM, RawSpeaker, SpeakerTable, UnitVec};
use types::{MAX_EMBED_SAMPLES, MAX_EMBED_SPANS, MIN_EMBED_SAMPLES};
pub use types::{SpeakerMember, SpeakerProfile};

#[cfg(test)]
use crate::{AcousticEvent, Transcript, Utterance, cpu};

#[cfg(test)]
mod tests;
