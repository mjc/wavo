#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Evaluate cross-episode recurring voice matching and character attribution.

Operates on `diarized_json` files produced by `wavo serve` with
`include_embeddings=true` and a private ground-truth `labels.json` file kept
outside the repository. Never reads audio or calls the network.

Subcommands:
  inspect <profile.json> [--top N]
  eval    --profiles DIR --labels labels.json [options]
  sweep   --profiles DIR --labels labels.json [options]
  selftest
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import dataclasses
import json
import math
from pathlib import Path
import sys
import unittest
from typing import Any

# Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

EPS = 1e-12


def l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in vec))


def normalize(vec: list[float]) -> list[float]:
    n = l2_norm(vec)
    if not math.isfinite(n) or n <= EPS:
        raise ValueError("cannot normalize zero or non-finite vector")
    return [float(x) / n for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    na = l2_norm(a)
    nb = l2_norm(b)
    if na <= EPS or nb <= EPS:
        raise ValueError("cosine with zero vector")
    return sum(float(x) * float(y) for x, y in zip(a, b)) / (na * nb)


def validate_vec(vec: Any, dim: int | None = None) -> list[float]:
    if not isinstance(vec, list) or not vec:
        raise ValueError("embedding must be a non-empty list")
    out = [float(x) for x in vec]
    if dim is not None and len(out) != dim:
        raise ValueError(f"embedding dimension {len(out)} != expected {dim}")
    if not all(math.isfinite(x) for x in out):
        raise ValueError("embedding contains non-finite value")
    n = l2_norm(out)
    if abs(n - 1.0) > 1e-2:
        raise ValueError(f"embedding not normalized (norm={n:.6f})")
    return normalize(out)


@dataclasses.dataclass
class Profile:
    id: str
    speech_ms: int
    clean_ms: int
    merged_from: int
    min_pair_cos: float | None
    embedding: list[float] | None


@dataclasses.dataclass
class Episode:
    episode_id: str
    show: str
    edition: str
    embedding_model: str
    embedding_revision: str
    duration_s: float
    profiles: dict[str, Profile]
    segments: list[dict[str, Any]]


@dataclasses.dataclass
class Observation:
    episode_id: str
    edition: str
    speaker_id: str
    clean_ms: int
    weight: float
    embedding: list[float]


@dataclasses.dataclass
class VoiceEntry:
    voice_id: str
    edition: str
    embedding_model: str
    embedding_revision: str
    observations: list[Observation]

    def centroid(self) -> list[float]:
        if not self.observations:
            raise ValueError(f"voice {self.voice_id} has no observations")
        dim = len(self.observations[0].embedding)
        acc = [0.0] * dim
        for obs in self.observations:
            w = max(obs.weight, 1.0)
            for i, x in enumerate(obs.embedding):
                acc[i] += w * x
        return normalize(acc)

    def has_obs(self, episode_id: str, edition: str, speaker_id: str) -> bool:
        return any(
            o.episode_id == episode_id
            and o.edition == edition
            and o.speaker_id == speaker_id
            for o in self.observations
        )


@dataclasses.dataclass
class VoiceMatch:
    voice_id: str | None
    best_cos: float | None
    second_cos: float | None
    margin: float | None
    reason: str


@dataclasses.dataclass
class MatchParams:
    match_cos: float = 0.50
    match_margin: float = 0.08
    min_clean_ms: int = 1000


@dataclasses.dataclass
class EnrollParams:
    enabled: bool = False
    min_clean_ms: int = 4000
    min_pair_cos: float = 0.55
    min_cos: float = 0.60
    min_margin: float = 0.12
    allow_merged: bool = True


def load_episode(path: Path, episode_id: str, show: str, edition: str) -> Episode:
    raw = json.loads(path.read_text(encoding="utf-8"))
    model = raw.get("embedding_model")
    revision = raw.get("embedding_revision")
    if not isinstance(model, str) or not model:
        raise ValueError(f"{path}: missing embedding_model")
    if not isinstance(revision, str) or not revision:
        raise ValueError(f"{path}: missing embedding_revision")
    speakers = raw.get("speakers")
    if not isinstance(speakers, list):
        raise ValueError(f"{path}: missing speakers array")
    profiles: dict[str, Profile] = {}
    dim: int | None = None
    for s in speakers:
        emb_raw = s.get("embedding")
        emb = None
        if emb_raw is not None:
            emb = validate_vec(emb_raw, dim)
            dim = len(emb)
        sid = str(s["id"])
        profiles[sid] = Profile(
            id=sid,
            speech_ms=int(s.get("speech_ms", 0)),
            clean_ms=int(s.get("clean_ms", 0)),
            merged_from=int(s.get("merged_from", 1)),
            min_pair_cos=(
                None if s.get("min_pair_cos") is None else float(s["min_pair_cos"])
            ),
            embedding=emb,
        )
    return Episode(
        episode_id=episode_id,
        show=show,
        edition=edition,
        embedding_model=model,
        embedding_revision=revision,
        duration_s=float(raw.get("duration", 0.0)),
        profiles=profiles,
        segments=list(raw.get("segments", [])),
    )


def match_profile(
    profile: Profile,
    voices: dict[str, VoiceEntry],
    model: str,
    revision: str,
    edition: str,
    params: MatchParams,
    *,
    enforce_edition: bool = True,
) -> VoiceMatch:
    if profile.embedding is None:
        return VoiceMatch(None, None, None, None, "no_embedding")
    if profile.clean_ms < params.min_clean_ms:
        return VoiceMatch(None, None, None, None, "short_clean_speech")

    scored: list[tuple[float, str]] = []
    for vid, entry in voices.items():
        if entry.embedding_model != model or entry.embedding_revision != revision:
            raise ValueError(
                f"incompatible embedding pin for {vid}: "
                f"{entry.embedding_model}@{entry.embedding_revision} vs {model}@{revision}"
            )
        if enforce_edition and entry.edition != edition:
            continue
        scored.append((cosine(profile.embedding, entry.centroid()), vid))

    if not scored:
        return VoiceMatch(None, None, None, None, "no_candidate_voices")

    # Deterministic tie-break by voice_id for permutation invariance.
    scored.sort(key=lambda item: (-item[0], item[1]))
    best_cos, best_vid = scored[0]
    second_cos = scored[1][0] if len(scored) > 1 else None
    margin = None if second_cos is None else (best_cos - second_cos)

    if best_cos < params.match_cos:
        return VoiceMatch(None, best_cos, second_cos, margin, "below_threshold")
    if margin is not None and margin < params.match_margin:
        return VoiceMatch(None, best_cos, second_cos, margin, "ambiguous_margin")
    return VoiceMatch(best_vid, best_cos, second_cos, margin, "matched")


def should_enroll(
    profile: Profile, match: VoiceMatch, params: EnrollParams
) -> tuple[bool, str]:
    if not params.enabled:
        return False, "disabled"
    if match.voice_id is None or profile.embedding is None:
        return False, "unmatched"
    if profile.clean_ms < params.min_clean_ms:
        return False, "short_clean_ms"
    if not params.allow_merged and profile.merged_from > 1:
        return False, "merged_cluster"
    if profile.min_pair_cos is not None and profile.min_pair_cos < params.min_pair_cos:
        return False, "low_min_pair_cos"
    if match.best_cos is None or match.best_cos < params.min_cos:
        return False, "low_match_cos"
    if match.margin is not None and match.margin < params.min_margin:
        return False, "low_margin"
    return True, "enrolled"


def build_seed_voices(
    episodes: dict[str, Episode],
    labels: dict[str, Any],
) -> tuple[dict[str, VoiceEntry], str, str]:
    seeds: list[dict[str, Any]] = list(labels.get("seeds", []))
    if not seeds:
        raise ValueError("labels.json must contain at least one seed entry")
    voices: dict[str, VoiceEntry] = {}
    model: str | None = None
    revision: str | None = None
    for seed in seeds:
        vid = str(seed["voice"])
        ep_id = str(seed["episode"])
        sid = str(seed["speaker"])
        ep = episodes[ep_id]
        prof = ep.profiles[sid]
        if prof.embedding is None:
            raise ValueError(f"seed {vid} ({ep_id} {sid}) has null embedding")
        if model is None:
            model, revision = ep.embedding_model, ep.embedding_revision
        elif model != ep.embedding_model or revision != ep.embedding_revision:
            raise ValueError(
                f"seed {ep_id} pin {ep.embedding_model}@{ep.embedding_revision} "
                f"!= {model}@{revision}"
            )
        entry = voices.setdefault(
            vid,
            VoiceEntry(
                voice_id=vid,
                edition=ep.edition,
                embedding_model=ep.embedding_model,
                embedding_revision=ep.embedding_revision,
                observations=[],
            ),
        )
        if not entry.has_obs(ep.episode_id, ep.edition, sid):
            entry.observations.append(
                Observation(
                    episode_id=ep.episode_id,
                    edition=ep.edition,
                    speaker_id=sid,
                    clean_ms=prof.clean_ms,
                    weight=float(prof.clean_ms),
                    embedding=list(prof.embedding),
                )
            )
    assert model is not None and revision is not None
    return voices, model, revision


@dataclasses.dataclass
class SpeakerLabel:
    voice: str  # canonical voice ID, "guest:<name>", "mixed:<a+b>", or "unknown"
    character: str | None = None
    is_guest: bool = False
    is_mixed: bool = False
    note: str = ""


def parse_speaker_label(raw: Any) -> SpeakerLabel:
    if isinstance(raw, str):
        is_guest = raw.startswith("guest:")
        is_mixed = raw.startswith("mixed:")
        return SpeakerLabel(voice=raw, is_guest=is_guest, is_mixed=is_mixed)
    voice = str(raw["voice"])
    return SpeakerLabel(
        voice=voice,
        character=raw.get("character"),
        is_guest=bool(raw.get("is_guest", voice.startswith("guest:"))),
        is_mixed=bool(raw.get("is_mixed", voice.startswith("mixed:"))),
        note=str(raw.get("note", "")),
    )


def clone_voices(voices: dict[str, VoiceEntry]) -> dict[str, VoiceEntry]:
    return {
        vid: VoiceEntry(
            voice_id=v.voice_id,
            edition=v.edition,
            embedding_model=v.embedding_model,
            embedding_revision=v.embedding_revision,
            observations=[
                Observation(
                    o.episode_id,
                    o.edition,
                    o.speaker_id,
                    o.clean_ms,
                    o.weight,
                    list(o.embedding),
                )
                for o in v.observations
            ],
        )
        for vid, v in voices.items()
    }


def evaluate(
    episodes: dict[str, Episode],
    labels: dict[str, Any],
    match_params: MatchParams,
    enroll_params: EnrollParams,
    *,
    reverse: bool = False,
    retry: bool = False,
    enforce_edition: bool = True,
    eval_episode_ids: list[str] | None = None,
) -> dict[str, Any]:
    voices, model, revision = build_seed_voices(episodes, labels)
    known_voices = set(voices.keys())
    char_map: dict[str, str] = {
        str(k): str(v) for k, v in labels.get("voice_to_character", {}).items()
    }
    ep_labels: dict[str, dict[str, Any]] = labels.get("episodes", {})

    if eval_episode_ids is None:
        order = list(labels.get("eval_episodes", []))
    else:
        order = list(eval_episode_ids)
    if reverse:
        order = list(reversed(order))

    def run_pass(
        cur_voices: dict[str, VoiceEntry], pass_order: list[str], *, allow_enroll: bool
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        voice_correct_ms = 0
        voice_incorrect_ms = 0
        voice_unknown_ms = 0
        known_speech_ms = 0
        guest_speech_ms = 0
        guest_false_ms = 0
        guest_false_count = 0
        mixed_speech_ms = 0
        mixed_assigned_ms = 0
        mixed_assigned_count = 0
        short_speech_ms = 0
        short_correct_ms = 0
        short_incorrect_ms = 0
        short_unknown_ms = 0

        char_correct_ms = 0
        char_incorrect_ms = 0
        char_unknown_ms = 0
        char_evaluable_ms = 0
        char_guest_false_ms = 0

        enrolled_count = 0
        enrolled_bad: list[dict[str, Any]] = []
        enrolled_mixed: list[dict[str, Any]] = []

        # Track splits (true voice -> set of predicted voice IDs / unmatched clusters per ep)
        # and merges (predicted voice -> set of distinct true voices)
        voice_to_clusters: dict[str, list[str]] = defaultdict(list)
        pred_to_true: dict[str, set[str]] = defaultdict(set)
        rows: list[dict[str, Any]] = []
        pending_enrolls: list[tuple[str, Observation]] = []

        for ep_id in pass_order:
            ep = episodes[ep_id]
            if ep.embedding_model != model or ep.embedding_revision != revision:
                raise ValueError(
                    f"episode {ep_id} pin {ep.embedding_model}@{ep.embedding_revision} "
                    f"!= seed {model}@{revision}"
                )
            raw_sp_labels = ep_labels.get(ep_id, {})
            for sid in sorted(ep.profiles.keys(), key=lambda s: int(s[1:]) if s[1:].isdigit() else s):
                prof = ep.profiles[sid]
                if sid not in raw_sp_labels:
                    continue
                sl = parse_speaker_label(raw_sp_labels[sid])
                match = match_profile(
                    prof,
                    cur_voices,
                    model,
                    revision,
                    ep.edition,
                    match_params,
                    enforce_edition=enforce_edition,
                )
                is_short = prof.speech_ms < 2000
                if is_short:
                    short_speech_ms += prof.speech_ms

                if sl.is_mixed:
                    mixed_speech_ms += prof.speech_ms
                    if match.voice_id is not None:
                        mixed_assigned_ms += prof.speech_ms
                        mixed_assigned_count += 1
                    outcome = "mixed_assigned" if match.voice_id else "mixed_abstained"
                elif sl.is_guest:
                    guest_speech_ms += prof.speech_ms
                    if match.voice_id is not None:
                        guest_false_ms += prof.speech_ms
                        guest_false_count += 1
                        voice_incorrect_ms += prof.speech_ms
                        if is_short:
                            short_incorrect_ms += prof.speech_ms
                        outcome = "guest_false_accept"
                    else:
                        voice_unknown_ms += prof.speech_ms
                        if is_short:
                            short_unknown_ms += prof.speech_ms
                        outcome = "guest_abstained"
                elif sl.voice in known_voices:
                    known_speech_ms += prof.speech_ms
                    voice_to_clusters[sl.voice].append(
                        f"{ep_id}:{sid}->{match.voice_id or 'UNKNOWN'}"
                    )
                    if match.voice_id is None:
                        voice_unknown_ms += prof.speech_ms
                        if is_short:
                            short_unknown_ms += prof.speech_ms
                        outcome = "known_abstained"
                    elif match.voice_id == sl.voice:
                        voice_correct_ms += prof.speech_ms
                        if is_short:
                            short_correct_ms += prof.speech_ms
                        outcome = "correct"
                    else:
                        voice_incorrect_ms += prof.speech_ms
                        if is_short:
                            short_incorrect_ms += prof.speech_ms
                        outcome = "wrong_voice"
                else:
                    # Unseeded unknown speaker
                    if match.voice_id is not None:
                        guest_false_ms += prof.speech_ms
                        guest_false_count += 1
                        voice_incorrect_ms += prof.speech_ms
                        outcome = "unknown_false_accept"
                    else:
                        voice_unknown_ms += prof.speech_ms
                        outcome = "unknown_abstained"

                if match.voice_id is not None and not sl.is_mixed:
                    pred_to_true[match.voice_id].add(sl.voice)

                # Score character attribution independently of acoustic voice match.
                pred_char = (
                    char_map.get(match.voice_id) if match.voice_id is not None else None
                )
                true_char = sl.character
                if true_char is not None and not sl.is_mixed:
                    char_evaluable_ms += prof.speech_ms
                    if pred_char is None:
                        char_unknown_ms += prof.speech_ms
                    elif pred_char == true_char:
                        char_correct_ms += prof.speech_ms
                    else:
                        char_incorrect_ms += prof.speech_ms
                elif sl.is_guest and pred_char is not None:
                    char_guest_false_ms += prof.speech_ms

                enroll_ok, enroll_reason = (False, "disabled")
                if allow_enroll:
                    enroll_ok, enroll_reason = should_enroll(
                        prof, match, enroll_params
                    )
                    if enroll_ok and match.voice_id is not None and prof.embedding is not None:
                        obs = Observation(
                            episode_id=ep.episode_id,
                            edition=ep.edition,
                            speaker_id=sid,
                            clean_ms=prof.clean_ms,
                            weight=float(prof.clean_ms),
                            embedding=list(prof.embedding),
                        )
                        if not cur_voices[match.voice_id].has_obs(
                            ep.episode_id, ep.edition, sid
                        ):
                            pending_enrolls.append((match.voice_id, obs))
                            enrolled_count += 1
                            if sl.is_mixed:
                                enrolled_mixed.append(
                                    {"episode": ep_id, "speaker": sid, "into": match.voice_id}
                                )
                            elif sl.voice != match.voice_id:
                                enrolled_bad.append(
                                    {
                                        "episode": ep_id,
                                        "speaker": sid,
                                        "true": sl.voice,
                                        "into": match.voice_id,
                                        "cos": match.best_cos,
                                    }
                                )
                        else:
                            enroll_reason = "duplicate_skipped"

                rows.append(
                    {
                        "episode": ep_id,
                        "edition": ep.edition,
                        "speaker": sid,
                        "speech_ms": prof.speech_ms,
                        "clean_ms": prof.clean_ms,
                        "merged_from": prof.merged_from,
                        "min_pair_cos": prof.min_pair_cos,
                        "true_voice": sl.voice,
                        "true_character": true_char,
                        "is_guest": sl.is_guest,
                        "is_mixed": sl.is_mixed,
                        "pred_voice": match.voice_id,
                        "pred_character": pred_char,
                        "best_cos": (
                            None if match.best_cos is None else round(match.best_cos, 4)
                        ),
                        "second_cos": (
                            None
                            if match.second_cos is None
                            else round(match.second_cos, 4)
                        ),
                        "margin": (
                            None if match.margin is None else round(match.margin, 4)
                        ),
                        "reason": match.reason,
                        "outcome": outcome,
                        "enroll": enroll_reason,
                    }
                )

        # Apply deferred enrollments once per pass.
        if allow_enroll:
            for vid, obs in pending_enrolls:
                if not cur_voices[vid].has_obs(
                    obs.episode_id, obs.edition, obs.speaker_id
                ):
                    cur_voices[vid].observations.append(obs)

        splits = 0
        for true_v, clusters in voice_to_clusters.items():
            # Count distinct episodes where the true voice appeared as multiple clusters
            by_ep: dict[str, int] = defaultdict(int)
            for item in clusters:
                ep_name = item.split(":", 1)[0]
                by_ep[ep_name] += 1
            for cnt in by_ep.values():
                if cnt > 1:
                    splits += cnt - 1
        merges = sum(max(0, len(ts) - 1) for ts in pred_to_true.values())

        def pct(num: int, den: int) -> float:
            return 0.0 if den == 0 else round(100.0 * num / den, 2)

        total_evaluable_ms = known_speech_ms + guest_speech_ms
        # Also include unseeded unknown non-mixed speech in denominator
        other_unknown_ms = (
            voice_correct_ms + voice_incorrect_ms + voice_unknown_ms
        ) - total_evaluable_ms
        denom_ms = total_evaluable_ms + max(0, other_unknown_ms)

        summary = {
            "embedding_model": model,
            "embedding_revision": revision,
            "order": pass_order,
            "match_params": dataclasses.asdict(match_params),
            "enroll_params": dataclasses.asdict(enroll_params),
            "enforce_edition": enforce_edition,
            "voice": {
                "total_ms": denom_ms,
                "known_ms": known_speech_ms,
                "guest_ms": guest_speech_ms,
                "correct_ms": voice_correct_ms,
                "correct_pct_of_known": pct(voice_correct_ms, known_speech_ms),
                "incorrect_ms": voice_incorrect_ms,
                "incorrect_pct": pct(voice_incorrect_ms, denom_ms),
                "unknown_ms": voice_unknown_ms,
                "unknown_pct": pct(voice_unknown_ms, denom_ms),
                "guest_false_ms": guest_false_ms,
                "guest_false_count": guest_false_count,
                "guest_false_pct": pct(guest_false_ms, guest_speech_ms),
                "mixed_ms": mixed_speech_ms,
                "mixed_assigned_ms": mixed_assigned_ms,
                "mixed_assigned_count": mixed_assigned_count,
                "short_ms": short_speech_ms,
                "short_correct_ms": short_correct_ms,
                "short_incorrect_ms": short_incorrect_ms,
                "short_unknown_ms": short_unknown_ms,
                "splits": splits,
                "merges": merges,
            },
            "character": {
                "evaluable_ms": char_evaluable_ms,
                "correct_ms": char_correct_ms,
                "correct_pct": pct(char_correct_ms, char_evaluable_ms),
                "incorrect_ms": char_incorrect_ms,
                "incorrect_pct": pct(char_incorrect_ms, char_evaluable_ms),
                "unknown_ms": char_unknown_ms,
                "unknown_pct": pct(char_unknown_ms, char_evaluable_ms),
                "guest_false_ms": char_guest_false_ms,
            },
            "enrollment": {
                "added": enrolled_count,
                "bad": enrolled_bad,
                "mixed": enrolled_mixed,
                "obs_counts": {k: len(v.observations) for k, v in sorted(cur_voices.items())},
            },
        }
        return summary, rows

    if enroll_params.enabled:
        # Process episode-by-episode so earlier episodes can update centroids for later ones.
        cur = clone_voices(voices)
        all_rows: list[dict[str, Any]] = []
        enrolled_total = 0
        bad_total: list[dict[str, Any]] = []
        mixed_total: list[dict[str, Any]] = []
        for ep_id in order:
            s_ep, r_ep = run_pass(cur, [ep_id], allow_enroll=True)
            all_rows.extend(r_ep)
            enrolled_total += s_ep["enrollment"]["added"]
            bad_total.extend(s_ep["enrollment"]["bad"])
            mixed_total.extend(s_ep["enrollment"]["mixed"])
        summary, rows = run_pass(cur, order, allow_enroll=False)
        summary["enrollment"] = {
            "added": enrolled_total,
            "bad": bad_total,
            "mixed": mixed_total,
            "obs_counts": {k: len(v.observations) for k, v in sorted(cur.items())},
        }
        summary["post_enroll_rows"] = rows
        result = {"summary": summary, "rows": all_rows}
        if retry:
            retry_voices = clone_voices(cur)
            retry_summary, retry_rows = run_pass(retry_voices, order, allow_enroll=True)
            result["retry"] = {
                "added": retry_summary["enrollment"]["added"],
                "obs_counts_equal": (
                    retry_summary["enrollment"]["obs_counts"]
                    == summary["enrollment"]["obs_counts"]
                ),
                "assignments_equal": (
                    [(r["episode"], r["speaker"], r["pred_voice"]) for r in retry_rows]
                    == [(r["episode"], r["speaker"], r["pred_voice"]) for r in rows]
                ),
            }
        return result

    summary, rows = run_pass(clone_voices(voices), order, allow_enroll=False)
    result = {"summary": summary, "rows": rows}
    if retry:
        retry_summary, retry_rows = run_pass(clone_voices(voices), order, allow_enroll=False)
        result["retry"] = {
            "added": 0,
            "obs_counts_equal": True,
            "assignments_equal": (
                [(r["episode"], r["speaker"], r["pred_voice"]) for r in retry_rows]
                == [(r["episode"], r["speaker"], r["pred_voice"]) for r in rows]
            ),
        }
    return result


def load_corpus(
    profiles_dir: Path, labels: dict[str, Any], needed: set[str] | None = None
) -> dict[str, Episode]:
    episodes: dict[str, Episode] = {}
    for ep_id, meta in labels.get("files", {}).items():
        if needed is not None and ep_id not in needed:
            continue
        path = profiles_dir / str(meta["file"])
        episodes[ep_id] = load_episode(
            path,
            episode_id=ep_id,
            show=str(meta.get("show", "unknown")),
            edition=str(meta.get("edition", "default")),
        )
    return episodes


def needed_episodes(
    labels: dict[str, Any], eval_episode_ids: list[str] | None = None
) -> set[str]:
    ids = {str(s["episode"]) for s in labels.get("seeds", [])}
    ids.update(eval_episode_ids if eval_episode_ids is not None else labels.get("eval_episodes", []))
    return ids


def format_summary(label: str, s: dict[str, Any]) -> str:
    v = s["voice"]
    c = s["character"]
    e = s["enrollment"]
    lines = [
        f"=== {label} ===",
        f"model: {s['embedding_model']}@{s['embedding_revision'][:12]}  edition_guard={s['enforce_edition']}",
        f"match: cos>={s['match_params']['match_cos']} margin>={s['match_params']['match_margin']} min_clean_ms>={s['match_params']['min_clean_ms']}",
        f"voice (known={v['known_ms']/1000:.1f}s guest={v['guest_ms']/1000:.1f}s mixed={v['mixed_ms']/1000:.1f}s short={v['short_ms']/1000:.1f}s):",
        f"  correct={v['correct_ms']/1000:.1f}s ({v['correct_pct_of_known']:.1f}% of known)  incorrect={v['incorrect_ms']/1000:.1f}s ({v['incorrect_pct']:.1f}%)  unknown={v['unknown_ms']/1000:.1f}s ({v['unknown_pct']:.1f}%)",
        f"  guest_false={v['guest_false_count']} ({v['guest_false_ms']/1000:.1f}s, {v['guest_false_pct']:.1f}% of guest)  mixed_assigned={v['mixed_assigned_count']} ({v['mixed_assigned_ms']/1000:.1f}s)",
        f"  short: ok={v['short_correct_ms']/1000:.1f}s wrong={v['short_incorrect_ms']/1000:.1f}s unk={v['short_unknown_ms']/1000:.1f}s  splits={v['splits']} merges={v['merges']}",
        f"character (eval={c['evaluable_ms']/1000:.1f}s): ok={c['correct_ms']/1000:.1f}s ({c['correct_pct']:.1f}%) wrong={c['incorrect_ms']/1000:.1f}s ({c['incorrect_pct']:.1f}%) unk={c['unknown_ms']/1000:.1f}s ({c['unknown_pct']:.1f}%) guest_false={c['guest_false_ms']/1000:.1f}s",
        f"enroll: enabled={s['enroll_params']['enabled']} added={e['added']} bad={len(e['bad'])} mixed={len(e['mixed'])}",
    ]
    return "\n".join(lines)


def cmd_inspect(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    segs_by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seg in raw.get("segments", []):
        segs_by_sp[str(seg.get("speaker", "?"))].append(seg)
    speakers = sorted(
        raw.get("speakers", []), key=lambda s: int(s.get("speech_ms", 0)), reverse=True
    )
    print(
        f"file={args.profile} dur={raw.get('duration', 0):.1f}s "
        f"model={raw.get('embedding_model')} rev={str(raw.get('embedding_revision', ''))[:12]} "
        f"speakers={len(speakers)}"
    )
    for s in speakers[: args.top]:
        sid = str(s["id"])
        emb = "emb" if s.get("embedding") is not None else "NULL"
        mpc = "-" if s.get("min_pair_cos") is None else f"{s['min_pair_cos']:.3f}"
        segs = sorted(
            segs_by_sp.get(sid, []),
            key=lambda g: float(g.get("end", 0)) - float(g.get("start", 0)),
            reverse=True,
        )
        print(
            f"  {sid:>4} speech={int(s.get('speech_ms',0))/1000:6.1f}s "
            f"clean={int(s.get('clean_ms',0))/1000:4.1f}s merged={s.get('merged_from',1):2d} "
            f"min_pair={mpc:>6} {emb} segs={len(segs):3d}"
        )
        for seg in segs[:3]:
            txt = str(seg.get("text", "")).strip().replace("\n", " ")
            if len(txt) > 105:
                txt = txt[:102] + "..."
            print(
                f"       [{float(seg.get('start',0)):6.1f}-{float(seg.get('end',0)):6.1f}] {txt}"
            )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    eval_ids = args.episodes.split(",") if args.episodes else None
    episodes = load_corpus(Path(args.profiles), labels, needed_episodes(labels, eval_ids))
    mp = MatchParams(
        match_cos=args.match_cos,
        match_margin=args.match_margin,
        min_clean_ms=args.min_clean_ms,
    )
    ep = EnrollParams(
        enabled=args.enroll,
        min_clean_ms=args.enroll_min_clean_ms,
        min_pair_cos=args.enroll_min_pair_cos,
        min_cos=args.enroll_min_cos,
        min_margin=args.enroll_min_margin,
        allow_merged=not args.enroll_no_merged,
    )
    res = evaluate(
        episodes,
        labels,
        mp,
        ep,
        reverse=args.reverse,
        retry=args.retry,
        enforce_edition=not args.ignore_edition,
        eval_episode_ids=eval_ids,
    )
    print(format_summary("eval", res["summary"]))
    if "retry" in res:
        print(f"retry: {res['retry']}")
    if args.show_failures:
        print("failures:")
        for r in res["rows"]:
            if r["outcome"] in {
                "wrong_voice",
                "guest_false_accept",
                "unknown_false_accept",
                "mixed_assigned",
                "known_abstained",
            }:
                print(
                    f"  {r['episode']} {r['speaker']:>4} {r['outcome']:<21} "
                    f"true={r['true_voice']:<16} pred={str(r['pred_voice']):<10} "
                    f"cos={r['best_cos']} margin={r['margin']} "
                    f"speech={r['speech_ms']}ms clean={r['clean_ms']}ms "
                    f"merged={r['merged_from']} min_pair={r['min_pair_cos']}"
                )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


def analyze_mixed(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize whether aggregated profile fields separate mixed clusters from pure ones."""
    def bucket(pred: Any) -> dict[str, Any]:
        items = [r for r in rows if pred(r)]
        mpcs = [r["min_pair_cos"] for r in items if r["min_pair_cos"] is not None]
        margins = [r["margin"] for r in items if r["margin"] is not None]
        coses = [r["best_cos"] for r in items if r["best_cos"] is not None]
        return {
            "count": len(items),
            "merged_gt1": sum(1 for r in items if r["merged_from"] > 1),
            "min_pair_cos_range": (
                None if not mpcs else [round(min(mpcs), 4), round(max(mpcs), 4)]
            ),
            "best_cos_range": (
                None if not coses else [round(min(coses), 4), round(max(coses), 4)]
            ),
            "margin_range": (
                None if not margins else [round(min(margins), 4), round(max(margins), 4)]
            ),
        }

    return {
        "pure_correct": bucket(lambda r: not r["is_mixed"] and r["outcome"] == "correct"),
        "mixed": bucket(lambda r: r["is_mixed"]),
        "mixed_unmerged": bucket(lambda r: r["is_mixed"] and r["merged_from"] == 1),
    }


def cmd_sweep(args: argparse.Namespace) -> int:
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    episodes = load_corpus(Path(args.profiles), labels, needed_episodes(labels))
    print("=== Match threshold sweep (no enrollment) ===")
    print("cos   margin | known_ok%  wrong%  guest_false  mixed_asgn  splits  merges")
    print("-" * 74)
    for cos_t in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        for marg in [0.00, 0.05, 0.08, 0.12]:
            res = evaluate(
                episodes,
                labels,
                MatchParams(match_cos=cos_t, match_margin=marg),
                EnrollParams(enabled=False),
            )
            v = res["summary"]["voice"]
            print(
                f"{cos_t:0.2f}  {marg:0.2f}   | {v['correct_pct_of_known']:8.1f}%  "
                f"{v['incorrect_pct']:5.1f}%  {v['guest_false_count']:11d}  "
                f"{v['mixed_assigned_count']:10d}  {v['splits']:6d}  {v['merges']:6d}"
            )

    print("\n=== Enrollment gate sweep ===")
    print(f"(base match: cos>={args.match_cos} margin>={args.match_margin})")
    base = evaluate(
        episodes,
        labels,
        MatchParams(match_cos=args.match_cos, match_margin=args.match_margin),
        EnrollParams(enabled=False),
    )
    bv = base["summary"]["voice"]
    print(
        f"baseline (no enroll): ok={bv['correct_pct_of_known']:.1f}% "
        f"wrong={bv['incorrect_pct']:.1f}% guest_false={bv['guest_false_count']}"
    )
    print("clean_ms  pair_cos  e_cos  e_marg  merged | added  bad  mixed | post_ok%  post_wrong%  guest_false")
    print("-" * 98)
    for clean_ms in [2000, 4000, 6000]:
        for pair_cos in [0.45, 0.55, 0.65]:
            for e_cos in [0.55, 0.65]:
                for allow_merged in [True, False]:
                    res = evaluate(
                        episodes,
                        labels,
                        MatchParams(match_cos=args.match_cos, match_margin=args.match_margin),
                        EnrollParams(
                            enabled=True,
                            min_clean_ms=clean_ms,
                            min_pair_cos=pair_cos,
                            min_cos=e_cos,
                            min_margin=0.10,
                            allow_merged=allow_merged,
                        ),
                    )
                    ev = res["summary"]["voice"]
                    en = res["summary"]["enrollment"]
                    print(
                        f"{clean_ms:8d}  {pair_cos:8.2f}  {e_cos:5.2f}  {0.10:6.2f}  "
                        f"{'yes' if allow_merged else 'no ':>6} | {en['added']:5d}  "
                        f"{len(en['bad']):3d}  {len(en['mixed']):5d} | "
                        f"{ev['correct_pct_of_known']:7.1f}%  {ev['incorrect_pct']:10.1f}%  "
                        f"{ev['guest_false_count']:11d}"
                    )

    print("\n=== Mixed-cluster separability (from aggregated profiles) ===")
    print(json.dumps(analyze_mixed(base["rows"]), indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    episodes = load_corpus(Path(args.profiles), labels, needed_episodes(labels))
    mp = MatchParams(
        match_cos=args.match_cos,
        match_margin=args.match_margin,
        min_clean_ms=args.min_clean_ms,
    )
    ep = EnrollParams(
        enabled=True,
        min_clean_ms=args.enroll_min_clean_ms,
        min_pair_cos=args.enroll_min_pair_cos,
        min_cos=args.enroll_min_cos,
        min_margin=args.enroll_min_margin,
        allow_merged=not args.enroll_no_merged,
    )
    base = evaluate(episodes, labels, mp, EnrollParams(enabled=False))
    fwd = evaluate(episodes, labels, mp, ep, reverse=False, retry=True)
    rev = evaluate(episodes, labels, mp, ep, reverse=True, retry=False)
    print(format_summary("before enrollment", base["summary"]))
    print()
    print(format_summary("after enrollment (forward)", fwd["summary"]))
    print(f"retry (forward): {fwd['retry']}")
    print()
    print(format_summary("after enrollment (reversed)", rev["summary"]))
    fwd_map = {
        (r["episode"], r["speaker"]): r["pred_voice"]
        for r in fwd["summary"]["post_enroll_rows"]
    }
    rev_map = {
        (r["episode"], r["speaker"]): r["pred_voice"]
        for r in rev["summary"]["post_enroll_rows"]
    }
    diffs = [
        (k, fwd_map[k], rev_map[k])
        for k in sorted(fwd_map)
        if fwd_map[k] != rev_map[k]
    ]
    print(f"\nforward vs reversed assignment diffs: {len(diffs)}")
    for (ep_id, sid), f_v, r_v in diffs:
        print(f"  {ep_id} {sid}: fwd={f_v} rev={r_v}")
    print("\nmixed-cluster separability (baseline):")
    print(json.dumps(analyze_mixed(base["rows"]), indent=2))
    return 0


class VoiceEvalTests(unittest.TestCase):
    @staticmethod
    def _basis(dim: int, idx: int, noise: list[tuple[int, float]] = ()) -> list[float]:
        v = [0.0] * dim
        v[idx] = 1.0
        for i, w in noise:
            v[i] += w
        return normalize(v)

    def _make_corpus(self) -> tuple[dict[str, Episode], dict[str, Any]]:
        m, r = "redimnet2-plus", "abc123"
        v_a = self._basis(8, 0)
        v_b = self._basis(8, 1)
        v_guest = self._basis(8, 2)
        v_ambig = self._basis(8, 0, [(1, 0.95)])  # close tie between A and B
        v_a_close = self._basis(8, 0, [(3, 0.25)])
        v_b_close = self._basis(8, 1, [(4, 0.25)])
        v_mixed = self._basis(8, 0, [(1, 0.5)])

        ep_seed = Episode(
            "ep0", "show", "en-5.1", m, r, 60.0,
            {
                "S1": Profile("S1", 10000, 6000, 1, None, v_a),
                "S2": Profile("S2", 8000, 5000, 1, None, v_b),
            },
            [],
        )
        ep1 = Episode(
            "ep1", "show", "en-5.1", m, r, 60.0,
            {
                "S1": Profile("S1", 10000, 6000, 1, None, v_a_close),
                "S2": Profile("S2", 4000, 3000, 1, None, v_guest),
                "S3": Profile("S3", 3000, 2000, 1, None, v_ambig),
                "S4": Profile("S4", 2000, 0, 1, None, None),
                "S5": Profile("S5", 5000, 5000, 3, 0.35, v_mixed),
            },
            [],
        )
        ep2 = Episode(
            "ep2", "show", "en-5.1", m, r, 60.0,
            {
                "S1": Profile("S1", 9000, 6000, 1, None, v_b_close),
                "S2": Profile("S2", 5000, 4500, 2, 0.72, v_a_close),
            },
            [],
        )
        labels = {
            "seeds": [
                {"voice": "vA", "episode": "ep0", "speaker": "S1"},
                {"voice": "vB", "episode": "ep0", "speaker": "S2"},
            ],
            # Intentionally map only vA -> charA to verify character scoring is separate.
            "voice_to_character": {"vA": "Alice"},
            "eval_episodes": ["ep1", "ep2"],
            "episodes": {
                "ep1": {
                    "S1": {"voice": "vA", "character": "Alice"},
                    "S2": {"voice": "guest:g1", "is_guest": True},
                    "S3": {"voice": "vA", "character": "Alice"},
                    "S4": {"voice": "vB", "character": "Bob"},
                    "S5": {"voice": "mixed:vA+vB", "is_mixed": True},
                },
                "ep2": {
                    "S1": {"voice": "vB", "character": "Bob"},
                    "S2": {"voice": "vA", "character": "Alice"},
                },
            },
        }
        return {"ep0": ep_seed, "ep1": ep1, "ep2": ep2}, labels

    def test_known_guest_ambig_null_and_separate_char_score(self) -> None:
        eps, labels = self._make_corpus()
        res = evaluate(eps, labels, MatchParams(0.55, 0.10), EnrollParams(enabled=False))
        v = res["summary"]["voice"]
        c = res["summary"]["character"]
        # vA matches in ep1 (10s) and ep2 (5s); vB matches in ep2 (9s) -> 24s correct
        self.assertEqual(v["correct_ms"], 24000)
        # guest abstains, ambig S3 abstains, null S4 abstains
        self.assertEqual(v["guest_false_count"], 0)
        self.assertEqual(v["incorrect_ms"], 0)
        self.assertEqual(v["unknown_ms"], 9000)  # 4s guest + 3s ambig + 2s null
        # character scoring: Alice is matched (15s), Bob has no voice->char entry (unknown)
        self.assertEqual(c["correct_ms"], 15000)
        self.assertEqual(c["incorrect_ms"], 0)
        self.assertEqual(c["unknown_ms"], 14000)  # 9s Bob + 3s Alice ambig + 2s Bob null

    def test_enroll_blocks_mixed_and_retry_is_idempotent(self) -> None:
        eps, labels = self._make_corpus()
        ep_cfg = EnrollParams(
            enabled=True, min_clean_ms=4000, min_pair_cos=0.55, min_cos=0.70, min_margin=0.15
        )
        res = evaluate(eps, labels, MatchParams(0.55, 0.10), ep_cfg, retry=True)
        self.assertEqual(res["summary"]["enrollment"]["mixed"], [])
        self.assertEqual(res["summary"]["enrollment"]["bad"], [])
        self.assertEqual(res["summary"]["enrollment"]["added"], 3)  # ep1 S1, ep2 S1, ep2 S2
        self.assertEqual(res["retry"]["added"], 0)
        self.assertTrue(res["retry"]["obs_counts_equal"])
        self.assertTrue(res["retry"]["assignments_equal"])

    def test_reverse_order_and_revision_mismatch_and_edition_guard(self) -> None:
        eps, labels = self._make_corpus()
        fwd = evaluate(eps, labels, MatchParams(0.55, 0.10), EnrollParams(enabled=False))
        rev = evaluate(
            eps, labels, MatchParams(0.55, 0.10), EnrollParams(enabled=False), reverse=True
        )
        self.assertEqual(
            fwd["summary"]["voice"]["correct_ms"], rev["summary"]["voice"]["correct_ms"]
        )
        # Wrong revision fails loudly
        eps["ep1"].embedding_revision = "different-rev"
        with self.assertRaises(ValueError):
            evaluate(eps, labels, MatchParams(0.55, 0.10), EnrollParams(enabled=False))
        eps["ep1"].embedding_revision = "abc123"
        # Different edition yields zero candidate matches when guarded
        eps["ep1"].edition = "es-dub"
        iso = evaluate(
            eps, labels, MatchParams(0.55, 0.10), EnrollParams(enabled=False),
            eval_episode_ids=["ep1"], enforce_edition=True,
        )
        self.assertEqual(iso["summary"]["voice"]["correct_ms"], 0)
        self.assertEqual(iso["summary"]["voice"]["guest_false_count"], 0)

    def test_permutation_invariance_and_tie_break(self) -> None:
        p = Profile("S1", 5000, 5000, 1, None, self._basis(4, 0))
        va = VoiceEntry("vA", "e", "m", "r", [Observation("ep0", "e", "S1", 5000, 5000, self._basis(4, 0))])
        vb = VoiceEntry("vB", "e", "m", "r", [Observation("ep0", "e", "S2", 5000, 5000, self._basis(4, 0))])
        m1 = match_profile(p, {"vA": va, "vB": vb}, "m", "r", "e", MatchParams(0.5, 0.1))
        m2 = match_profile(p, {"vB": vb, "vA": va}, "m", "r", "e", MatchParams(0.5, 0.1))
        self.assertEqual(m1, m2)
        self.assertIsNone(m1.voice_id)
        self.assertEqual(m1.reason, "ambiguous_margin")

    def test_analyze_mixed_separability(self) -> None:
        eps, labels = self._make_corpus()
        res = evaluate(eps, labels, MatchParams(0.55, 0.10), EnrollParams(enabled=False))
        report = analyze_mixed(res["rows"])
        self.assertEqual(report["pure_correct"]["count"], 3)
        self.assertEqual(report["mixed"]["count"], 1)
        self.assertEqual(report["mixed"]["merged_gt1"], 1)
        self.assertEqual(report["mixed_unmerged"]["count"], 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect")
    p_ins.add_argument("profile")
    p_ins.add_argument("--top", type=int, default=40)

    def add_match_enroll_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--profiles", required=True)
        p.add_argument("--labels", required=True)
        p.add_argument("--match-cos", type=float, default=0.50)
        p.add_argument("--match-margin", type=float, default=0.08)
        p.add_argument("--min-clean-ms", type=int, default=1000)
        p.add_argument("--enroll-min-clean-ms", type=int, default=4000)
        p.add_argument("--enroll-min-pair-cos", type=float, default=0.55)
        p.add_argument("--enroll-min-cos", type=float, default=0.60)
        p.add_argument("--enroll-min-margin", type=float, default=0.12)
        p.add_argument("--enroll-no-merged", action="store_true")

    p_ev = sub.add_parser("eval")
    add_match_enroll_args(p_ev)
    p_ev.add_argument("--episodes")
    p_ev.add_argument("--enroll", action="store_true")
    p_ev.add_argument("--reverse", action="store_true")
    p_ev.add_argument("--retry", action="store_true")
    p_ev.add_argument("--ignore-edition", action="store_true")
    p_ev.add_argument("--show-failures", action="store_true")
    p_ev.add_argument("--json-out")

    p_sw = sub.add_parser("sweep")
    add_match_enroll_args(p_sw)

    p_cmp = sub.add_parser("compare")
    add_match_enroll_args(p_cmp)

    sub.add_parser("selftest")

    args = ap.parse_args()
    if args.cmd == "inspect":
        return cmd_inspect(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "sweep":
        return cmd_sweep(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "selftest":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(VoiceEvalTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
