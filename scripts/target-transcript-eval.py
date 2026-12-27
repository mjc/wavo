#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
"""Offline one-command evaluator for target-speaker transcript selection.

Blinds AMI interruption windows before invoking the Rust replay test, validates
coverage, durations, fallback/choice consistency, and optional baseline parity,
then scores original mixture, guarded extraction, and selected transcripts with
oracle headroom, recording-clustered bootstrap CIs, runtime, and quality gates.

Run with the separator, speaker embedder and Parakeet TDT GGUF paths in
WAVO_TARGET_SEPARATOR, WAVO_TARGET_EMBEDDER and WAVO_TARGET_ASR:

    uv run scripts/target-transcript-eval.py run --cases cases.json --out-dir results --gate

Each recording in the JSON array supplies group, k (recording ID), path (absolute
16 kHz mono PCM16 WAV), turns [[start_ms, end_ms, speaker], ...] and cases
[[turn_index, target_words, competing_words], ...]. The optional --baseline
reads the previous extractor's JSONL, with g, k, i, dur, ref, other, accepted,
before, after and ms. The output report contains private transcripts.

Exit codes:
  0  success (and quality gate passed when --gate is set)
  1  quality gate failed (--gate only)
  2  harness, input, validation, baseline-parity, or subprocess failure

Subcommands:
  run      Blind cases, invoke Rust replay, validate, and score
  blind    Write blinded AMI-only cases JSON (references stripped)
  score    Validate and score an existing Rust replay JSONL
  selftest Run built-in data-free unit tests
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

EXIT_OK = 0
EXIT_GATE_FAIL = 1
EXIT_HARNESS_ERROR = 2

WORD_RE = re.compile(r"[a-z0-9]+")
STANDARD_GROUPS = ("original", "fresh", "second")
CARGO_REPLAY_CMD = (
    "cargo",
    "test",
    "--offline",
    "--release",
    "--locked",
    "--lib",
    "target_transcript_replay",
    "--",
    "--ignored",
    "--nocapture",
)
REQUIRED_RESULT_KEYS = (
    "g",
    "k",
    "i",
    "dur",
    "accepted",
    "mix",
    "separated",
    "selected",
    "choice",
    "reason",
    "extract_ms",
    "mix_ms",
    "separated_ms",
    "score_ms",
)
REQUIRED_PRIOR_KEYS = (
    "g",
    "k",
    "i",
    "dur",
    "accepted",
    "before",
    "after",
    "ref",
    "other",
    "ms",
)

CaseKey = tuple[str, str, int]
Choice = Literal["mix", "separated"]


class HarnessError(Exception):
    """Raised for invalid inputs, schema violations, parity drift, or replay failure."""


class BlindedRecording(TypedDict):
    group: str
    k: str
    path: str
    turns: list[list[int]]
    cases: list[list[int | str]]


class OpStats(TypedDict):
    windows: int
    reference_words: int
    errors: int
    substitutions: int
    deletions: int
    insertions: int
    window_wer: float | None
    target_words_matched: int
    other_speaker_matches: int
    exact_nonempty_matches: int
    empty_fp_windows: int


class PairedStats(TypedDict):
    net_errors_removed: int
    improved: int
    worsened: int
    unchanged: int
    recordings: int
    net_errors_removed_ci95: list[float]


class OracleStats(TypedDict):
    errors: int
    substitutions: int
    deletions: int
    insertions: int
    target_words_matched: int
    other_speaker_matches: int
    window_wer: float | None
    net_errors_removed_vs_mix: int
    net_errors_removed_vs_guarded: int
    gap_to_oracle_selected: int
    gap_to_oracle_guarded: int
    gap_to_oracle_mix: int
    disagreements: int
    selected_oracle_wins: int
    selected_oracle_losses: int
    selected_capture_vs_guarded: float | None
    selected_capture_vs_mix: float | None


class RuntimeStats(TypedDict):
    extract_ms_total: float
    mix_ms_total: float
    separated_ms_total: float
    score_ms_total: float
    total_ms: float
    extract_ms_median: float | None
    extract_ms_p95: float | None
    accepted_extract_ms_median: float | None
    score_ms_median: float | None
    total_ms_median: float | None
    scored_windows: int


class SliceReport(TypedDict):
    windows: int
    nonempty_ref_windows: int
    empty_ref_windows: int
    reference_words: int
    accepted: int
    abstained: int
    chose_separated: int
    chose_mix: int
    chose_mix_when_accepted: int
    separated_differs_from_mix: int
    selected_differs_from_guarded: int
    selected_differs_from_mix: int
    policies: dict[str, OpStats]
    paired: dict[str, PairedStats]
    oracle_headroom: OracleStats
    runtime: RuntimeStats


class GateCheck(TypedDict):
    name: str
    passed: bool
    metric: int | float | dict[str, int]
    threshold: str
    detail: str


class GateReport(TypedDict):
    passed: bool
    failed_checks: list[str]
    checks: list[GateCheck]


@dataclass(frozen=True)
class ExpectedCase:
    g: str
    k: str
    i: int
    dur: int
    ref: str
    other: str

    @property
    def key(self) -> CaseKey:
        return (self.g, self.k, self.i)


@dataclass(frozen=True)
class ReplayRow:
    g: str
    k: str
    i: int
    dur: int
    accepted: bool
    mix: str
    separated: str
    selected: str
    choice: Choice
    reason: str
    extract_ms: float
    mix_ms: float
    separated_ms: float
    score_ms: float
    scores: dict[str, object] | None

    @property
    def key(self) -> CaseKey:
        return (self.g, self.k, self.i)


@dataclass(frozen=True)
class PriorRow:
    g: str
    k: str
    i: int
    dur: int
    accepted: bool
    before: str
    after: str
    ref: str
    other: str
    ms: float

    @property
    def key(self) -> CaseKey:
        return (self.g, self.k, self.i)


@dataclass(frozen=True)
class ManifestData:
    blinded: list[BlindedRecording]
    expected: dict[CaseKey, ExpectedCase]
    order: list[CaseKey]
    groups: list[str]
    excluded_mix_recordings: int
    excluded_mix_cases: int


@dataclass(frozen=True)
class TextEval:
    errors: int
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    leak: int
    exact_nonempty: bool
    empty_fp: bool


@dataclass(frozen=True)
class CaseEval:
    row: ReplayRow
    exp: ExpectedCase
    nonempty_ref: bool
    ref_word_count: int
    ev_mix: TextEval
    ev_guarded: TextEval
    ev_selected: TextEval


def words(text: str) -> list[str]:
    """Normalize text identically to prior AMI evaluation scripts."""
    return WORD_RE.findall(text.lower().replace("'", "").replace("\u2019", ""))


def align(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return (errors, substitutions, deletions, insertions) with sub/del/ins tie order."""
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, r_tok in enumerate(ref, 1):
        cur = [(i, 0, i, 0)]
        for j, h_tok in enumerate(hyp, 1):
            if r_tok == h_tok:
                cur.append(prev[j - 1])
            else:
                p_sub = prev[j - 1]
                p_del = prev[j]
                p_ins = cur[-1]
                sub = (p_sub[0] + 1, p_sub[1] + 1, p_sub[2], p_sub[3])
                dele = (p_del[0] + 1, p_del[1], p_del[2] + 1, p_del[3])
                ins = (p_ins[0] + 1, p_ins[1], p_ins[2], p_ins[3] + 1)
                cur.append(min(sub, dele, ins, key=lambda x: x[0]))
        prev = cur
    return prev[-1]


def eval_text(
    ref_tokens: list[str],
    other_tokens: list[str],
    hyp_text: str,
    ref_counts: Counter[str],
    other_counts: Counter[str],
) -> TextEval:
    hyp_tokens = words(hyp_text)
    errors, subs, dels, ins = align(ref_tokens, hyp_tokens)
    hyp_counts = Counter(hyp_tokens)
    hits = sum((ref_counts & hyp_counts).values())
    leak = sum(((hyp_counts - ref_counts) & other_counts).values())
    return TextEval(
        errors=errors,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        hits=hits,
        leak=leak,
        exact_nonempty=bool(ref_tokens) and ref_tokens == hyp_tokens,
        empty_fp=(not ref_tokens) and bool(hyp_tokens),
    )


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def bootstrap_ci(
    by_recording: dict[str, int],
    n_resamples: int,
    seed: int,
) -> list[float]:
    if not by_recording:
        return [0.0, 0.0]
    vals = [float(by_recording[k]) for k in sorted(by_recording)]
    if all(v == 0.0 for v in vals):
        return [0.0, 0.0]
    if n_resamples <= 0:
        raise HarnessError(f"bootstrap sample count must be positive, got {n_resamples}")
    rng = random.Random(seed)
    n = len(vals)
    choices = rng.choices
    totals = [sum(choices(vals, k=n)) for _ in range(n_resamples)]
    lo = percentile(totals, 2.5)
    hi = percentile(totals, 97.5)
    if lo is None or hi is None:
        return [0.0, 0.0]
    return [lo, hi]


def _as_dict(value: object, ctx: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise HarnessError(f"{ctx}: expected JSON object")
    out: dict[str, object] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise HarnessError(f"{ctx}: expected string object keys")
        out[k] = v
    return out


def _as_str(value: object, ctx: str, *, nonempty: bool = False) -> str:
    if not isinstance(value, str):
        raise HarnessError(f"{ctx}: expected string")
    if nonempty and not value:
        raise HarnessError(f"{ctx}: must be non-empty")
    return value


def _as_int(value: object, ctx: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HarnessError(f"{ctx}: expected integer")
    if min_value is not None and value < min_value:
        raise HarnessError(f"{ctx}: must be >= {min_value}, got {value}")
    return value


def _as_bool(value: object, ctx: str) -> bool:
    if not isinstance(value, bool):
        raise HarnessError(f"{ctx}: expected boolean")
    return value


def _as_nonneg_float(value: object, ctx: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HarnessError(f"{ctx}: expected number")
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise HarnessError(f"{ctx}: must be finite and >= 0, got {value!r}")
    return fv


def _validate_json_finite(value: object, ctx: str) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HarnessError(f"{ctx}: non-finite float {value!r}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_json_finite(item, f"{ctx}[{idx}]")
    elif isinstance(value, dict):
        for k, v in value.items():
            _validate_json_finite(v, f"{ctx}.{k}")


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessError(f"failed to read JSON {path}: {exc}") from exc


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HarnessError(f"failed to read JSONL {path}: {exc}") from exc
    rows: list[dict[str, object]] = []
    for lineno, line in enumerate(raw.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise HarnessError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        rows.append(_as_dict(obj, f"{path}:{lineno}"))
    return rows


def load_manifest(path: Path) -> ManifestData:
    """Load labeled cases manifest, separate AMI rows, and prepare blinded JSON."""
    raw = _read_json(path)
    if not isinstance(raw, list):
        raise HarnessError(f"{path}: expected top-level JSON array")

    blinded: list[BlindedRecording] = []
    expected: dict[CaseKey, ExpectedCase] = {}
    order: list[CaseKey] = []
    seen_recordings: set[tuple[str, str]] = set()
    groups_seen: set[str] = set()
    excluded_mix_recordings = 0
    excluded_mix_cases = 0

    for entry_idx, item in enumerate(raw):
        ctx = f"{path}[{entry_idx}]"
        entry = _as_dict(item, ctx)
        group = _as_str(entry.get("group"), f"{ctx}.group", nonempty=True)
        if group == "all":
            raise HarnessError(f"{ctx}: all is reserved for the aggregate")
        raw_cases = entry.get("cases")
        if not isinstance(raw_cases, list):
            raise HarnessError(f"{ctx}.cases: expected array")
        if group == "mix":
            excluded_mix_recordings += 1
            excluded_mix_cases += len(raw_cases)
            continue

        k = _as_str(entry.get("k"), f"{ctx}.k", nonempty=True)
        rec_key = (group, k)
        if rec_key in seen_recordings:
            raise HarnessError(f"{ctx}: duplicate recording ({group}, {k})")
        seen_recordings.add(rec_key)
        groups_seen.add(group)

        rec_path = _as_str(entry.get("path"), f"{ctx}.path", nonempty=True)
        raw_turns = entry.get("turns")
        if not isinstance(raw_turns, list) or not raw_turns:
            raise HarnessError(f"{ctx}.turns: expected non-empty array")

        turns: list[list[int]] = []
        for t_idx, t_item in enumerate(raw_turns):
            t_ctx = f"{ctx}.turns[{t_idx}]"
            if not isinstance(t_item, list) or len(t_item) != 3:
                raise HarnessError(f"{t_ctx}: expected [start_ms, end_ms, speaker]")
            start_ms = _as_int(t_item[0], f"{t_ctx}[0]", min_value=0)
            end_ms = _as_int(t_item[1], f"{t_ctx}[1]", min_value=0)
            speaker = _as_int(t_item[2], f"{t_ctx}[2]", min_value=0)
            if max(end_ms, speaker) > 0xFFFFFFFF:
                raise HarnessError(f"{t_ctx}: turn values exceed u32")
            if end_ms <= start_ms:
                raise HarnessError(f"{t_ctx}: end_ms ({end_ms}) must exceed start_ms ({start_ms})")
            turns.append([start_ms, end_ms, speaker])

        blind_cases: list[list[int | str]] = []
        seen_turns: set[int] = set()
        for c_idx, c_item in enumerate(raw_cases):
            c_ctx = f"{ctx}.cases[{c_idx}]"
            if not isinstance(c_item, list) or len(c_item) != 3:
                raise HarnessError(f"{c_ctx}: expected [turn_index, ref, other]")
            turn_idx = _as_int(c_item[0], f"{c_ctx}[0]", min_value=0)
            if turn_idx >= len(turns):
                raise HarnessError(f"{c_ctx}[0]: turn index {turn_idx} out of range (len={len(turns)})")
            if turn_idx in seen_turns:
                raise HarnessError(f"{c_ctx}[0]: duplicate turn index {turn_idx} in ({group}, {k})")
            seen_turns.add(turn_idx)
            ref = _as_str(c_item[1], f"{c_ctx}[1]")
            other = _as_str(c_item[2], f"{c_ctx}[2]")
            start_ms, end_ms, _ = turns[turn_idx]
            dur = end_ms - start_ms
            case_key = (group, k, turn_idx)
            if case_key in expected:
                raise HarnessError(f"{c_ctx}: duplicate case key {case_key}")
            expected[case_key] = ExpectedCase(
                g=group,
                k=k,
                i=turn_idx,
                dur=dur,
                ref=ref,
                other=other,
            )
            order.append(case_key)
            blind_cases.append([turn_idx, "", ""])

        blinded.append(
            {
                "group": group,
                "k": k,
                "path": rec_path,
                "turns": turns,
                "cases": blind_cases,
            }
        )

    if not expected:
        raise HarnessError(f"{path}: no labeled AMI cases found")

    groups = [g for g in STANDARD_GROUPS if g in groups_seen]
    groups.extend(sorted(g for g in groups_seen if g not in STANDARD_GROUPS))
    return ManifestData(
        blinded=blinded,
        expected=expected,
        order=order,
        groups=groups,
        excluded_mix_recordings=excluded_mix_recordings,
        excluded_mix_cases=excluded_mix_cases,
    )


def verify_blinded(blinded: list[BlindedRecording]) -> None:
    """Confirm no reference text or synthetic mix group remains before Rust sees cases."""
    for idx, rec in enumerate(blinded):
        if rec["group"] == "mix":
            raise HarnessError(f"blinded[{idx}]: synthetic mix group leaked")
        for c_idx, case in enumerate(rec["cases"]):
            if len(case) != 3 or case[1] != "" or case[2] != "":
                raise HarnessError(f"blinded[{idx}].cases[{c_idx}]: reference text not stripped")


def write_blinded(manifest: ManifestData, out_path: Path) -> None:
    verify_blinded(manifest.blinded)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(manifest.blinded, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_replay_results(path: Path, manifest: ManifestData) -> dict[CaseKey, ReplayRow]:
    """Validate Rust replay JSONL against manifest coverage, durations, and consistency."""
    raw_rows = _read_jsonl(path)
    if not raw_rows:
        raise HarnessError(f"{path}: replay output is empty")

    rows: dict[CaseKey, ReplayRow] = {}
    for idx, obj in enumerate(raw_rows):
        ctx = f"{path}[{idx}]"
        missing_keys = [k for k in REQUIRED_RESULT_KEYS if k not in obj]
        if missing_keys:
            raise HarnessError(f"{ctx}: missing required keys {missing_keys}")

        g = _as_str(obj["g"], f"{ctx}.g", nonempty=True)
        if g == "mix":
            raise HarnessError(f"{ctx}: unexpected synthetic mix row in replay output")
        k = _as_str(obj["k"], f"{ctx}.k", nonempty=True)
        i = _as_int(obj["i"], f"{ctx}.i", min_value=0)
        key: CaseKey = (g, k, i)
        if key in rows:
            raise HarnessError(f"{ctx}: duplicate case key {key}")

        dur = _as_int(obj["dur"], f"{ctx}.dur", min_value=1)
        accepted = _as_bool(obj["accepted"], f"{ctx}.accepted")
        mix = _as_str(obj["mix"], f"{ctx}.mix")
        separated = _as_str(obj["separated"], f"{ctx}.separated")
        selected = _as_str(obj["selected"], f"{ctx}.selected")
        choice_raw = _as_str(obj["choice"], f"{ctx}.choice", nonempty=True)
        if choice_raw == "mix":
            choice: Choice = "mix"
        elif choice_raw == "separated":
            choice = "separated"
        else:
            raise HarnessError(f"{ctx}.choice: expected 'mix' or 'separated', got {choice_raw!r}")
        reason = _as_str(obj["reason"], f"{ctx}.reason")

        extract_ms = _as_nonneg_float(obj["extract_ms"], f"{ctx}.extract_ms")
        mix_ms = _as_nonneg_float(obj["mix_ms"], f"{ctx}.mix_ms")
        separated_ms = _as_nonneg_float(obj["separated_ms"], f"{ctx}.separated_ms")
        score_ms = _as_nonneg_float(obj["score_ms"], f"{ctx}.score_ms")

        scores_obj = obj.get("scores")
        scores: dict[str, object] | None
        if scores_obj is None:
            scores = None
        else:
            scores = _as_dict(scores_obj, f"{ctx}.scores")
            _validate_json_finite(scores, f"{ctx}.scores")

        if not accepted:
            if separated != mix:
                raise HarnessError(
                    f"{ctx} ({key}): abstained row must fall back (separated == mix)"
                )
            if choice != "mix":
                raise HarnessError(
                    f"{ctx} ({key}): abstained row must choose 'mix', got {choice!r}"
                )
        if choice == "mix" and selected != mix:
            raise HarnessError(
                f"{ctx} ({key}): choice is 'mix' but selected != mix"
            )
        if choice == "separated" and selected != separated:
            raise HarnessError(
                f"{ctx} ({key}): choice is 'separated' but selected != separated"
            )

        rows[key] = ReplayRow(
            g=g,
            k=k,
            i=i,
            dur=dur,
            accepted=accepted,
            mix=mix,
            separated=separated,
            selected=selected,
            choice=choice,
            reason=reason,
            extract_ms=extract_ms,
            mix_ms=mix_ms,
            separated_ms=separated_ms,
            score_ms=score_ms,
            scores=scores,
        )

    expected_keys = set(manifest.expected)
    actual_keys = set(rows)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise HarnessError(
            f"{path}: case coverage mismatch: missing={len(missing)} {missing[:5]}, "
            f"extra={len(extra)} {extra[:5]}"
        )

    for key in manifest.order:
        exp = manifest.expected[key]
        row = rows[key]
        if row.dur != exp.dur:
            raise HarnessError(
                f"{path} ({key}): duration mismatch: expected {exp.dur} ms, got {row.dur} ms"
            )

    return rows


def load_prior_results(
    path: Path,
    manifest: ManifestData,
) -> tuple[dict[CaseKey, PriorRow], int]:
    """Load frozen prior result.jsonl (excluding mix rows) and validate against manifest."""
    raw_rows = _read_jsonl(path)
    if not raw_rows:
        raise HarnessError(f"{path}: baseline JSONL is empty")

    prior: dict[CaseKey, PriorRow] = {}
    excluded_mix = 0
    for idx, obj in enumerate(raw_rows):
        ctx = f"{path}[{idx}]"
        g = _as_str(obj.get("g"), f"{ctx}.g", nonempty=True)
        if g == "mix":
            excluded_mix += 1
            continue
        missing_keys = [k for k in REQUIRED_PRIOR_KEYS if k not in obj]
        if missing_keys:
            raise HarnessError(f"{ctx}: missing baseline keys {missing_keys}")

        k = _as_str(obj["k"], f"{ctx}.k", nonempty=True)
        i = _as_int(obj["i"], f"{ctx}.i", min_value=0)
        key: CaseKey = (g, k, i)
        if key in prior:
            raise HarnessError(f"{ctx}: duplicate baseline case key {key}")

        dur = _as_int(obj["dur"], f"{ctx}.dur", min_value=1)
        accepted = _as_bool(obj["accepted"], f"{ctx}.accepted")
        before = _as_str(obj["before"], f"{ctx}.before")
        after = _as_str(obj["after"], f"{ctx}.after")
        ref = _as_str(obj["ref"], f"{ctx}.ref")
        other = _as_str(obj["other"], f"{ctx}.other")
        ms = _as_nonneg_float(obj["ms"], f"{ctx}.ms")

        if not accepted and after != before:
            raise HarnessError(
                f"{ctx} ({key}): baseline abstention has after != before"
            )

        prior[key] = PriorRow(
            g=g,
            k=k,
            i=i,
            dur=dur,
            accepted=accepted,
            before=before,
            after=after,
            ref=ref,
            other=other,
            ms=ms,
        )

    expected_keys = set(manifest.expected)
    actual_keys = set(prior)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise HarnessError(
            f"{path}: baseline coverage mismatch: missing={len(missing)} {missing[:5]}, "
            f"extra={len(extra)} {extra[:5]}"
        )

    for key in manifest.order:
        exp = manifest.expected[key]
        row = prior[key]
        if row.dur != exp.dur:
            raise HarnessError(
                f"{path} ({key}): baseline duration mismatch: expected {exp.dur}, got {row.dur}"
            )
        if row.ref != exp.ref:
            raise HarnessError(f"{path} ({key}): baseline ref text differs from manifest")
        if row.other != exp.other:
            raise HarnessError(f"{path} ({key}): baseline other text differs from manifest")

    return prior, excluded_mix


def verify_baseline_parity(
    manifest: ManifestData,
    replay: dict[CaseKey, ReplayRow],
    prior: dict[CaseKey, PriorRow],
) -> None:
    """Compare selectors only when both candidate transcripts are unchanged."""
    for key in manifest.order:
        candidate, frozen = replay[key], prior[key]
        for field, actual, expected in (
            ("mix", candidate.mix, frozen.before),
            ("accepted", candidate.accepted, frozen.accepted),
            ("separated", candidate.separated, frozen.after),
        ):
            if actual != expected:
                raise HarnessError(f"{key}: {field} differs from frozen baseline")


def _summarize_ops(evals: list[TextEval], ref_words: int) -> OpStats:
    errors = sum(e.errors for e in evals)
    return {
        "windows": len(evals),
        "reference_words": ref_words,
        "errors": errors,
        "substitutions": sum(e.substitutions for e in evals),
        "deletions": sum(e.deletions for e in evals),
        "insertions": sum(e.insertions for e in evals),
        "window_wer": (errors / ref_words) if ref_words > 0 else None,
        "target_words_matched": sum(e.hits for e in evals),
        "other_speaker_matches": sum(e.leak for e in evals),
        "exact_nonempty_matches": sum(1 for e in evals if e.exact_nonempty),
        "empty_fp_windows": sum(1 for e in evals if e.empty_fp),
    }


def _summarize_paired(
    items: list[tuple[str, int, int]],
    n_resamples: int,
    seed: int,
) -> PairedStats:
    """Compare (recording_k, cand_edits, base_edits); net_errors_removed = base - cand."""
    improved = 0
    worsened = 0
    unchanged = 0
    by_recording: dict[str, int] = {}
    for rec_k, cand_err, base_err in items:
        removed = base_err - cand_err
        by_recording[rec_k] = by_recording.get(rec_k, 0) + removed
        if cand_err < base_err:
            improved += 1
        elif cand_err > base_err:
            worsened += 1
        else:
            unchanged += 1
    return {
        "net_errors_removed": sum(by_recording.values()),
        "improved": improved,
        "worsened": worsened,
        "unchanged": unchanged,
        "recordings": len(by_recording),
        "net_errors_removed_ci95": bootstrap_ci(by_recording, n_resamples, seed),
    }


def _summarize_runtime(rows: list[ReplayRow]) -> RuntimeStats:
    ext = [r.extract_ms for r in rows]
    mix = [r.mix_ms for r in rows]
    sep = [r.separated_ms for r in rows]
    scr = [r.score_ms for r in rows]
    tot = [r.extract_ms + r.mix_ms + r.separated_ms + r.score_ms for r in rows]
    acc_ext = [r.extract_ms for r in rows if r.accepted]
    return {
        "extract_ms_total": sum(ext),
        "mix_ms_total": sum(mix),
        "separated_ms_total": sum(sep),
        "score_ms_total": sum(scr),
        "total_ms": sum(tot),
        "extract_ms_median": percentile(ext, 50.0),
        "extract_ms_p95": percentile(ext, 95.0),
        "accepted_extract_ms_median": percentile(acc_ext, 50.0),
        "score_ms_median": percentile(scr, 50.0),
        "total_ms_median": percentile(tot, 50.0),
        "scored_windows": sum(1 for v in scr if v > 0.0),
    }


def _score_slice(
    case_evals: list[CaseEval],
    n_resamples: int,
    seed: int,
) -> SliceReport:
    rows = [c.row for c in case_evals]
    ref_words = sum(c.ref_word_count for c in case_evals)
    mix_evals: list[TextEval] = []
    guarded_evals: list[TextEval] = []
    selected_evals: list[TextEval] = []
    oracle_evals: list[TextEval] = []

    disagreements = 0
    oracle_wins = 0
    oracle_losses = 0

    for c in case_evals:
        mix_evals.append(c.ev_mix)
        guarded_evals.append(c.ev_guarded)
        selected_evals.append(c.ev_selected)
        if c.ev_guarded.errors < c.ev_mix.errors:
            oracle_evals.append(c.ev_guarded)
            disagreements += 1
            if c.row.choice == "separated":
                oracle_wins += 1
            else:
                oracle_losses += 1
        elif c.ev_mix.errors < c.ev_guarded.errors:
            oracle_evals.append(c.ev_mix)
            disagreements += 1
            if c.row.choice == "mix":
                oracle_wins += 1
            else:
                oracle_losses += 1
        else:
            oracle_evals.append(c.ev_mix)

    mix_ops = _summarize_ops(mix_evals, ref_words)
    grd_ops = _summarize_ops(guarded_evals, ref_words)
    sel_ops = _summarize_ops(selected_evals, ref_words)
    ora_ops = _summarize_ops(oracle_evals, ref_words)

    paired: dict[str, PairedStats] = {
        "selected_vs_mix": _summarize_paired(
            [(c.exp.k, c.ev_selected.errors, c.ev_mix.errors) for c in case_evals],
            n_resamples,
            seed,
        ),
        "selected_vs_guarded": _summarize_paired(
            [(c.exp.k, c.ev_selected.errors, c.ev_guarded.errors) for c in case_evals],
            n_resamples,
            seed,
        ),
        "guarded_vs_mix": _summarize_paired(
            [(c.exp.k, c.ev_guarded.errors, c.ev_mix.errors) for c in case_evals],
            n_resamples,
            seed,
        ),
    }

    denom_grd = grd_ops["errors"] - ora_ops["errors"]
    denom_mix = mix_ops["errors"] - ora_ops["errors"]
    oracle_headroom: OracleStats = {
        "errors": ora_ops["errors"],
        "substitutions": ora_ops["substitutions"],
        "deletions": ora_ops["deletions"],
        "insertions": ora_ops["insertions"],
        "target_words_matched": ora_ops["target_words_matched"],
        "other_speaker_matches": ora_ops["other_speaker_matches"],
        "window_wer": ora_ops["window_wer"],
        "net_errors_removed_vs_mix": mix_ops["errors"] - ora_ops["errors"],
        "net_errors_removed_vs_guarded": grd_ops["errors"] - ora_ops["errors"],
        "gap_to_oracle_selected": sel_ops["errors"] - ora_ops["errors"],
        "gap_to_oracle_guarded": grd_ops["errors"] - ora_ops["errors"],
        "gap_to_oracle_mix": mix_ops["errors"] - ora_ops["errors"],
        "disagreements": disagreements,
        "selected_oracle_wins": oracle_wins,
        "selected_oracle_losses": oracle_losses,
        "selected_capture_vs_guarded": (
            (grd_ops["errors"] - sel_ops["errors"]) / denom_grd if denom_grd > 0 else None
        ),
        "selected_capture_vs_mix": (
            (mix_ops["errors"] - sel_ops["errors"]) / denom_mix if denom_mix > 0 else None
        ),
    }

    nonempty_count = sum(1 for c in case_evals if c.nonempty_ref)
    return {
        "windows": len(rows),
        "nonempty_ref_windows": nonempty_count,
        "empty_ref_windows": len(rows) - nonempty_count,
        "reference_words": ref_words,
        "accepted": sum(1 for r in rows if r.accepted),
        "abstained": sum(1 for r in rows if not r.accepted),
        "chose_separated": sum(1 for r in rows if r.choice == "separated"),
        "chose_mix": sum(1 for r in rows if r.choice == "mix"),
        "chose_mix_when_accepted": sum(1 for r in rows if r.accepted and r.choice == "mix"),
        "separated_differs_from_mix": sum(1 for r in rows if r.separated != r.mix),
        "selected_differs_from_guarded": sum(1 for r in rows if r.selected != r.separated),
        "selected_differs_from_mix": sum(1 for r in rows if r.selected != r.mix),
        "policies": {
            "mix": mix_ops,
            "guarded": grd_ops,
            "selected": sel_ops,
        },
        "paired": paired,
        "oracle_headroom": oracle_headroom,
        "runtime": _summarize_runtime(rows),
    }


def evaluate_gate(groups: dict[str, dict[str, SliceReport]], group_names: list[str]) -> GateReport:
    """Apply automated quality gates against regressions and non-gains on nonempty refs."""
    all_ops = groups["all"]["all_windows"]["policies"]
    speech = groups["all"]["nonempty_ref"]
    empty = groups["all"]["empty_ref"]["policies"]
    checks: list[GateCheck] = []

    def check(name: str, value: float, relation: str, limit: float) -> None:
        comparisons = {"<": value < limit, "<=": value <= limit, ">=": value >= limit, ">": value > limit}
        checks.append({
            "name": name, "passed": comparisons[relation], "metric": value,
            "threshold": f"{relation} {limit}", "detail": f"observed {value}",
        })

    ne = speech["policies"]
    for policy in ("mix", "guarded"):
        for metric, label in (("errors", "edits"), ("deletions", "deletions"),
                              ("other_speaker_matches", "leakage")):
            check(f"selected_{label}_le_{policy}_all",
                  all_ops["selected"][metric], "<=", all_ops[policy][metric])
        check(f"selected_edits_lt_{policy}_nonempty",
              ne["selected"]["errors"], "<", ne[policy]["errors"])

    check("selected_beats_mix_nonempty_ci95",
          speech["paired"]["selected_vs_mix"]["net_errors_removed_ci95"][0], ">", 0)
    check("selected_leakage_le_guarded_nonempty",
          ne["selected"]["other_speaker_matches"], "<=", ne["guarded"]["other_speaker_matches"])
    check("selected_target_matches_ge_guarded_nonempty",
          ne["selected"]["target_words_matched"], ">=", ne["guarded"]["target_words_matched"])
    check("selected_empty_fp_le_guarded",
          empty["selected"]["empty_fp_windows"], "<=", empty["guarded"]["empty_fp_windows"])

    group_regressions: dict[str, int] = {}
    for g in group_names:
        gs = groups[g]["all_windows"]
        sel_err = gs["policies"]["selected"]["errors"]
        grd_err = gs["policies"]["guarded"]["errors"]
        if sel_err > grd_err:
            group_regressions[g] = sel_err - grd_err
    checks.append(
        {
            "name": "selected_no_group_edit_regression_vs_guarded",
            "passed": not group_regressions,
            "metric": group_regressions,
            "threshold": "none",
            "detail": (
                "no group regressed vs guarded"
                if not group_regressions
                else f"regressions={group_regressions}"
            ),
        }
    )

    failed = [c["name"] for c in checks if not c["passed"]]
    return {
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
    }


def _ops_dict(ev: TextEval) -> dict[str, int]:
    return {
        "errors": ev.errors,
        "substitutions": ev.substitutions,
        "deletions": ev.deletions,
        "insertions": ev.insertions,
        "target_words_matched": ev.hits,
        "other_speaker_matches": ev.leak,
    }


def build_report(
    manifest: ManifestData,
    replay: dict[CaseKey, ReplayRow],
    *,
    prior: dict[CaseKey, PriorRow] | None = None,
    excluded_prior_mix_rows: int = 0,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 0,
    wall_seconds: float | None = None,
) -> dict[str, object]:
    """Build full machine-readable evaluation report for all policies and groups."""
    if prior is not None:
        verify_baseline_parity(manifest, replay, prior)

    case_evals: list[CaseEval] = []
    public_cases: list[dict[str, object]] = []

    for key in manifest.order:
        exp = manifest.expected[key]
        row = replay[key]
        ref_tokens = words(exp.ref)
        other_tokens = words(exp.other)
        ref_counts = Counter(ref_tokens)
        other_counts = Counter(other_tokens)
        ev_mix = eval_text(ref_tokens, other_tokens, row.mix, ref_counts, other_counts)
        ev_grd = eval_text(ref_tokens, other_tokens, row.separated, ref_counts, other_counts)
        ev_sel = ev_grd if row.choice == "separated" else ev_mix

        if ev_grd.errors < ev_mix.errors:
            oracle_best = "separated"
            oracle_err = ev_grd.errors
        elif ev_mix.errors < ev_grd.errors:
            oracle_best = "mix"
            oracle_err = ev_mix.errors
        else:
            oracle_best = "tie"
            oracle_err = ev_mix.errors

        pub: dict[str, object] = {
            "g": exp.g,
            "k": exp.k,
            "i": exp.i,
            "dur": row.dur,
            "accepted": row.accepted,
            "choice": row.choice,
            "reason": row.reason,
            "nonempty_ref": bool(ref_tokens),
            "ref_word_count": len(ref_tokens),
            "ref": exp.ref,
            "other": exp.other,
            "mix": row.mix,
            "separated": row.separated,
            "selected": row.selected,
            "ops": {
                "mix": _ops_dict(ev_mix),
                "guarded": _ops_dict(ev_grd),
                "selected": _ops_dict(ev_sel),
            },
            "delta_vs_mix": ev_sel.errors - ev_mix.errors,
            "delta_vs_guarded": ev_sel.errors - ev_grd.errors,
            "guarded_delta_vs_mix": ev_grd.errors - ev_mix.errors,
            "oracle_best": oracle_best,
            "oracle_errors": oracle_err,
            "timing": {
                "extract_ms": row.extract_ms,
                "mix_ms": row.mix_ms,
                "separated_ms": row.separated_ms,
                "score_ms": row.score_ms,
                "total_ms": row.extract_ms + row.mix_ms + row.separated_ms + row.score_ms,
            },
        }
        if row.scores is not None:
            pub["scores"] = row.scores

        case_evals.append(
            CaseEval(
                row=row,
                exp=exp,
                nonempty_ref=bool(ref_tokens),
                ref_word_count=len(ref_tokens),
                ev_mix=ev_mix,
                ev_guarded=ev_grd,
                ev_selected=ev_sel,
            )
        )
        public_cases.append(pub)

    groups_out: dict[str, dict[str, SliceReport]] = {}
    for g in (*manifest.groups, "all"):
        g_evals = [c for c in case_evals if g == "all" or c.exp.g == g]
        ne_evals = [c for c in g_evals if c.nonempty_ref]
        em_evals = [c for c in g_evals if not c.nonempty_ref]
        groups_out[g] = {
            "all_windows": _score_slice(g_evals, bootstrap_samples, bootstrap_seed),
            "nonempty_ref": _score_slice(ne_evals, bootstrap_samples, bootstrap_seed),
            "empty_ref": _score_slice(em_evals, bootstrap_samples, bootstrap_seed),
        }

    gate = evaluate_gate(groups_out, manifest.groups)

    baseline_summary: dict[str, object] | None = None
    if prior is not None:
        baseline_summary = {
            "mix_parity": "exact",
            "excluded_mix_rows": excluded_prior_mix_rows,
            "guarded_parity": "exact",
        }

    return {
        "schema_version": 1,
        "coverage": {
            "ami_recordings": len(manifest.blinded),
            "ami_windows": len(manifest.order),
            "groups": {
                g: groups_out[g]["all_windows"]["windows"] for g in manifest.groups
            },
            "excluded_mix_recordings": manifest.excluded_mix_recordings,
            "excluded_mix_cases": manifest.excluded_mix_cases,
            "normalization": "lowercase [a-z0-9]+ with ASCII/Unicode apostrophes stripped",
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_cluster": "recording_k",
        },
        "wall_seconds": wall_seconds,
        "baseline_parity": baseline_summary,
        "groups": groups_out,
        "gate": gate,
        "per_case": public_cases,
    }


def _fmt_wer(wer: float | None) -> str:
    return "-" if wer is None else f"{wer:.3f}"


def _fmt_ms(ms: float | None) -> str:
    return "-" if ms is None else f"{ms:.1f}ms"


def format_summary(report: dict[str, object]) -> str:
    """Keep individual cases in the JSON report."""
    cov = report["coverage"]
    groups = report["groups"]
    gate = report["gate"]
    baseline = report["baseline_parity"]
    wall = report["wall_seconds"]
    assert isinstance(cov, dict)
    assert isinstance(groups, dict)
    assert isinstance(gate, dict)

    lines: list[str] = []
    lines.append(
        f"AMI windows: {cov['ami_windows']} across {cov['ami_recordings']} group-recordings "
        f"(excluded mix: {cov['excluded_mix_recordings']} entries / {cov['excluded_mix_cases']} cases)"
    )
    if baseline is not None:
        assert isinstance(baseline, dict)
        lines.append(
            f"Both candidates match the baseline (excluded mix rows: {baseline['excluded_mix_rows']})"
        )

    lines.append("")
    lines.append("Group    Slice     N   Acc  Sep  Policy    Err  Sub  Del  Ins   WER   Hit  Leak  EFP")
    for g in (*[k for k in groups if k != "all"], "all"):
        g_data = groups[g]
        assert isinstance(g_data, dict)
        for sl_name, sl_label in (("all_windows", "all"), ("nonempty_ref", "nonempty"), ("empty_ref", "empty")):
            if g != "all" and sl_name != "all_windows":
                continue
            sl = g_data[sl_name]
            assert isinstance(sl, dict)
            pols = sl["policies"]
            for pol_name in ("mix", "guarded", "selected"):
                p = pols[pol_name]
                lines.append(
                    f"{g:<8} {sl_label:<8} {sl['windows']:>3} {sl['accepted']:>4} {sl['chose_separated']:>4}  "
                    f"{pol_name:<8} {p['errors']:>4} {p['substitutions']:>4} {p['deletions']:>4} {p['insertions']:>4} "
                    f"{_fmt_wer(p['window_wer']):>6} {p['target_words_matched']:>4} {p['other_speaker_matches']:>5} "
                    f"{p['empty_fp_windows']:>4}"
                )

    all_w = groups["all"]["all_windows"]
    all_ne = groups["all"]["nonempty_ref"]
    lines.append("")
    for label, sl in (("all", all_w), ("nonempty", all_ne)):
        ora = sl["oracle_headroom"]
        p_sm = sl["paired"]["selected_vs_mix"]
        p_sg = sl["paired"]["selected_vs_guarded"]
        p_gm = sl["paired"]["guarded_vs_mix"]
        lines.append(
            f"Paired ({label}): "
            f"sel-vs-mix removed={p_sm['net_errors_removed']} CI95=[{p_sm['net_errors_removed_ci95'][0]:.1f},{p_sm['net_errors_removed_ci95'][1]:.1f}] "
            f"(+{p_sm['improved']}/-{p_sm['worsened']}/={p_sm['unchanged']}, rec={p_sm['recordings']}); "
            f"sel-vs-grd removed={p_sg['net_errors_removed']} CI95=[{p_sg['net_errors_removed_ci95'][0]:.1f},{p_sg['net_errors_removed_ci95'][1]:.1f}] "
            f"(+{p_sg['improved']}/-{p_sg['worsened']}/={p_sg['unchanged']}); "
            f"grd-vs-mix removed={p_gm['net_errors_removed']} CI95=[{p_gm['net_errors_removed_ci95'][0]:.1f},{p_gm['net_errors_removed_ci95'][1]:.1f}]"
        )
        lines.append(
            f"Oracle ({label}): err={ora['errors']} gap(sel/grd/mix)="
            f"{ora['gap_to_oracle_selected']}/{ora['gap_to_oracle_guarded']}/{ora['gap_to_oracle_mix']} "
            f"disagreements={ora['disagreements']} sel_wins={ora['selected_oracle_wins']} sel_losses={ora['selected_oracle_losses']}"
        )

    rt = all_w["runtime"]
    wall_txt = f" wall={wall:.2f}s" if isinstance(wall, (int, float)) else ""
    lines.append(
        f"Runtime: extract={rt['extract_ms_total']/1000.0:.2f}s (med={_fmt_ms(rt['extract_ms_median'])}, "
        f"p95={_fmt_ms(rt['extract_ms_p95'])}, acc_med={_fmt_ms(rt['accepted_extract_ms_median'])}) "
        f"mix={rt['mix_ms_total']/1000.0:.2f}s sep={rt['separated_ms_total']/1000.0:.2f}s "
        f"score={rt['score_ms_total']/1000.0:.2f}s (scored={rt['scored_windows']}){wall_txt}"
    )

    gate_status = "PASS" if gate["passed"] else "FAIL"
    lines.append(f"Gate: {gate_status} ({len(gate['checks']) - len(gate['failed_checks'])}/{len(gate['checks'])} passed)")
    if gate["failed_checks"]:
        for check in gate["checks"]:
            if not check["passed"]:
                lines.append(f"  FAIL {check['name']}: {check['detail']} (expected {check['threshold']})")

    return "\n".join(lines) + "\n"


def _resolve_model_path(cli_value: Path | None, env_name: str) -> Path:
    if cli_value is not None:
        resolved = cli_value.expanduser().resolve()
    else:
        raw_env = os.environ.get(env_name, "").strip()
        if not raw_env:
            raise HarnessError(f"missing required model path: set {env_name} or pass option")
        resolved = Path(raw_env).expanduser().resolve()
    if not resolved.is_file():
        raise HarnessError(f"model file does not exist for {env_name}: {resolved}")
    return resolved


def run_replay(
    manifest: ManifestData,
    out_dir: Path,
    *,
    separator: Path | None,
    embedder: Path | None,
    asr: Path | None,
    repo_dir: Path,
) -> tuple[Path, float]:
    sep_path = _resolve_model_path(separator, "WAVO_TARGET_SEPARATOR")
    emb_path = _resolve_model_path(embedder, "WAVO_TARGET_EMBEDDER")
    asr_path = _resolve_model_path(asr, "WAVO_TARGET_ASR")

    resolved_out = out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    blinded_path = resolved_out / "blinded_cases.json"
    replay_path = resolved_out / "replay.jsonl"

    write_blinded(manifest, blinded_path)
    if replay_path.exists():
        replay_path.unlink()

    env = dict(os.environ)
    env["WAVO_TARGET_CASES"] = str(blinded_path)
    env["WAVO_TARGET_OUTPUT"] = str(replay_path)
    env["WAVO_TARGET_SEPARATOR"] = str(sep_path)
    env["WAVO_TARGET_EMBEDDER"] = str(emb_path)
    env["WAVO_TARGET_ASR"] = str(asr_path)

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            CARGO_REPLAY_CMD,
            cwd=str(repo_dir.resolve()),
            env=env,
            check=False,
        )
    except OSError as exc:
        raise HarnessError(f"failed to invoke cargo replay command: {exc}") from exc
    wall_seconds = time.monotonic() - t0
    if proc.returncode != 0:
        raise HarnessError(f"Rust replay failed with exit code {proc.returncode}")
    if not replay_path.is_file():
        raise HarnessError(f"Rust replay did not write output file: {replay_path}")

    return replay_path, wall_seconds


def score_existing(
    manifest: ManifestData,
    results_path: Path,
    *,
    out_dir: Path | None,
    prior: dict[CaseKey, PriorRow] | None,
    excluded_prior_mix: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    gate: bool,
    emit_json: bool,
    wall_seconds: float | None = None,
) -> int:
    replay = load_replay_results(results_path, manifest)
    report = build_report(
        manifest, replay, prior=prior, excluded_prior_mix_rows=excluded_prior_mix,
        bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed, wall_seconds=wall_seconds,
    )
    json_text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    summary = format_summary(report)

    if out_dir is not None:
        resolved_out = out_dir.resolve()
        resolved_out.mkdir(parents=True, exist_ok=True)
        (resolved_out / "report.json").write_text(json_text, encoding="utf-8")
        (resolved_out / "summary.txt").write_text(summary, encoding="utf-8")

    print(json_text if emit_json else summary, end="")
    gate_report = report["gate"]
    assert isinstance(gate_report, dict)
    if gate and not gate_report["passed"]:
        return EXIT_GATE_FAIL
    return EXIT_OK


def _make_synth_fixture() -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Build synthetic AMI + mix manifest, valid winning replay, and matching prior."""
    cases = [
        {
            "group": "original",
            "k": "R1",
            "path": "/nonexistent/R1.wav",
            "turns": [[0, 500, 0], [500, 1200, 1]],
            "cases": [[0, "hello world", "noise one"], [1, "yes okay", "bad"]],
        },
        {
            "group": "fresh",
            "k": "R2",
            "path": "/nonexistent/R2.wav",
            "turns": [[100, 600, 0]],
            "cases": [[0, "thank you", "other guy"]],
        },
        {
            "group": "second",
            "k": "R2",
            "path": "/nonexistent/R2b.wav",
            "turns": [[0, 400, 0], [400, 800, 1]],
            "cases": [[0, "right here", "wrong"], [1, "", "chatter"]],
        },
        {
            "group": "mix",
            "k": "mix0",
            "path": "/nonexistent/mix0.pcm",
            "turns": [[0, 2400, 1]],
            "cases": [[0, "", ""]],
        },
    ]
    # Selected beats both mix and guarded on nonempty refs without regressions.
    replay = [
        {
            "g": "original", "k": "R1", "i": 0, "dur": 500, "accepted": True,
            "mix": "noise one", "separated": "hello one", "selected": "hello one",
            "choice": "separated", "reason": "sep_better",
            "extract_ms": 100.0, "mix_ms": 10.0, "separated_ms": 12.0, "score_ms": 3.0,
            "scores": {"margin": 0.4},
        },
        {
            "g": "original", "k": "R1", "i": 1, "dur": 700, "accepted": True,
            "mix": "yes okay", "separated": "bad", "selected": "yes okay",
            "choice": "mix", "reason": "mix_better",
            "extract_ms": 110.0, "mix_ms": 11.0, "separated_ms": 13.0, "score_ms": 4.0,
        },
        {
            "g": "fresh", "k": "R2", "i": 0, "dur": 500, "accepted": True,
            "mix": "other guy", "separated": "thank you", "selected": "thank you",
            "choice": "separated", "reason": "sep_better",
            "extract_ms": 95.0, "mix_ms": 9.0, "separated_ms": 10.0, "score_ms": 2.0,
        },
        {
            "g": "second", "k": "R2", "i": 0, "dur": 400, "accepted": False,
            "mix": "right here", "separated": "right here", "selected": "right here",
            "choice": "mix", "reason": "abstained",
            "extract_ms": 0.5, "mix_ms": 8.0, "separated_ms": 0.0, "score_ms": 0.0,
        },
        {
            "g": "second", "k": "R2", "i": 1, "dur": 400, "accepted": True,
            "mix": "chatter", "separated": "chatter", "selected": "chatter",
            "choice": "mix", "reason": "tie_keep_mix",
            "extract_ms": 80.0, "mix_ms": 7.0, "separated_ms": 8.0, "score_ms": 1.0,
        },
    ]
    prior = [
        {
            "g": "original", "k": "R1", "i": 0, "dur": 500, "accepted": True,
            "before": "noise one", "after": "hello one", "ref": "hello world", "other": "noise one", "ms": 100.0,
        },
        {
            "g": "original", "k": "R1", "i": 1, "dur": 700, "accepted": True,
            "before": "yes okay", "after": "bad", "ref": "yes okay", "other": "bad", "ms": 110.0,
        },
        {
            "g": "fresh", "k": "R2", "i": 0, "dur": 500, "accepted": True,
            "before": "other guy", "after": "thank you", "ref": "thank you", "other": "other guy", "ms": 95.0,
        },
        {
            "g": "second", "k": "R2", "i": 0, "dur": 400, "accepted": False,
            "before": "right here", "after": "right here", "ref": "right here", "other": "wrong", "ms": 0.5,
        },
        {
            "g": "second", "k": "R2", "i": 1, "dur": 400, "accepted": True,
            "before": "chatter", "after": "chatter", "ref": "", "other": "chatter", "ms": 80.0,
        },
        {
            "g": "mix", "k": "mix0", "i": 0, "dur": 2400, "accepted": False,
            "before": "", "after": "", "ref": "", "other": "", "ms": 1.0,
        },
    ]
    return cases, replay, prior


class TargetTranscriptEvalTests(unittest.TestCase):
    def _write_json(self, path: Path, data: object) -> Path:
        path.write_text(json.dumps(data) + "\n", encoding="utf-8")
        return path

    def _write_jsonl(self, path: Path, rows: list[dict[str, object]]) -> Path:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return path

    def _run_quiet(self, argv: list[str]) -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(argv)

    def test_words_and_align_match_prior_rules(self) -> None:
        self.assertEqual(words("It\u2019s don't stop-now! 42"), ["its", "dont", "stop", "now", "42"])
        self.assertEqual(align(["a", "b"], ["a", "c", "d"]), (2, 1, 0, 1))
        self.assertEqual(align([], ["x", "y"]), (2, 0, 0, 2))
        self.assertEqual(align(["x", "y"], []), (2, 0, 2, 0))

    def test_blinding_strips_refs_and_excludes_mix(self) -> None:
        cases, _, _ = _make_synth_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write_json(Path(tmp) / "cases.json", cases)
            out = Path(tmp) / "blind.json"
            manifest = load_manifest(p)
            self.assertEqual(manifest.excluded_mix_recordings, 1)
            self.assertEqual(manifest.excluded_mix_cases, 1)
            self.assertEqual(len(manifest.order), 5)
            write_blinded(manifest, out)
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded), 3)
            for rec in loaded:
                self.assertNotEqual(rec["group"], "mix")
                self.assertEqual(set(rec.keys()), {"group", "k", "path", "turns", "cases"})
                for c in rec["cases"]:
                    self.assertEqual(c[1:], ["", ""])
            with self.assertRaises(HarnessError):
                verify_blinded([{"group": "original", "k": "R1", "path": "x", "turns": [[0, 1, 0]], "cases": [[0, "leak", ""]]}])

    def test_full_score_and_gate_pass(self) -> None:
        cases, replay, prior = _make_synth_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            c_path = self._write_json(tp / "cases.json", cases)
            r_path = self._write_jsonl(tp / "replay.jsonl", replay)
            b_path = self._write_jsonl(tp / "prior.jsonl", prior)
            out_dir = tp / "out"
            rc = self._run_quiet(
                [
                    "score",
                    "--cases", str(c_path),
                    "--results", str(r_path),
                    "--baseline", str(b_path),
                    "--out-dir", str(out_dir),
                    "--bootstrap-samples", "400",
                    "--gate",
                ]
            )
            self.assertEqual(rc, EXIT_OK)
            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["gate"]["passed"])
            all_w = report["groups"]["all"]["all_windows"]
            self.assertEqual(all_w["policies"]["mix"]["errors"], 5)
            self.assertEqual(all_w["policies"]["guarded"]["errors"], 4)
            self.assertEqual(all_w["policies"]["selected"]["errors"], 2)
            self.assertEqual(all_w["oracle_headroom"]["errors"], 2)
            self.assertEqual(all_w["oracle_headroom"]["selected_capture_vs_guarded"], 1.0)
            self.assertEqual(all_w["paired"]["selected_vs_mix"]["recordings"], 2)
            self.assertEqual(all_w["runtime"]["scored_windows"], 4)
            self.assertEqual(report["baseline_parity"]["mix_parity"], "exact")

    def test_gate_fails_with_exit_1_for_stubs_and_regressions(self) -> None:
        cases, replay, _ = _make_synth_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            c_path = self._write_json(tp / "cases.json", cases)

            always_mix = [
                {**r, "choice": "mix", "selected": r["mix"], "reason": "stub_mix"}
                for r in replay
            ]
            rc = self._run_quiet([
                "score", "--cases", str(c_path),
                "--results", str(self._write_jsonl(tp / "mix.jsonl", always_mix)),
                "--bootstrap-samples", "200", "--gate",
            ])
            self.assertEqual(rc, EXIT_GATE_FAIL)

            always_grd = [
                {
                    **r,
                    "choice": "separated" if r["accepted"] else "mix",
                    "selected": r["separated"],
                    "reason": "stub_guarded",
                }
                for r in replay
            ]
            rc = self._run_quiet([
                "score", "--cases", str(c_path),
                "--results", str(self._write_jsonl(tp / "grd.jsonl", always_grd)),
                "--bootstrap-samples", "200", "--gate",
            ])
            self.assertEqual(rc, EXIT_GATE_FAIL)

            # Deletion & leakage regression
            reg_cases = [
                {
                    "group": "original",
                    "k": "R1",
                    "path": "/nonexistent/R1.wav",
                    "turns": [[0, 500, 0]],
                    "cases": [[0, "alpha beta gamma", "other"]],
                }
            ]
            reg_replay = [
                {
                    "g": "original", "k": "R1", "i": 0, "dur": 500, "accepted": True,
                    "mix": "other", "separated": "alpha beta gamma", "selected": "other",
                    "choice": "mix", "reason": "bad_choice",
                    "extract_ms": 10.0, "mix_ms": 5.0, "separated_ms": 5.0, "score_ms": 1.0,
                }
            ]
            out_reg = tp / "reg_out"
            rc = self._run_quiet([
                "score", "--cases", str(self._write_json(tp / "rc.json", reg_cases)),
                "--results", str(self._write_jsonl(tp / "rr.jsonl", reg_replay)),
                "--out-dir", str(out_reg), "--bootstrap-samples", "200", "--gate",
            ])
            self.assertEqual(rc, EXIT_GATE_FAIL)
            reg_rep = json.loads((out_reg / "report.json").read_text(encoding="utf-8"))
            self.assertIn("selected_deletions_le_guarded_all", reg_rep["gate"]["failed_checks"])
            self.assertIn("selected_leakage_le_guarded_all", reg_rep["gate"]["failed_checks"])

            # Empty-window-only improvement must fail nonempty genuine-gain check
            empty_gain_cases = [
                {
                    "group": "original",
                    "k": "R1",
                    "path": "/nonexistent/R1.wav",
                    "turns": [[0, 500, 0], [500, 900, 1]],
                    "cases": [[0, "hello", "noise"], [1, "", "chatter"]],
                }
            ]
            empty_gain_replay = [
                {
                    "g": "original", "k": "R1", "i": 0, "dur": 500, "accepted": True,
                    "mix": "hello", "separated": "hello", "selected": "hello",
                    "choice": "separated", "reason": "same",
                    "extract_ms": 10.0, "mix_ms": 5.0, "separated_ms": 5.0, "score_ms": 1.0,
                },
                {
                    "g": "original", "k": "R1", "i": 1, "dur": 400, "accepted": True,
                    "mix": "", "separated": "chatter", "selected": "",
                    "choice": "mix", "reason": "drop_empty_fp",
                    "extract_ms": 10.0, "mix_ms": 5.0, "separated_ms": 5.0, "score_ms": 1.0,
                },
            ]
            out_eg = tp / "eg_out"
            rc = self._run_quiet([
                "score", "--cases", str(self._write_json(tp / "egc.json", empty_gain_cases)),
                "--results", str(self._write_jsonl(tp / "egr.jsonl", empty_gain_replay)),
                "--out-dir", str(out_eg), "--bootstrap-samples", "200", "--gate",
            ])
            self.assertEqual(rc, EXIT_GATE_FAIL)
            eg_rep = json.loads((out_eg / "report.json").read_text(encoding="utf-8"))
            self.assertIn("selected_edits_lt_guarded_nonempty", eg_rep["gate"]["failed_checks"])

    def test_validation_rejects_bad_inputs_with_exit_2(self) -> None:
        cases, replay, prior = _make_synth_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            c_path = self._write_json(tp / "cases.json", cases)

            bad_variants: list[tuple[str, list[dict[str, object]]]] = [
                ("missing_row", replay[:-1]),
                ("duplicate_row", [*replay, replay[0]]),
                ("extra_mix", [*replay, {**replay[0], "g": "mix", "k": "mix0", "i": 0}]),
                ("bad_duration", [{**replay[0], "dur": 501}, *replay[1:]]),
                ("abstain_sep_ne_mix", [*replay[:3], {**replay[3], "separated": "diff"}, replay[4]]),
                ("abstain_choice_sep", [*replay[:3], {**replay[3], "choice": "separated"}, replay[4]]),
                ("selected_mismatch", [{**replay[0], "selected": "wrong"}, *replay[1:]]),
                ("bool_as_int", [{**replay[0], "dur": True}, *replay[1:]]),
                ("neg_timing", [{**replay[0], "score_ms": -1.0}, *replay[1:]]),
                ("nan_timing", [{**replay[0], "score_ms": float("nan")}, *replay[1:]]),
                ("inf_scores", [{**replay[0], "scores": {"x": float("inf")}}, *replay[1:]]),
                ("empty_output", []),
            ]
            for name, rows in bad_variants:
                with self.subTest(name=name):
                    r_path = self._write_jsonl(tp / f"{name}.jsonl", rows)
                    rc = self._run_quiet(["score", "--cases", str(c_path), "--results", str(r_path)])
                    self.assertEqual(rc, EXIT_HARNESS_ERROR)

            for change in ({"before": "different"}, {"after": "different"}, {"accepted": False, "after": "chatter"}):
                drifted_prior = [dict(row) for row in prior]
                drifted_prior[4].update(change)
                rc = self._run_quiet([
                    "score", "--cases", str(c_path),
                    "--results", str(self._write_jsonl(tp / "ok.jsonl", replay)),
                    "--baseline", str(self._write_jsonl(tp / "drift.jsonl", drifted_prior)),
                ])
                self.assertEqual(rc, EXIT_HARNESS_ERROR)

            empty_c = self._write_json(tp / "empty_cases.json", [cases[-1]])
            rc = self._run_quiet(["blind", "--cases", str(empty_c), "--out", str(tp / "no.json")])
            self.assertEqual(rc, EXIT_HARNESS_ERROR)

            # Missing model path fails cleanly with exit 2 before invoking cargo
            saved_env = {k: os.environ.pop(k, None) for k in ("WAVO_TARGET_SEPARATOR", "WAVO_TARGET_EMBEDDER", "WAVO_TARGET_ASR")}
            try:
                rc = self._run_quiet(["run", "--cases", str(c_path), "--out-dir", str(tp / "run_out")])
                self.assertEqual(rc, EXIT_HARNESS_ERROR)
            finally:
                for k, v in saved_env.items():
                    if v is not None:
                        os.environ[k] = v


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="target-transcript-eval.py",
        description="Automated offline benchmark for target-speaker transcript selection.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Blind cases, invoke Rust replay, validate, and score")
    p_run.add_argument("--cases", type=Path, required=True, help="Labeled cases JSON manifest")
    p_run.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p_run.add_argument("--baseline", type=Path, help="Optional frozen prior result.jsonl for parity")
    p_run.add_argument("--separator", type=Path, help="Separator GGUF (or $WAVO_TARGET_SEPARATOR)")
    p_run.add_argument("--embedder", type=Path, help="Embedder GGUF (or $WAVO_TARGET_EMBEDDER)")
    p_run.add_argument("--asr", type=Path, help="ASR GGUF (or $WAVO_TARGET_ASR)")
    p_run.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root where cargo test runs",
    )
    p_run.add_argument("--bootstrap-samples", type=int, default=10000)
    p_run.add_argument("--bootstrap-seed", type=int, default=0)
    p_run.add_argument("--gate", action="store_true", help="Exit 1 if quality gates fail")

    p_blind = sub.add_parser("blind", help="Write blinded AMI-only cases JSON")
    p_blind.add_argument("--cases", type=Path, required=True)
    p_blind.add_argument("--out", type=Path, required=True)

    p_score = sub.add_parser("score", help="Validate and score an existing Rust replay JSONL")
    p_score.add_argument("--cases", type=Path, required=True)
    p_score.add_argument("--results", type=Path, required=True)
    p_score.add_argument("--out-dir", type=Path)
    p_score.add_argument("--baseline", type=Path)
    p_score.add_argument("--bootstrap-samples", type=int, default=10000)
    p_score.add_argument("--bootstrap-seed", type=int, default=0)
    p_score.add_argument("--gate", action="store_true", help="Exit 1 if quality gates fail")
    p_score.add_argument("--json", action="store_true", help="Print JSON report to stdout")

    sub.add_parser("selftest", help="Run built-in data-free unit tests")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "selftest":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TargetTranscriptEvalTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return EXIT_OK if res.wasSuccessful() else EXIT_HARNESS_ERROR

    try:
        if args.cmd == "blind":
            manifest = load_manifest(args.cases.resolve())
            write_blinded(manifest, args.out.resolve())
            print(
                f"wrote {len(manifest.order)} blinded AMI windows "
                f"({len(manifest.blinded)} group-recordings; excluded "
                f"{manifest.excluded_mix_cases} mix cases) to {args.out.resolve()}"
            )
            return EXIT_OK

        manifest = load_manifest(args.cases.resolve())
        prior, excluded = (load_prior_results(args.baseline.resolve(), manifest)
                           if args.baseline else (None, 0))
        if args.bootstrap_samples <= 0:
            raise HarnessError("bootstrap sample count must be positive")
        if args.cmd == "run":
            results, wall = run_replay(
                manifest, args.out_dir, separator=args.separator, embedder=args.embedder,
                asr=args.asr, repo_dir=args.repo_dir,
            )
        else:
            results, wall = args.results, None
        return score_existing(
            manifest, results, out_dir=args.out_dir, prior=prior, excluded_prior_mix=excluded,
            bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed,
            gate=args.gate, emit_json=args.cmd == "score" and args.json, wall_seconds=wall,
        )
    except (HarnessError, OSError) as exc:
        print(f"harness error: {exc}", file=sys.stderr)
        return EXIT_HARNESS_ERROR

    return EXIT_HARNESS_ERROR


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
