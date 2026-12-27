#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
"""Stratify target-speaker controlled benchmarks before source normalization.

Splits mixtures whose unscaled original target or interferer RMS inside the
target window falls below a predeclared cutoff (default: -70.0 dBFS) into an
explicitly scored ``abstention_control`` stratum rather than ignoring them or
normalizing silence into speech.

Subcommands:
  stratify --manifest IN.json --out OUT.json [--silence-dbfs -70.0]
  report   --strata STRATA.json --metrics METRICS.json [--out OUT.json]
  selftest
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
import sys
import unittest
from pathlib import Path
from typing import Any

DEFAULT_SILENCE_DBFS = -70.0
MIN_DBFS = -200.0


def rms_dbfs(samples: list[float] | tuple[float, ...]) -> float:
    """Return RMS level in dBFS relative to full-scale 1.0, floored at MIN_DBFS."""
    if not samples:
        raise ValueError("cannot compute RMS dBFS of an empty window")
    total = 0.0
    for v in samples:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("non-finite sample in RMS dBFS window")
        total += fv * fv
    mean_sq = total / len(samples)
    if mean_sq <= 0.0:
        return MIN_DBFS
    return max(MIN_DBFS, 10.0 * math.log10(mean_sq))


def read_f32_window(path: Path, start_sample: int, end_sample: int) -> list[float]:
    """Read a little-endian f32 PCM slice [start_sample, end_sample)."""
    if start_sample < 0 or end_sample <= start_sample:
        raise ValueError(f"invalid sample range: {start_sample}..{end_sample}")
    raw = path.read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"{path}: byte length {len(raw)} is not a multiple of 4")
    total = len(raw) // 4
    if end_sample > total:
        raise ValueError(f"{path}: range {start_sample}..{end_sample} exceeds {total} samples")
    byte_slice = raw[start_sample * 4 : end_sample * 4]
    return list(struct.unpack(f"<{end_sample - start_sample}f", byte_slice))


def classify_case(
    entry: dict[str, Any],
    silence_dbfs: float = DEFAULT_SILENCE_DBFS,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Classify one controlled mixture before normalization.

    Each entry must supply ``id`` and either:
      - pre-normalization ``target_rms_dbfs`` and ``interferer_rms_dbfs``, or
      - ``target_path``, ``interferer_path``, ``start_sample``, and ``end_sample``.
    """
    case_id = str(entry["id"])
    if "target_rms_dbfs" in entry and "interferer_rms_dbfs" in entry:
        target_db = float(entry["target_rms_dbfs"])
        interferer_db = float(entry["interferer_rms_dbfs"])
    else:
        root = base_dir or Path(".")
        start = int(entry["start_sample"])
        end = int(entry["end_sample"])
        target_db = rms_dbfs(read_f32_window(root / entry["target_path"], start, end))
        interferer_db = rms_dbfs(read_f32_window(root / entry["interferer_path"], start, end))

    if not (math.isfinite(target_db) and math.isfinite(interferer_db)):
        raise ValueError(f"{case_id}: RMS dBFS must be finite")

    reasons: list[str] = []
    if target_db < silence_dbfs:
        reasons.append("target_below_cutoff")
    if interferer_db < silence_dbfs:
        reasons.append("interferer_below_cutoff")

    stratum = "abstention_control" if reasons else "speech_overlap"
    return {
        "id": case_id,
        "stratum": stratum,
        "target_rms_dbfs": round(target_db, 4),
        "interferer_rms_dbfs": round(interferer_db, 4),
        "silence_reasons": reasons,
    }


def stratify_manifest(
    entries: list[dict[str, Any]],
    silence_dbfs: float = DEFAULT_SILENCE_DBFS,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Classify all entries while keeping every case in the output."""
    cases = [classify_case(entry, silence_dbfs=silence_dbfs, base_dir=base_dir) for entry in entries]
    seen: set[str] = set()
    for c in cases:
        if c["id"] in seen:
            raise ValueError(f"duplicate case id: {c['id']}")
        seen.add(c["id"])
    controls = sum(1 for c in cases if c["stratum"] == "abstention_control")
    return {
        "silence_dbfs": silence_dbfs,
        "total": len(cases),
        "speech_overlap": len(cases) - controls,
        "abstention_control": controls,
        "cases": cases,
    }


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute controlled-mixture metrics with abstentions falling back to mix."""
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "accepted": 0,
            "abstained": 0,
            "wrong": 0,
            "wrong_ids": [],
            "better_output": 0,
            "improved": 0,
            "degraded": 0,
            "mean_delta_with_fallback": 0.0,
            "median_delta_with_fallback": 0.0,
            "accepted_median_ms": None,
            "total_ms": 0.0,
        }
    accepted_rows = [r for r in rows if bool(r["accepted"])]
    wrong_ids = [str(r["id"]) for r in accepted_rows if bool(r.get("wrong", False))]
    deltas = [float(r["delta_db"]) if r["accepted"] else 0.0 for r in rows]
    acc_ms = [float(r["ms"]) for r in accepted_rows if "ms" in r]
    total_ms = sum(float(r.get("ms", 0.0)) for r in rows)
    return {
        "n": n,
        "accepted": len(accepted_rows),
        "abstained": n - len(accepted_rows),
        "wrong": len(wrong_ids),
        "wrong_ids": wrong_ids,
        "better_output": len(accepted_rows) - len(wrong_ids),
        "improved": sum(1 for r in accepted_rows if float(r["delta_db"]) > 0.0),
        "degraded": sum(1 for r in accepted_rows if float(r["delta_db"]) < 0.0),
        "mean_delta_with_fallback": sum(deltas) / n,
        "median_delta_with_fallback": statistics.median(deltas),
        "accepted_median_ms": statistics.median(acc_ms) if acc_ms else None,
        "total_ms": total_ms,
    }


def summarize_controls(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Explicitly score near-silent sources as abstention controls."""
    n = len(rows)
    false_accepts = [r for r in rows if bool(r["accepted"])]
    base = summarize_group(rows)
    return {
        **base,
        "correctly_abstained": n - len(false_accepts),
        "false_accepts": len(false_accepts),
        "false_accept_ids": [str(r["id"]) for r in false_accepts],
        "abstention_rate": (n - len(false_accepts)) / n if n else 1.0,
    }


def build_report(
    strata: dict[str, Any],
    metrics_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build full frozen and stratified summaries from classifications and metrics."""
    by_id = {str(r["id"]): r for r in metrics_rows}
    if len(by_id) != len(metrics_rows):
        raise ValueError("duplicate case id in metrics")
    strata_ids = {str(c["id"]) for c in strata["cases"]}
    if set(by_id) != strata_ids:
        missing = sorted(strata_ids - set(by_id))
        extra = sorted(set(by_id) - strata_ids)
        raise ValueError(f"metrics ids do not match strata ids: missing={missing} extra={extra}")

    speech_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for c in strata["cases"]:
        row = by_id[str(c["id"])]
        all_rows.append(row)
        if c["stratum"] == "abstention_control":
            control_rows.append(row)
        else:
            speech_rows.append(row)

    return {
        "silence_dbfs": strata["silence_dbfs"],
        "full_frozen": summarize_group(all_rows),
        "speech_overlap": summarize_group(speech_rows),
        "abstention_controls": summarize_controls(control_rows),
    }


class TargetSpeakerEvalTests(unittest.TestCase):
    def test_rms_dbfs_reference_and_silence(self) -> None:
        sine = [math.sin(2.0 * math.pi * i / 16.0) for i in range(160)]
        self.assertAlmostEqual(rms_dbfs(sine), -3.0103, places=3)
        self.assertEqual(rms_dbfs([0.0] * 16), MIN_DBFS)
        with self.assertRaises(ValueError):
            rms_dbfs([])

    def test_stratify_keeps_near_silent_sources_as_controls(self) -> None:
        manifest = [
            {"id": "both_active", "target_rms_dbfs": -40.0, "interferer_rms_dbfs": -45.0},
            {"id": "cutoff_edge", "target_rms_dbfs": -70.0, "interferer_rms_dbfs": -70.0},
            {"id": "quiet_target", "target_rms_dbfs": -77.5, "interferer_rms_dbfs": -41.5},
            {"id": "quiet_bg", "target_rms_dbfs": -53.9, "interferer_rms_dbfs": -70.1},
        ]
        strata = stratify_manifest(manifest, silence_dbfs=-70.0)
        self.assertEqual(strata["total"], 4)
        self.assertEqual(strata["speech_overlap"], 2)
        self.assertEqual(strata["abstention_control"], 2)
        by_id = {c["id"]: c for c in strata["cases"]}
        self.assertEqual(by_id["quiet_target"]["silence_reasons"], ["target_below_cutoff"])
        self.assertEqual(by_id["quiet_bg"]["silence_reasons"], ["interferer_below_cutoff"])

        metrics = [
            {"id": "both_active", "accepted": True, "wrong": False, "delta_db": 8.0, "ms": 400.0},
            {"id": "cutoff_edge", "accepted": True, "wrong": False, "delta_db": 4.0, "ms": 300.0},
            {"id": "quiet_target", "accepted": True, "wrong": True, "delta_db": -3.7, "ms": 350.0},
            {"id": "quiet_bg", "accepted": False, "wrong": False, "delta_db": 0.0, "ms": 20.0},
        ]
        report = build_report(strata, metrics)
        self.assertEqual(report["full_frozen"]["n"], 4)
        self.assertEqual(report["full_frozen"]["accepted"], 3)
        self.assertEqual(report["full_frozen"]["wrong"], 1)
        self.assertEqual(report["speech_overlap"]["n"], 2)
        self.assertEqual(report["speech_overlap"]["wrong"], 0)
        self.assertEqual(report["abstention_controls"]["n"], 2)
        self.assertEqual(report["abstention_controls"]["correctly_abstained"], 1)
        self.assertEqual(report["abstention_controls"]["false_accepts"], 1)
        self.assertEqual(report["abstention_controls"]["false_accept_ids"], ["quiet_target"])
        json.dumps(report, allow_nan=False)

    def test_mismatched_ids_rejected(self) -> None:
        strata = stratify_manifest(
            [{"id": "a", "target_rms_dbfs": -40.0, "interferer_rms_dbfs": -40.0}]
        )
        with self.assertRaises(ValueError):
            build_report(strata, [{"id": "b", "accepted": False, "delta_db": 0.0}])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_strat = sub.add_parser("stratify", help="Classify cases before normalization")
    p_strat.add_argument("--manifest", type=Path, required=True)
    p_strat.add_argument("--out", type=Path, required=True)
    p_strat.add_argument("--silence-dbfs", type=float, default=DEFAULT_SILENCE_DBFS)

    p_rep = sub.add_parser("report", help="Score full frozen and stratified results")
    p_rep.add_argument("--strata", type=Path, required=True)
    p_rep.add_argument("--metrics", type=Path, required=True)
    p_rep.add_argument("--out", type=Path)

    sub.add_parser("selftest", help="Run built-in unit tests")

    args = parser.parse_args(argv)
    if args.cmd == "selftest":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TargetSpeakerEvalTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    if args.cmd == "stratify":
        entries = json.loads(args.manifest.read_text())
        result = stratify_manifest(
            entries,
            silence_dbfs=args.silence_dbfs,
            base_dir=args.manifest.parent,
        )
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return 0

    if args.cmd == "report":
        strata = json.loads(args.strata.read_text())
        metrics_rows = json.loads(args.metrics.read_text())
        report = build_report(strata, metrics_rows)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is not None:
            args.out.write_text(text)
        print(text, end="")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
