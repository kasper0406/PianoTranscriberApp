#!/usr/bin/env python3
"""Produce Python reference outputs of the midi-to-score pipeline for the app's sheet-music tests.

Runs the exact `score_midi.py --sustain-extended` path (`score_piece_m2` with
`offset_semantics=1.0`) of a midi-to-score checkout on each input and writes, per fixture, a
directory with:

  input.json          the notes (with ids) and pedal intervals fed to the scorer
  expected.json       beat grid, metre segments, key, per-note quantisation / staff / voice /
                      spelling, pedal lines, intermediate per-note grid inputs
  expected.musicxml   the MusicXML 3.1 the Python exporter writes
  recordings.json +   every model window's inputs and raw outputs (JAX, FP32) and the stitched
  recordings.f32z     Model 1 emissions, as raw-DEFLATE-compressed little-endian float32

The Swift tests replay the recorded raw model outputs through the ported glue and compare it
with `expected.*`, and run the bundled Core ML models on the recorded inputs.

Inputs are either the app's decoder reference (`reference_events.json`: notes with
`onset_sec`/`offset_sec`/`midi_note`/`midi_velocity` and pedal intervals; already
sustain-extended sounding lengths) or MIDI files (parsed with `parse_performance_midi(...,
use_sustain_extended=True)`, i.e. note offsets extended to the pedal release).

Usage:
  python make_reference.py --midi-to-score PATH --checkpoints DIR --out DIR \
      [--app-events NAME=reference_events.json ...] [--midi NAME=file.mid ...] [--config-out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np


def _parse_named(items):
    out = []
    for it in items or []:
        name, _, path = it.partition("=")
        out.append((name, Path(path)))
    return out


class Recorder:
    def __init__(self) -> None:
        self.arrays: list[tuple[str, np.ndarray]] = []
        self.m1_windows: list[dict] = []
        self.m2_windows: list[dict] = []
        self._m1_pending: list[dict] = []
        self._m2_pending: list[dict] = []

    def add(self, name: str, arr) -> str:
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        self.arrays.append((name, a))
        return name

    def write(self, out_dir: Path) -> None:
        index = {}
        chunks = []
        offset = 0
        for name, a in self.arrays:
            index[name] = {"offset": offset, "shape": list(a.shape)}
            chunks.append(a.astype("<f4").tobytes())
            offset += a.size
        comp = zlib.compressobj(9, zlib.DEFLATED, -15)
        blob = comp.compress(b"".join(chunks)) + comp.flush()
        (out_dir / "recordings.f32z").write_bytes(blob)
        meta = {"arrays": index, "m1_windows": self.m1_windows, "m2_windows": self.m2_windows}
        (out_dir / "recordings.json").write_text(json.dumps(meta, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi-to-score", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--app-events", action="append")
    ap.add_argument("--midi", action="append")
    ap.add_argument("--config-out", type=Path)
    args = ap.parse_args()

    sys.path.insert(0, str(args.midi_to_score.resolve()))
    import jax.numpy as jnp  # noqa: F401  (initialises JAX before the scorer modules)
    from scorer.asap_loader import parse_performance_midi
    from scorer.m2 import eval_m2, train_model1, train_model2
    from scorer.m2.train_model1 import load_model1_checkpoint
    from scorer.m2.train_model2 import extract_note_grid_inputs, load_model2_checkpoint
    from scorer.musicxml import build_musicxml_tree, validate_musicxml
    from scorer.types import NoteEvent, PedalInterval
    import xml.etree.ElementTree as ET

    model1, m1_extra = load_model1_checkpoint(args.checkpoints / "model1_beat_tracker.pkl")
    model2, _ = load_model2_checkpoint(args.checkpoints / "model2_note_refiner.pkl")
    cal = m1_extra.get("calibration", {})

    if args.config_out:
        cfg = {
            "source": "midi-to-score v0.0.1 checkpoints/model1_beat_tracker.pkl extra.calibration",
            "event_temp": float(cal.get("event_temp", 1.0)),
            "event_bias": [float(v) for v in (cal.get("event_bias") or [0.0, 0.0, 0.0])],
            "reconciler": cal.get("reconciler_config", {}),
        }
        args.config_out.write_text(json.dumps(cfg, indent=2) + "\n")
        print("wrote", args.config_out)

    rec_holder: dict = {}

    # --- Wrap the model calls and window builders to record exact model I/O -----------------
    orig_slice = train_model1.slice_model1_window
    orig_gslice = train_model1.slice_model1_global_window
    orig_pb1 = train_model1.predict_batch_model1_global
    orig_enc2 = train_model2.encode_note_window_features
    orig_pb2 = train_model2.predict_batch_model2
    orig_ppm1 = eval_m2.predict_piece_model1

    def slice_wrap(x_full, targets, start, **kw):
        xw, mw, t = orig_slice(x_full, targets, start, **kw)
        r = rec_holder["r"]
        i = len(r.m1_windows) + len(r._m1_pending)
        r._m1_pending.append({
            "start_frame": int(start),
            "x": r.add(f"m1_{i}_x", xw),
            "valid_mask": r.add(f"m1_{i}_valid_mask", mw),
        })
        return xw, mw, t

    def gslice_wrap(g_full, start, **kw):
        xg, gm = orig_gslice(g_full, start, **kw)
        r = rec_holder["r"]
        w = r._m1_pending[-1]
        i = len(r.m1_windows) + len(r._m1_pending) - 1
        w["x_global"] = r.add(f"m1_{i}_x_global", xg)
        w["global_mask"] = r.add(f"m1_{i}_global_mask", gm)
        return xg, gm

    def pb1_wrap(model, x, vm, xg, gm):
        out = orig_pb1(model, x, vm, xg, gm)
        r = rec_holder["r"]
        for row, w in enumerate(r._m1_pending):
            i = len(r.m1_windows)
            w["outputs"] = {k: r.add(f"m1_{i}_{k}", np.asarray(v[row])) for k, v in out.items()}
            r.m1_windows.append(w)
        r._m1_pending = []
        return out

    def enc2_wrap(notes, pedals, *a, **kw):
        xw, mw = orig_enc2(notes, pedals, *a, **kw)
        r = rec_holder["r"]
        i = len(r.m2_windows) + len(r._m2_pending)
        r._m2_pending.append({
            "num_notes": len(notes),
            "x": r.add(f"m2_{i}_x", xw),
            "valid_mask": r.add(f"m2_{i}_valid_mask", mw),
        })
        return xw, mw

    def pb2_wrap(model, x, vm):
        out = orig_pb2(model, x, vm)
        r = rec_holder["r"]
        for row, w in enumerate(r._m2_pending):
            i = len(r.m2_windows)
            w["outputs"] = {k: r.add(f"m2_{i}_{k}", np.asarray(v[row])) for k, v in out.items()}
            r.m2_windows.append(w)
        r._m2_pending = []
        return out

    def ppm1_wrap(*a, **kw):
        em = orig_ppm1(*a, **kw)
        rec_holder["emissions"] = em
        return em

    train_model1.slice_model1_window = slice_wrap
    train_model1.slice_model1_global_window = gslice_wrap
    train_model1.predict_batch_model1_global = pb1_wrap
    train_model2.encode_note_window_features = enc2_wrap
    train_model2.predict_batch_model2 = pb2_wrap
    eval_m2.predict_piece_model1 = ppm1_wrap

    jobs = []
    for name, path in _parse_named(args.app_events):
        d = json.loads(path.read_text())
        notes = [
            NoteEvent(float(n["onset_sec"]), float(n["offset_sec"]), int(n["midi_note"]), int(n["midi_velocity"]), f"n{i}")
            for i, n in enumerate(d["notes"])
        ]
        pedals = [PedalInterval(float(p["onset_sec"]), float(p["offset_sec"]), 1.0) for p in d["pedals"]]
        jobs.append((name, notes, pedals, f"app decoder reference {path.name}"))
    for name, path in _parse_named(args.midi):
        notes, pedals = parse_performance_midi(path, use_sustain_extended=True)
        jobs.append((name, notes, pedals, f"MIDI {path.name} (sustain-extended)"))

    for name, notes, pedals, source in jobs:
        out_dir = args.out / name
        out_dir.mkdir(parents=True, exist_ok=True)
        r = Recorder()
        rec_holder["r"] = r

        res, grid = eval_m2.score_piece_m2(
            notes, pedals, model1=model1, model1_extra=m1_extra, model2=model2,
            offset_semantics=1.0, title=name, composer="",
        )
        em = rec_holder.pop("emissions")
        for k in ("event_logits", "event_probs", "ibi_probs", "phase_sc", "subframe",
                  "grouping_logits", "written_ts_logits", "ts_change_probs"):
            r.add(f"emissions_{k}", em[k])
        r.write(out_dir)

        ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
        ordered_p = sorted(pedals, key=lambda p: (p.onset_sec, p.offset_sec))
        b_pos, bib, ibis, g_ids, qpbs, confs = extract_note_grid_inputs(ordered, ordered_p, grid, offset_semantics=1.0)

        (out_dir / "input.json").write_text(json.dumps({
            "source": source,
            "title": name,
            "notes": [{"id": n.note_id, "onset": n.onset_sec, "offset": n.offset_sec, "pitch": n.pitch, "velocity": n.velocity} for n in notes],
            "pedals": [{"onset": p.onset_sec, "offset": p.offset_sec, "value": p.value} for p in pedals],
        }, indent=1))

        expected = {
            "beats_sec": list(map(float, grid.beats_sec)),
            "beat_confidences": list(map(float, grid.beat_confidences)),
            "downbeat_indices": list(map(int, grid.downbeat_indices)),
            "pickup_beats": int(grid.pickup_beats),
            "tempo_bpm_median": float(grid.tempo_bpm_median),
            "dp_score": float(grid.debug.get("dp_score", 0.0)),
            "num_candidates": int(grid.debug.get("num_candidates", 0)),
            "metre_segments": [
                {"start_bar": s.start_bar, "end_bar": s.end_bar, "pulse_grouping_id": s.pulse_grouping_id,
                 "written_ts_id": s.written_ts_id, "quarters_per_beat": s.quarters_per_beat,
                 "runner_up_ts_id": s.runner_up_ts_id, "ts_margin": s.ts_margin,
                 "time_signature": s.time_signature.label}
                for s in grid.metre_segments
            ],
            "key_fifths": int(res.key_fifths),
            "key_mode": res.key_mode,
            "pickup_quarters": float(res.metadata.get("pickup_quarters", 0.0)),
            "notes": [
                {"id": q.note_id, "pitch": q.pitch, "onset_beat": q.onset_beat, "duration_beat": q.duration_beat,
                 "onset_quarter": q.onset_quarter, "duration_quarter": q.duration_quarter, "measure": q.measure,
                 "beat_in_measure": q.beat_in_measure, "staff": q.staff, "voice": q.voice, "step": q.step,
                 "alter": q.alter, "octave": q.octave, "under_pedal": q.under_pedal, "is_grace": q.is_grace,
                 "grid_beat_pos": float(b_pos[i]), "grid_beat_in_bar": float(bib[i]), "grid_ibi": float(ibis[i]),
                 "grid_grouping": int(g_ids[i]), "grid_qpb": float(qpbs[i]), "grid_conf": float(confs[i])}
                for i, q in enumerate(res.notes)
            ],
            "pedal_lines": [
                {"onset_beat": p.onset_beat, "offset_beat": p.offset_beat, "onset_quarter": p.onset_quarter,
                 "offset_quarter": p.offset_quarter}
                for p in res.pedal_lines
            ],
        }
        tree = build_musicxml_tree(res)
        xml_body = ET.tostring(tree.getroot(), encoding="unicode")
        header = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n'
        )
        xml_path = out_dir / "expected.musicxml"
        xml_path.write_text(header + xml_body + "\n", encoding="utf-8")
        val = validate_musicxml(xml_path)
        expected["validation"] = {k: v for k, v in val.items() if k != "path"}
        (out_dir / "expected.json").write_text(json.dumps(expected, indent=1))
        segs = ", ".join(f"{s.time_signature.label} (bars {s.start_bar}-{s.end_bar})" for s in grid.metre_segments)
        print(f"{name}: {len(notes)} notes, {len(pedals)} pedals, {len(r.m1_windows)} M1 / {len(r.m2_windows)} M2 windows | "
              f"key {res.key_fifths:+d} {res.key_mode} | beats {len(grid.beats_sec)} bars {len(grid.downbeat_indices)} | {segs} | valid={val['valid']}")


if __name__ == "__main__":
    main()
