#!/usr/bin/env python3
"""Produce Python reference outputs of the midi-to-score pipeline for the app's sheet-music tests.

Runs the `score_midi.py --sustain-extended` path of a midi-to-score v0.1.0 checkout on each input:
`score_piece_m2` with `offset_semantics=1.0`, the BeatMetre refiner, `topk_rerank=1` and silence
trimming on (the `score_midi.py` defaults), then `build_musicxml_tree` with automatic clefs.
Writes, per fixture, a directory with:

  input.json          the notes (with ids) and pedals fed to the scorer
  expected.json       final beat grid, metre segments, key/tempo/clef segments, per-note
                      quantisation / staff / voice / spelling, pedal lines, metadata
  expected.musicxml   the MusicXML 3.1 the Python exporter writes
  recordings.json +   every network window's inputs and raw outputs (JAX, FP32) as raw-DEFLATE
  recordings.f32z     compressed little-endian float32: Model 1, BeatMetre, Model 2 Pass 1 / Pass 2
  stages.json +       the inputs and outputs of every glue stage between the networks (silence
  stages.f64z         trimming, stitched emissions, reconciler DP and grid, BeatMetre features and
                      refinement, Model 2 grid inputs, stitched logits and each structured decoder,
                      key / tempo / clef segments) so each Swift stage can be checked on its own;
                      numeric arrays as raw-DEFLATE little-endian float64

The Swift tests replay the recorded raw model outputs through the ported glue and compare it
with `expected.*` and `stages.*`, and run the bundled Core ML models on the recorded inputs.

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


def _deflate(raw: bytes) -> bytes:
    comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    return comp.compress(raw) + comp.flush()


class Blob:
    """Named arrays packed into one raw-DEFLATE stream of a fixed little-endian dtype."""

    def __init__(self, dtype: str) -> None:
        self.dtype = dtype
        self.arrays: list[tuple[str, np.ndarray]] = []
        self.names: set[str] = set()

    def add(self, name: str, arr) -> str:
        assert name not in self.names, name
        self.names.add(name)
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64).astype(self.dtype))
        self.arrays.append((name, a))
        return name

    def write(self, path: Path) -> dict:
        index = {}
        chunks = []
        offset = 0
        for name, a in self.arrays:
            index[name] = {"offset": offset, "shape": list(a.shape)}
            chunks.append(a.astype(self.dtype).tobytes())
            offset += a.size
        path.write_bytes(_deflate(b"".join(chunks)))
        return index


class Recorder:
    def __init__(self) -> None:
        self.f32 = Blob("<f4")  # network inputs and outputs
        self.f64 = Blob("<f8")  # glue stage inputs and outputs
        self.windows: dict[str, list[dict]] = {"m1": [], "bm": [], "m2_pass1": [], "m2_pass2": []}
        self.stages: dict = {}
        self.counters: dict[str, int] = {}

    def next_id(self, kind: str) -> int:
        i = self.counters.get(kind, 0)
        self.counters[kind] = i + 1
        return i

    def stage(self, name: str, value) -> None:
        assert name not in self.stages, name
        self.stages[name] = value

    def arr(self, name: str, a) -> str:
        return self.f64.add(name, a)

    def write(self, out_dir: Path) -> None:
        idx32 = self.f32.write(out_dir / "recordings.f32z")
        (out_dir / "recordings.json").write_text(json.dumps({"arrays": idx32, **self.windows}, indent=1))
        idx64 = self.f64.write(out_dir / "stages.f64z")
        (out_dir / "stages.json").write_text(json.dumps({"arrays": idx64, **self.stages}, indent=1))


def _segments_json(segs):
    return [
        {"start_bar": s.start_bar, "end_bar": s.end_bar, "pulse_grouping_id": s.pulse_grouping_id,
         "written_ts_id": s.written_ts_id, "quarters_per_beat": s.quarters_per_beat,
         "runner_up_ts_id": s.runner_up_ts_id, "ts_margin": s.ts_margin,
         "time_signature": s.time_signature.label}
        for s in segs
    ]


def _grid_json(r: Recorder, prefix: str, g) -> dict:
    return {
        "beats_sec": r.arr(f"{prefix}_beats_sec", np.asarray(g.beats_sec, dtype=np.float64)),
        "beat_confidences": r.arr(f"{prefix}_beat_confidences", np.asarray(g.beat_confidences, dtype=np.float64)),
        "downbeat_indices": [int(i) for i in g.downbeat_indices],
        "metre_segments": _segments_json(g.metre_segments),
        "pickup_beats": int(g.pickup_beats),
        "tempo_bpm_median": float(g.tempo_bpm_median),
        "debug": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
                  for k, v in g.debug.items()},
    }


def _notes_json(notes):
    return [{"id": n.note_id, "onset": n.onset_sec, "offset": n.offset_sec, "pitch": n.pitch, "velocity": n.velocity}
            for n in notes]


def _pedals_json(pedals):
    return [{"onset": p.onset_sec, "offset": p.offset_sec, "value": p.value} for p in pedals]


def _qnotes_json(qnotes):
    return [
        {"id": q.note_id, "pitch": q.pitch, "onset_sec": q.onset_sec, "offset_sec": q.offset_sec,
         "velocity": q.velocity, "onset_beat": q.onset_beat, "duration_beat": q.duration_beat,
         "onset_quarter": q.onset_quarter, "duration_quarter": q.duration_quarter, "measure": q.measure,
         "beat_in_measure": q.beat_in_measure, "subdivision": q.subdivision, "staff": q.staff, "voice": q.voice,
         "step": q.step, "alter": q.alter, "octave": q.octave, "under_pedal": q.under_pedal, "is_grace": q.is_grace}
        for q in qnotes
    ]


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
    import scorer.musicxml as musicxml
    from scorer.asap_loader import parse_performance_midi
    from scorer.m2 import beat_metre_nnx, eval_m2, reconciler, train_model1, train_model2
    from scorer.m2.beat_metre_nnx import load_beat_metre_checkpoint
    from scorer.m2.train_model1 import load_model1_checkpoint
    from scorer.m2.train_model2 import load_model2_checkpoint
    from scorer.musicxml import build_musicxml_tree, validate_musicxml
    from scorer.types import NoteEvent, PedalInterval
    import xml.etree.ElementTree as ET

    model1, m1_extra = load_model1_checkpoint(args.checkpoints / "model1_beat_tracker.pkl")
    model2, _ = load_model2_checkpoint(args.checkpoints / "model2_note_refiner.pkl")
    bm_model, _ = load_beat_metre_checkpoint(args.checkpoints / "beat_metre_transformer.pkl")
    cal = m1_extra.get("calibration", {})

    if args.config_out:
        cfg = {
            "source": "midi-to-score v0.1.0 checkpoints/model1_beat_tracker.pkl extra.calibration",
            "event_temp": float(cal.get("event_temp", 1.0)),
            "event_bias": [float(v) for v in (cal.get("event_bias") or [0.0, 0.0, 0.0])],
            "reconciler": cal.get("reconciler_config", {}),
        }
        args.config_out.write_text(json.dumps(cfg, indent=2) + "\n")
        print("wrote", args.config_out)

    holder: dict = {}

    def R() -> Recorder:
        return holder["r"]

    def wrap(module, name, fn):
        orig = getattr(module, name)
        setattr(module, name, fn(orig))

    # --- Network windows ------------------------------------------------------------------
    pending_m1: list[dict] = []

    def slice_m1(orig):
        def f(x_full, targets, start, **kw):
            xw, mw, t = orig(x_full, targets, start, **kw)
            i = len(R().windows["m1"]) + len(pending_m1)
            pending_m1.append({"start_frame": int(start), "x": R().f32.add(f"m1_{i}_x", xw),
                               "valid_mask": R().f32.add(f"m1_{i}_valid_mask", mw)})
            return xw, mw, t
        return f

    def gslice_m1(orig):
        def f(g_full, start, **kw):
            xg, gm = orig(g_full, start, **kw)
            i = len(R().windows["m1"]) + len(pending_m1) - 1
            pending_m1[-1]["x_global"] = R().f32.add(f"m1_{i}_x_global", xg)
            pending_m1[-1]["global_mask"] = R().f32.add(f"m1_{i}_global_mask", gm)
            return xg, gm
        return f

    def batch_m1(orig):
        def f(model, x, vm, xg, gm):
            out = orig(model, x, vm, xg, gm)
            for row, w in enumerate(pending_m1):
                i = len(R().windows["m1"])
                w["outputs"] = {k: R().f32.add(f"m1_{i}_{k}", np.asarray(v[row])) for k, v in out.items()}
                R().windows["m1"].append(w)
            pending_m1.clear()
            return out
        return f

    def batch_bm(orig):
        def f(model, xb, vm):
            out = orig(model, xb, vm)
            xb_np, vm_np = np.asarray(xb), np.asarray(vm)
            # predict_beat_metre pads the batch by repeating the last window: keep distinct rows only.
            n_real = holder.pop("bm_real_rows")
            for row in range(n_real):
                i = len(R().windows["bm"])
                R().windows["bm"].append({
                    "x_beats": R().f32.add(f"bm_{i}_x_beats", xb_np[row]),
                    "valid_mask": R().f32.add(f"bm_{i}_valid_mask", vm_np[row]),
                    "outputs": {k: R().f32.add(f"bm_{i}_{k}", np.asarray(v[row])) for k, v in out.items()},
                })
            return out
        return f

    def batch_pass(kind, n_key):
        def deco(orig):
            def f(model, x, vm):
                out = orig(model, x, vm)
                x_np, vm_np = np.asarray(x), np.asarray(vm)
                for row in range(holder.pop(n_key)):
                    i = len(R().windows[kind])
                    R().windows[kind].append({
                        "x": R().f32.add(f"{kind}_{i}_x", x_np[row]),
                        "valid_mask": R().f32.add(f"{kind}_{i}_valid_mask", vm_np[row]),
                        "outputs": {k: R().f32.add(f"{kind}_{i}_{k}", np.asarray(v[row])) for k, v in out.items()},
                    })
                return out
            return f
        return deco

    wrap(train_model1, "slice_model1_window", slice_m1)
    wrap(train_model1, "slice_model1_global_window", gslice_m1)
    wrap(train_model1, "predict_batch_model1_global", batch_m1)
    wrap(beat_metre_nnx, "_predict_batch_beat_metre", batch_bm)
    wrap(train_model2, "predict_batch_pass1", batch_pass("m2_pass1", "p1_real_rows"))
    wrap(train_model2, "predict_batch_pass2", batch_pass("m2_pass2", "p2_real_rows"))

    # The batch padding is invisible to the wrappers above; count the real rows from the callers.
    orig_ppm2 = train_model2.predict_piece_model2

    def ppm2(model2_, notes, pedals, grid, *, batch_size=16, **kw):
        n = len(notes)
        from scorer.m2.vocab import M2_STRIDE_NOTES, M2_WINDOW_NOTES
        starts = list(range(0, max(1, n - M2_WINDOW_NOTES + 1), M2_STRIDE_NOTES))
        if not starts or starts[-1] + M2_WINDOW_NOTES < n:
            last_s = max(0, n - M2_WINDOW_NOTES)
            if not starts or last_s != starts[-1]:
                starts.append(last_s)
        assert len(starts) <= batch_size, "recorder assumes one Model 2 batch"
        holder["p1_real_rows"] = len(starts)
        holder["p2_real_rows"] = len(starts)
        R().stage("m2_window_starts", starts)
        return orig_ppm2(model2_, notes, pedals, grid, batch_size=batch_size, **kw)

    train_model2.predict_piece_model2 = ppm2

    orig_pbm = beat_metre_nnx.predict_beat_metre

    def pbm(model, notes, pedals, beats_sec, m1_preds=None, *, batch_size=4):
        n_b = len(beats_sec)
        max_b = int(model.config.max_beats)
        if n_b <= max_b:
            starts = [0]
        else:
            starts = list(range(0, max(1, n_b - max_b + 1), max(1, max_b // 2)))
            if starts[-1] + max_b < n_b:
                starts.append(max(0, n_b - max_b))
        assert len(starts) <= batch_size, "recorder assumes one BeatMetre batch"
        holder["bm_real_rows"] = len(starts) if n_b else 0
        out = orig_pbm(model, notes, pedals, beats_sec, m1_preds=m1_preds, batch_size=batch_size)
        r = R()
        r.stage("bm_predict", {
            "beats_sec": r.arr("bm_in_beats_sec", np.asarray(beats_sec, dtype=np.float64)),
            "window_starts": starts,
            **{k: r.arr(f"bm_out_{k}", v) for k, v in out.items()},
        })
        return out

    beat_metre_nnx.predict_beat_metre = pbm
    eval_m2.predict_beat_metre = pbm

    # --- Glue stages ----------------------------------------------------------------------
    def trim(orig):
        def f(notes, pedals, **kw):
            wn, wp, off = orig(notes, pedals, **kw)
            R().stage("trim", {"trim_offset_sec": off, "notes": _notes_json(wn), "pedals": _pedals_json(wp)})
            return wn, wp, off
        return f

    def encode_frames(orig):
        def f(notes, pedals, **kw):
            x = orig(notes, pedals, **kw)
            R().stage("m1_frames", {"x": R().arr("m1_frames_x", x)})
            return x
        return f

    def ppm1(orig):
        def f(*a, **kw):
            em = orig(*a, **kw)
            R().stage("emissions", {k: R().arr(f"emissions_{k}", v) for k, v in em.items()})
            return em
        return f

    def dp_rust(orig):
        def f(*a, **kw):
            beats, dbs, grps, confs, score, num_c = orig(*a, **kw)
            r = R()
            r.stage("reconciler_dp", {
                "beats_sec": r.arr("dp_beats_sec", np.asarray(beats, dtype=np.float64)),
                "beat_confs": r.arr("dp_beat_confs", np.asarray(confs, dtype=np.float64)),
                "downbeat_indices": [int(i) for i in dbs], "bar_groupings": [int(g) for g in grps],
                "dp_score": float(score), "num_candidates": int(num_c),
                "config": {k: v for k, v in kw.items()},
            })
            return beats, dbs, grps, confs, score, num_c
        return f

    def reconcile(orig):
        def f(em, **kw):
            g = orig(em, **kw)
            R().stage("grid_reconciled", _grid_json(R(), "grid_reconciled", g))
            return g
        return f

    def bm_feats(orig):
        def f(notes, pedals, beats_sec, m1_preds=None):
            x = orig(notes, pedals, beats_sec, m1_preds=m1_preds)
            R().stage("bm_features", {"x": R().arr("bm_features_x", x)})
            return x
        return f

    def refine(orig):
        def f(grid, bm_preds, **kw):
            g = orig(grid, bm_preds, **kw)
            R().stage("grid_refined", _grid_json(R(), "grid_refined", g))
            return g
        return f

    def grid_inputs(orig):
        def f(notes, pedals, grid, **kw):
            out = orig(notes, pedals, grid, **kw)
            names = ("beat_pos", "beat_in_bar", "ibi", "grouping", "qpb", "conf")
            R().stage("m2_grid_inputs", {n: R().arr(f"m2_grid_{n}", v) for n, v in zip(names, out)})
            return out
        return f

    def onsets(orig):
        def f(notes, b_pos, onset_logits, grid, **kw):
            ob, grace, classes, modes = orig(notes, b_pos, onset_logits, grid, **kw)
            r = R()
            r.stage("m2_onsets", {
                "onset_logits": r.arr("m2_stitched_onset_logits", onset_logits),
                "onset_beats": r.arr("m2_onset_beats", ob), "is_grace": r.arr("m2_onset_is_grace", grace),
                "onset_classes": r.arr("m2_onset_classes", classes),
                "beat_modes": {str(k): v for k, v in sorted(modes.items())},
            })
            return ob, grace, classes, modes
        return f

    def staves(orig):
        def f(notes, onset_beats, staff_logits):
            s = orig(notes, onset_beats, staff_logits)
            r = R()
            r.stage("m2_staves", {"staff_logits": r.arr("m2_stitched_staff_logits", staff_logits),
                                  "staff_ids": r.arr("m2_staff_ids", s)})
            return s
        return f

    def key_sig(orig):
        def f(notes):
            kf, km = orig(notes)
            R().stage("m2_key", {"fifths": int(kf), "mode": km})
            return kf, km
        return f

    def pass2_extra(orig):
        def f(*a, **kw):
            x = orig(*a, **kw)
            R().stage("m2_pass2_extra", {"x": R().arr("m2_pass2_extra_x", x)})
            return x
        return f

    def durations(orig):
        def f(notes, grid, onset_beats, staff_ids, dur_logits, dur_log_q, is_grace, **kw):
            dq, grace, classes = orig(notes, grid, onset_beats, staff_ids, dur_logits, dur_log_q, is_grace, **kw)
            r = R()
            r.stage("m2_durations", {
                "duration_logits": r.arr("m2_stitched_duration_logits", dur_logits),
                "duration_log_q": r.arr("m2_stitched_duration_log_q", dur_log_q),
                "duration_quarters": r.arr("m2_duration_quarters", dq),
                "is_grace": r.arr("m2_duration_is_grace", grace), "classes": r.arr("m2_duration_classes", classes),
            })
            return dq, grace, classes
        return f

    def voices(orig):
        def f(qnotes, edge_sum, edge_w, acc_v_spec=None):
            r = R()
            keys = sorted(edge_sum.keys())
            r.stage("m2_voices_in", {
                "qnotes": _qnotes_json(qnotes),
                "edge_i": r.arr("m2_edge_i", [k[0] for k in keys]), "edge_j": r.arr("m2_edge_j", [k[1] for k in keys]),
                "edge_sum": r.arr("m2_edge_sum", [edge_sum[k] for k in keys]),
                "edge_w": r.arr("m2_edge_w", [edge_w[k] for k in keys]),
                "v_spec": r.arr("m2_stitched_v_spec", acc_v_spec),
            })
            orig(qnotes, edge_sum, edge_w, acc_v_spec)
            r.stage("m2_voices", [int(q.voice) for q in qnotes])
        return f

    def key_segments(orig):
        def f(notes, **kw):
            segs = orig(notes, **kw)
            R().stage("key_segments", {"initial_key": list(kw.get("initial_key") or []),
                                       "segments": [list(s) for s in segs]})
            return segs
        return f

    def note_kfs(orig):
        def f(*a, **kw):
            out = orig(*a, **kw)
            R().stage("note_key_fifths", [int(v) for v in out])
            return out
        return f

    def spelling(orig):
        def f(pitches, spelling_logits=None, *, key_fifths=0):
            out = orig(pitches, spelling_logits, key_fifths=key_fifths)
            r = R()
            r.stage("m2_spelling", {"key_fifths": int(key_fifths),
                                    "logits": r.arr("m2_spelling_logits_eff", spelling_logits),
                                    "spellings": [list(s) for s in out]})
            return out
        return f

    def tempo_segments(orig):
        def f(grid, **kw):
            out = orig(grid, **kw)
            R().stage("tempo_segments", [list(s) for s in out])
            return out
        return f

    def clef_segments(orig):
        def f(notes, **kw):
            out = orig(notes, **kw)
            R().stage("clef_segments", {str(k): [list(s) for s in v] for k, v in sorted(out.items())})
            return out
        return f

    wrap(eval_m2, "trim_performance_silence", trim)
    wrap(eval_m2, "encode_piece_frames", encode_frames)
    wrap(eval_m2, "predict_piece_model1", ppm1)
    wrap(reconciler, "_reconcile_dp_rust", dp_rust)
    wrap(eval_m2, "reconcile_beats_semi_markov", reconcile)
    wrap(beat_metre_nnx, "extract_beat_sync_features", bm_feats)
    wrap(eval_m2, "refine_grid_with_beat_metre", refine)
    wrap(train_model2, "extract_note_grid_inputs", grid_inputs)
    wrap(train_model2, "decode_onsets_structured", onsets)
    wrap(train_model2, "decode_staves_viterbi", staves)
    wrap(train_model2, "estimate_key_signature", key_sig)
    wrap(train_model2, "build_pass2_extra_features", pass2_extra)
    wrap(train_model2, "decode_durations_structured", durations)
    wrap(train_model2, "assign_voices_structured", voices)
    wrap(train_model2, "estimate_key_segments", key_segments)
    wrap(train_model2, "key_fifths_for_notes", note_kfs)
    wrap(train_model2, "decode_pitch_spelling_neural", spelling)
    wrap(train_model2, "estimate_tempo_segments", tempo_segments)
    wrap(musicxml, "estimate_clef_segments", clef_segments)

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
        holder["r"] = r

        res, grid = eval_m2.score_piece_m2(
            notes, pedals, model1=model1, model1_extra=m1_extra, model2=model2, beat_metre_model=bm_model,
            topk_rerank=1, offset_semantics=1.0, title=name, composer="",
        )

        (out_dir / "input.json").write_text(json.dumps({
            "source": source,
            "title": name,
            "notes": _notes_json(notes),
            "pedals": _pedals_json(pedals),
        }, indent=1))

        meta = res.metadata
        tree = build_musicxml_tree(res)
        expected = {
            "beats_sec": list(map(float, grid.beats_sec)),
            "beat_confidences": list(map(float, grid.beat_confidences)),
            "downbeat_indices": list(map(int, grid.downbeat_indices)),
            "pickup_beats": int(grid.pickup_beats),
            "tempo_bpm_median": float(grid.tempo_bpm_median),
            "metre_segments": _segments_json(grid.metre_segments),
            "key_fifths": int(res.key_fifths),
            "key_mode": res.key_mode,
            "pickup_quarters": float(meta.get("pickup_quarters", 0.0)),
            "trim_offset_sec": float(meta.get("trim_offset_sec", 0.0)),
            "key_segments": [list(s) for s in meta.get("key_segments", [])],
            "tempo_segments": [list(s) for s in meta.get("tempo_segments", [])],
            "metre_qpb_segments": [list(s) for s in meta.get("metre_qpb_segments", [])],
            "scale_probs": [float(v) for v in meta.get("scale_probs", [])],
            "notes": _qnotes_json(res.notes),
            "pedal_lines": [
                {"onset_beat": p.onset_beat, "offset_beat": p.offset_beat, "onset_quarter": p.onset_quarter,
                 "offset_quarter": p.offset_quarter}
                for p in res.pedal_lines
            ],
        }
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
        r.write(out_dir)
        segs = ", ".join(f"{s.time_signature.label} (bars {s.start_bar}-{s.end_bar})" for s in grid.metre_segments)
        w = r.windows
        print(f"{name}: {len(notes)} notes, {len(pedals)} pedals, trim {meta.get('trim_offset_sec', 0.0):.3f} s | "
              f"windows M1 {len(w['m1'])} BM {len(w['bm'])} P1 {len(w['m2_pass1'])} P2 {len(w['m2_pass2'])} | "
              f"key {res.key_fifths:+d} {res.key_mode} segs {meta.get('key_segments')} | "
              f"tempo {meta.get('tempo_segments')} | clefs {r.stages.get('clef_segments')} | "
              f"beats {len(grid.beats_sec)} bars {len(grid.downbeat_indices)} | {segs} | valid={val['valid']}")


if __name__ == "__main__":
    main()
