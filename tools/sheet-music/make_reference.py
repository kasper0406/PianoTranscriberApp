#!/usr/bin/env python3
"""Produce Python reference outputs of the midi-to-score pipeline for the app's sheet-music tests.

Runs `score_piece_m2` of a midi-to-score v0.4.3 checkout the way `score_midi.py` does (BeatMetre
refiner, `topk_rerank=1`, silence trimming on, `written_scale_check` and `local_octave_repair` off),
then `build_musicxml_tree(res, auto_clefs=True, detect_repeats=False)` with the v0.4.3 defaults
(`tidy_micro_rests`, `avoid_forward_in_tuplets`, `emit_dynamics`, `emit_ottava` and `detect_arpeggios`
on, no simplification), and again with `simplify="clean"` and `simplify="easy"`. Each input is scored
in one of two input modes, named in the fixture's `input.json`:

  sustain_extended  `offset_semantics=1.0`; note offsets already extended to the sounding length
                    (app library transcriptions from audio-to-midi v0.4.0, `score_midi.py
                    --sustain-extended`). MIDI files are parsed with `use_sustain_extended=True`.
  finger_release    `offset_semantics=0.0`; raw key-up offsets plus CC64 pedal intervals (what
                    audio-to-midi v0.5.0 `--finger-release --emit-pedal-cc` writes, which v0.3.0 is
                    trained for). MIDI files are parsed with `use_sustain_extended=False`.

Writes, per fixture, a directory with:

  input.json          the notes (with ids) and pedals fed to the scorer, and the input mode
  expected.json       final beat grid, metre segments, key/tempo/clef segments, per-note
                      quantisation / staff / voice / spelling, pedal lines, metadata
  expected.musicxml   the MusicXML 3.1 the Python exporter writes
  expected_clean.musicxml, expected_easy.musicxml
                      the same with `simplify="clean"` / `simplify="easy"`
  recordings.json +   every network window's inputs and raw outputs (JAX, FP32) as raw-DEFLATE
  recordings.f32z     compressed little-endian float32: Model 1, BeatMetre, Model 2 Pass 1 / Pass 2
  stages.json +       the inputs and outputs of every glue stage between the networks so each Swift
  stages.f64z         stage can be checked on its own (silence trimming, frames, stitched emissions,
                      the Rust reconciler DP and grid, the opening-beat prepend, BeatMetre features,
                      predictions and refinement with its keyword arguments, Model 2 grid inputs,
                      onset decoding, the lead shift and effective grid, staves, Pass-2 features,
                      the coupled duration / voice decoder with each of its passes, key segments
                      with their silence-gap sections, ps13 spelling, the augmented-unison
                      respelling, pedal lines, tempo / clef segments, the returned grid, and the
                      writer's rolled-chord detection, dynamics / hairpins and octave brackets);
                      numeric arrays as raw-DEFLATE little-endian float64

`score_piece_m2` also runs BeatMetre once more on the final grid for its `beat_level_confidence`
metadata (v0.4.2); the app does not use that metadata, so that run is not recorded.

The Swift tests replay the recorded raw model outputs through the ported glue and compare it
with `expected.*` and `stages.*`, and run the bundled Core ML models on the recorded inputs.

Inputs are either the app's decoder reference (`reference_events.json`: notes with
`onset_sec`/`offset_sec`/`midi_note`/`midi_velocity` and pedal intervals; already
sustain-extended sounding lengths) or MIDI files.

Usage:
  python make_reference.py --midi-to-score PATH --checkpoints DIR --out DIR \
      [--app-events NAME=reference_events.json ...] [--midi NAME=file.mid ...] \
      [--midi-fr NAME=file.mid ...] [--config-out FILE]
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

SUSTAIN_EXTENDED = "sustain_extended"
FINGER_RELEASE = "finger_release"
OFFSET_SEMANTICS = {SUSTAIN_EXTENDED: 1.0, FINGER_RELEASE: 0.0}


def _parse_named(items):
    out = []
    for it in items or []:
        name, _, path = it.partition("=")
        out.append((name, Path(path)))
    return out


def _deflate(raw: bytes) -> bytes:
    comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    return comp.compress(raw) + comp.flush()


def _jsonable(v):
    """Scalars as JSON values; non-finite floats as the strings "nan", "inf", "-inf"."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isfinite(f):
            return f
        return "nan" if math.isnan(f) else ("inf" if f > 0 else "-inf")
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return str(v)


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
        self.scratch: dict = {}  # values passed between wrappers of one run

    def stage(self, name: str, value) -> None:
        assert name not in self.stages, name
        self.stages[name] = value

    def arr(self, name: str, a) -> str:
        return self.f64.add(name, a)

    def write(self, out_dir: Path) -> None:
        idx32 = self.f32.write(out_dir / "recordings.f32z")
        (out_dir / "recordings.json").write_text(json.dumps({"arrays": idx32, **self.windows}, indent=1, allow_nan=False))
        idx64 = self.f64.write(out_dir / "stages.f64z")
        (out_dir / "stages.json").write_text(json.dumps({"arrays": idx64, **self.stages}, indent=1, allow_nan=False))


def _segments_json(segs):
    return [
        {"start_bar": s.start_bar, "end_bar": s.end_bar, "pulse_grouping_id": s.pulse_grouping_id,
         "written_ts_id": s.written_ts_id, "quarters_per_beat": s.quarters_per_beat,
         "runner_up_ts_id": s.runner_up_ts_id, "ts_margin": _jsonable(s.ts_margin),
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
        "debug": {k: _jsonable(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v)
                  for k, v in g.debug.items()},
    }


def _notes_json(notes):
    return [{"id": n.note_id, "onset": n.onset_sec, "offset": n.offset_sec, "pitch": n.pitch, "velocity": n.velocity}
            for n in notes]


def _pedals_json(pedals):
    return [{"onset": p.onset_sec, "offset": p.offset_sec, "value": p.value} for p in pedals]


def _pedal_lines_json(lines):
    return [{"onset_beat": p.onset_beat, "offset_beat": p.offset_beat, "onset_quarter": p.onset_quarter,
             "offset_quarter": p.offset_quarter} for p in lines]


def _qnotes_json(qnotes):
    return [
        {"id": q.note_id, "pitch": q.pitch, "onset_sec": q.onset_sec, "offset_sec": q.offset_sec,
         "velocity": q.velocity, "onset_beat": q.onset_beat, "duration_beat": q.duration_beat,
         "onset_quarter": q.onset_quarter, "duration_quarter": q.duration_quarter, "measure": q.measure,
         "beat_in_measure": q.beat_in_measure, "subdivision": q.subdivision, "staff": q.staff, "voice": q.voice,
         "step": q.step, "alter": q.alter, "octave": q.octave, "under_pedal": q.under_pedal, "is_grace": q.is_grace}
        for q in qnotes
    ]


def _bind(fn, args, kwargs) -> dict:
    """All arguments of a call, defaults applied, by parameter name."""
    ba = inspect.signature(fn).bind(*args, **kwargs)
    ba.apply_defaults()
    return dict(ba.arguments)


def _scalar_kwargs(bound: dict, skip=()) -> dict:
    return {k: _jsonable(v) for k, v in bound.items()
            if k not in skip and (v is None or isinstance(v, (bool, int, float, str, np.integer, np.floating)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi-to-score", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--app-events", action="append", help="NAME=reference_events.json (sustain_extended)")
    ap.add_argument("--midi", action="append", help="NAME=file.mid scored sustain_extended")
    ap.add_argument("--midi-fr", action="append", help="NAME=file.mid scored finger_release")
    ap.add_argument("--config-out", type=Path, help="write the resolved Model 1 calibration + ReconcilerConfig")
    args = ap.parse_args()

    sys.path.insert(0, str(args.midi_to_score.resolve()))
    import jax.numpy as jnp  # noqa: F401  (initialises JAX before the scorer modules)
    import scorer.musicxml as musicxml
    import scorer.pitch as pitch
    from scorer.asap_loader import parse_performance_midi
    from scorer.m2 import beat_metre_nnx, eval_m2, m2_decode, reconciler, train_model1, train_model2
    from scorer.m2.beat_metre_nnx import load_beat_metre_checkpoint
    from scorer.m2.reconciler import ReconcilerConfig
    from scorer.m2.train_model1 import load_model1_checkpoint
    from scorer.m2.train_model2 import load_model2_checkpoint
    from scorer.musicxml import build_musicxml_tree, validate_musicxml
    from scorer.types import NoteEvent, PedalInterval
    import xml.etree.ElementTree as ET

    # The Python reconciler silently falls back to its NumPy DP unless the installed Rust extension
    # has the v0.4.x (C ABI v5) signature; the references must come from the Rust DP.
    if reconciler._reconcile_dp_rust is None or not reconciler._rust_supports_v4_next:
        raise SystemExit("scorer_reconciler (v0.4.x, anchor_tempo / missed_beat_weight) is not installed")
    rust_params = inspect.signature(reconciler._reconcile_dp_rust).parameters
    for p in ("subbeat_probs", "max_ibi_delta_bins", "rubato_extra_cost", "subbeat_weight", "duration_normalize",
              "missed_beat_weight", "anchor_tempo", "anchor_max_drift_bins", "anchor_barline_drift_bins"):
        assert p in rust_params, f"scorer_reconciler lacks {p}"

    model1, m1_extra = load_model1_checkpoint(args.checkpoints / "model1_beat_tracker.pkl")
    model2, _ = load_model2_checkpoint(args.checkpoints / "model2_note_refiner.pkl")
    bm_model, _ = load_beat_metre_checkpoint(args.checkpoints / "beat_metre_transformer.pkl")
    # Core ML Pass 2 takes the Pass-1 input features, not a shared Pass-1 hidden state.
    assert not bool(getattr(model2.config, "shared_encoder", False)), "shared-encoder Model 2 is not supported"
    # v0.4.0: Model 1 reads the 12 cluster-periodicity channels, BeatMetre the 96 v4 features, and
    # Pass 2 has the full-window voice pointer (512 absolute predecessor columns + 2 specials).
    from scorer.m2.vocab import M1_INPUT_DIM_V7
    assert int(model1.config.input_dim) >= M1_INPUT_DIM_V7, model1.config.input_dim
    assert int(bm_model.config.feature_dim) == 96, bm_model.config.feature_dim
    assert bool(getattr(model2.pass2.config, "full_window_voice_pointer", False)), "expected the full-window voice pointer"
    cal = m1_extra.get("calibration", {})

    # The ReconcilerConfig score_piece_m2 builds from the checkpoint calibration (fields the
    # calibration lacks keep their dataclass defaults).
    rc_dict = cal.get("reconciler_config")
    valid_fields = set(ReconcilerConfig.__dataclass_fields__)
    rec_cfg = (ReconcilerConfig(**{k: v for k, v in rc_dict.items() if k in valid_fields})
               if isinstance(rc_dict, dict) else ReconcilerConfig())

    if args.config_out:
        cfg = {
            "source": "midi-to-score v0.4.0 checkpoints/model1_beat_tracker.pkl extra.calibration, "
                      "resolved to the full ReconcilerConfig score_piece_m2 uses",
            "event_temp": float(cal.get("event_temp", 1.0)),
            "event_bias": [float(v) for v in (cal.get("event_bias") or [0.0, 0.0, 0.0])],
            "reconciler": {k: getattr(rec_cfg, k) for k in ReconcilerConfig.__dataclass_fields__},
            "calibration_reconciler_keys": sorted((rc_dict or {}).keys()),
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
        r = R()
        r.stage("m2_window_starts", starts)
        out = orig_ppm2(model2_, notes, pedals, grid, batch_size=batch_size, **kw)
        res, diag = out if isinstance(out, tuple) else (out, {})
        eff = diag.get("effective_grid", grid)
        # Lead shift: predict_piece_model2 prepends `lead_shift` beats when a non-grace onset decodes
        # before beat 0 (only with allow_negative_lead) and shifts onsets and beat modes by it.
        lead_shift = len(eff.beats_sec) - len(grid.beats_sec)
        raw_modes = r.scratch["raw_beat_modes"]
        shifted_modes = {int(k) + lead_shift: v for k, v in raw_modes.items()}
        sc = r.scratch
        r.stage("m2_lead_shift", {
            "lead_shift": int(lead_shift),
            "raw_onset_beats": sc["raw_onset_beats_ref"],
            "onset_beats": r.arr("m2_lead_shift_onset_beats", sc["shifted_onset_beats"]),
            "beat_modes": {str(k): v for k, v in sorted(shifted_modes.items())},
        })
        # The subdivision of every note follows the shifted beat modes.
        for q in res.notes:
            mode = shifted_modes.get(int(math.floor(q.onset_beat)), "binary")
            assert q.subdivision == (3 if mode == "ternary" else 4)
        r.stage("m2_effective_grid", _grid_json(r, "m2_effective_grid", eff))
        return out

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
        if holder.get("bm_final"):
            # The beat_level_confidence run on the final grid (after refinement): not recorded.
            holder["bm_real_rows"] = 0
            return orig_pbm(model, notes, pedals, beats_sec, m1_preds=m1_preds, batch_size=batch_size)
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
            R().stage("trim", {"trim_offset_sec": off, "notes": _notes_json(wn), "pedals": _pedals_json(wp),
                               "kwargs": _scalar_kwargs(_bind(orig, (notes, pedals), kw), skip=("notes", "pedals"))})
            return wn, wp, off
        return f

    def encode_frames(orig):
        def f(notes, pedals, **kw):
            x = orig(notes, pedals, **kw)
            R().stage("m1_frames", {"x": R().arr("m1_frames_x", x),
                                    "kwargs": _scalar_kwargs(_bind(orig, (notes, pedals), kw),
                                                             skip=("notes", "pedals"))})
            return x
        return f

    def ppm1(orig):
        def f(*a, **kw):
            em = orig(*a, **kw)
            r = R()
            r.stage("emissions", {k: r.arr(f"emissions_{k}", v) for k, v in em.items()})
            r.scratch["emissions"] = em
            return em
        return f

    dp_inputs = ("event_probs", "ibi_probs", "subframe", "grp_logits", "chg_probs")
    dp_emission_keys = ("event_probs", "ibi_probs", "subframe", "grouping_logits", "ts_change_probs")

    def dp_rust(orig):
        def f(*a, **kw):
            beats, dbs, grps, confs, score, num_c = orig(*a, **kw)
            r = R()
            bound = _bind(orig, a, kw)
            em = r.scratch["emissions"]
            inputs = {}
            # The DP's array inputs are the stitched emissions (stage `emissions`) as passed.
            for p, ek in zip(dp_inputs, dp_emission_keys):
                assert np.array_equal(np.asarray(bound[p]), np.asarray(em[ek])), p
                inputs[p] = f"emissions_{ek}"
            for p, ek in (("phase_sc", "phase_sc"), ("subbeat_probs", "subbeat_probs")):
                if bound[p] is None:
                    inputs[p] = None
                else:
                    assert np.array_equal(np.asarray(bound[p]), np.asarray(em[ek])), p
                    inputs[p] = f"emissions_{ek}"
            inputs["ibi_prior"] = None if bound["ibi_prior"] is None else r.arr("dp_ibi_prior", bound["ibi_prior"])
            r.stage("reconciler_dp", {
                "inputs": inputs,
                "locked_db_frames": [int(v) for v in bound["locked_db_frames"]],
                "locked_db_times": [float(v) for v in bound["locked_db_times"]],
                "locked_beat_frames": [int(v) for v in bound["locked_beat_frames"]],
                "locked_beat_times": [float(v) for v in bound["locked_beat_times"]],
                "grouping_locks": _jsonable(list(bound["grouping_locks"])),
                "tempo_scale_locks": _jsonable(list(bound["tempo_scale_locks"])),
                "config": _scalar_kwargs(bound, skip=set(dp_inputs) | {"phase_sc", "subbeat_probs", "ibi_prior"}),
                "beats_sec": r.arr("dp_beats_sec", np.asarray(beats, dtype=np.float64)),
                "beat_confs": r.arr("dp_beat_confs", np.asarray(confs, dtype=np.float64)),
                "downbeat_indices": [int(i) for i in dbs], "bar_groupings": [int(g) for g in grps],
                "dp_score": float(score), "num_candidates": int(num_c),
            })
            return beats, dbs, grps, confs, score, num_c
        return f

    def reconcile(orig):
        def f(em, **kw):
            g = orig(em, **kw)
            R().stage("grid_reconciled", _grid_json(R(), "grid_reconciled", g))
            return g
        return f

    def prepend(orig):
        def f(grid, notes, **kw):
            g = orig(grid, notes, **kw)
            r = R()
            st = _grid_json(r, "grid_prepended", g)
            st["prepended_beats"] = len(g.beats_sec) - len(grid.beats_sec)
            st["kwargs"] = _scalar_kwargs(_bind(orig, (grid, notes), kw), skip=("grid", "notes", "locks"))
            r.stage("grid_prepended", st)
            return g
        return f

    def bm_feats(orig):
        def f(notes, pedals, beats_sec, m1_preds=None, **kw):
            x = orig(notes, pedals, beats_sec, m1_preds=m1_preds, **kw)
            if holder.get("bm_final"):
                return x
            R().stage("bm_features", {"x": R().arr("bm_features_x", x),
                                      "kwargs": _scalar_kwargs(_bind(orig, (notes, pedals, beats_sec), {"m1_preds": m1_preds, **kw}),
                                                               skip=("notes", "pedals", "beats_sec", "m1_preds"))})
            return x
        return f

    def ts_peaks(orig):
        def f(beats_sec, m1_preds):
            out = orig(beats_sec, m1_preds)
            R().scratch["ts_change_peaks"] = np.asarray(out, dtype=np.float64)
            return out
        return f

    def refine(orig):
        def f(grid, bm_preds, **kw):
            g = orig(grid, bm_preds, **kw)
            r = R()
            bound = _bind(orig, (grid, bm_preds), kw)
            em = r.scratch["emissions"]
            m1 = kw.get("m1_preds")
            r.stage("bm_refine_in", {
                "grid": "grid_prepended",
                "bm_preds": "bm_predict",
                "m1_preds": None if m1 is None else ("emissions" if m1 is em else "other"),
                "called_with": sorted(kw.keys()),
                "kwargs": _scalar_kwargs(bound, skip=("grid", "bm_preds", "m1_preds")),
                "ts_change_peaks": r.arr("bm_refine_ts_change_peaks", r.scratch.pop("ts_change_peaks")),
            })
            r.stage("grid_refined", _grid_json(r, "grid_refined", g))
            holder["bm_final"] = True
            return g
        return f

    def grid_inputs(orig):
        def f(notes, pedals, grid, **kw):
            out = orig(notes, pedals, grid, **kw)
            names = ("beat_pos", "beat_in_bar", "ibi", "grouping", "qpb", "conf")
            st = {n: R().arr(f"m2_grid_{n}", v) for n, v in zip(names, out)}
            st["kwargs"] = _scalar_kwargs(_bind(orig, (notes, pedals, grid), kw), skip=("notes", "pedals", "grid"))
            R().stage("m2_grid_inputs", st)
            R().scratch["b_pos"] = out[0]
            return out
        return f

    def onsets(orig):
        def f(notes, b_pos, onset_logits, grid, **kw):
            ob, grace, classes, modes = orig(notes, b_pos, onset_logits, grid, **kw)
            r = R()
            assert np.array_equal(np.asarray(b_pos), np.asarray(r.scratch["b_pos"]))
            r.stage("m2_onset_decode", {
                "b_pos": "m2_grid_beat_pos",
                "onset_logits": r.arr("m2_stitched_onset_logits", onset_logits),
                "kwargs": _scalar_kwargs(_bind(orig, (notes, b_pos, onset_logits, grid), kw),
                                         skip=("notes", "b_pos", "onset_logits", "grid")),
                "onset_beats": r.arr("m2_onset_beats_raw", ob), "is_grace": r.arr("m2_onset_is_grace", grace),
                "onset_classes": r.arr("m2_onset_classes", classes),
                "beat_modes": {str(k): v for k, v in sorted(modes.items())},
            })
            r.scratch["raw_onset_beats_ref"] = "m2_onset_beats_raw"
            r.scratch["raw_beat_modes"] = dict(modes)
            return ob, grace, classes, modes
        return f

    def staves(orig):
        def f(notes, onset_beats, staff_logits):
            s = orig(notes, onset_beats, staff_logits)
            r = R()
            r.scratch["shifted_onset_beats"] = np.array(onset_beats, dtype=np.float64)
            r.stage("m2_staves", {"onset_beats": "m2_lead_shift_onset_beats",
                                  "staff_logits": r.arr("m2_stitched_staff_logits", staff_logits),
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
            bound = _bind(orig, a, kw)
            st = {"x": R().arr("m2_pass2_extra_x", x), "grid": "m2_effective_grid",
                  "kwargs": _scalar_kwargs(bound, skip=("notes", "grid", "onset_beats", "staff_ids"))}
            R().stage("m2_pass2_extra", st)
            return x
        return f

    def coupled(orig):
        # decode_durations_and_voices_coupled: top-K duration candidates -> voice beam -> lane-aware
        # duration refinement -> second voice pass (-> refinement again if the voices changed).
        def f(notes, grid, onset_beats, staff_ids, dur_logits, dur_log_q, is_grace, qnotes, **kw):
            r = R()
            bound = _bind(orig, (notes, grid, onset_beats, staff_ids, dur_logits, dur_log_q, is_grace, qnotes), kw)
            assert bound["voice_logits"] is None, "v0.4.x passes stitched voice log-probabilities"
            peds = bound["pedals"]
            vlb, vsp = bound["voice_lookback_logp"], bound["acc_v_spec"]
            st = {
                "grid": "m2_effective_grid",
                "onset_beats": "m2_lead_shift_onset_beats",
                "staff_ids": "m2_staff_ids",
                "is_grace_in": r.arr("m2_duration_is_grace_in", is_grace),
                "pedals": None if peds is None else _pedals_json(peds),
                "called_with": sorted(kw.keys()),
                "kwargs": _scalar_kwargs(bound, skip=("notes", "grid", "pedals", "qnotes")),
                "duration_logits": r.arr("m2_stitched_duration_logits", dur_logits),
                "duration_log_q": r.arr("m2_stitched_duration_log_q", dur_log_q),
                "acc_v_spec": r.arr("m2_stitched_v_spec", vsp),
                "voice_lookback_logp": r.arr("m2_stitched_v_lookback", vlb),
                "qnotes_in": _qnotes_json(qnotes),
            }
            r.scratch["voice_passes"] = []
            r.scratch["lane_refines"] = []
            dq, grace, classes = orig(notes, grid, onset_beats, staff_ids, dur_logits, dur_log_q, is_grace, qnotes, **kw)
            st.update({
                "duration_quarters": r.arr("m2_duration_quarters", dq),
                "is_grace": r.arr("m2_duration_is_grace", grace), "classes": r.arr("m2_duration_classes", classes),
                "qnotes_out": _qnotes_json(qnotes),
            })
            r.stage("m2_coupled", st)
            r.stage("m2_voice_passes", r.scratch.pop("voice_passes"))
            r.stage("m2_lane_refines", r.scratch.pop("lane_refines"))
            r.stage("m2_voices", [int(q.voice) for q in qnotes])
            return dq, grace, classes
        return f

    def dur_candidates(orig):
        def f(notes, grid, onset_beats, duration_logits, duration_log_q, is_grace, **kw):
            out = orig(notes, grid, onset_beats, duration_logits, duration_log_q, is_grace, **kw)
            r = R()
            bound = _bind(orig, (notes, grid, onset_beats, duration_logits, duration_log_q, is_grace), kw)
            r.stage("m2_dur_candidates", {
                "kwargs": _scalar_kwargs(bound, skip=("notes", "grid", "pedals")),
                **{k: r.arr(f"m2_cand_{k}", v) for k, v in out.items()},
            })
            return out
        return f

    def voices(orig):
        def f(qnotes, **kw):
            r = R()
            bound = _bind(orig, (qnotes,), kw)
            assert bound.get("edge_sum") is None and bound.get("edge_w") is None, "v0.4.x passes no pairwise voice edges"
            assert bound["voice_logits"] is None
            entry = {"qnotes": _qnotes_json(qnotes),
                     "kwargs": _scalar_kwargs(bound, skip=("qnotes", "edge_sum", "edge_w", "acc_v_spec",
                                                           "voice_lookback_logp", "voice_logits"))}
            out = orig(qnotes, **kw)
            entry["voices"] = [int(q.voice) for q in qnotes]
            r.scratch["voice_passes"].append(entry)
            return out
        return f

    def lane_refine(orig):
        def f(cand_info, staff_ids, voice_ids, **kw):
            r = R()
            dq, grace, classes = orig(cand_info, staff_ids, voice_ids, **kw)
            r.scratch["lane_refines"].append({
                "voice_ids": [int(v) for v in voice_ids],
                "kwargs": _scalar_kwargs(_bind(orig, (cand_info, staff_ids, voice_ids), kw),
                                         skip=("cand_info", "staff_ids", "voice_ids")),
                "duration_quarters": [float(v) for v in dq], "is_grace": [bool(v) for v in grace],
                "classes": [int(v) for v in classes],
            })
            return dq, grace, classes
        return f

    def aug_unisons(orig):
        def f(notes, **kw):
            r = R()
            before = [[q.step, int(q.alter), int(q.octave)] for q in notes]
            ks = kw.get("key_segments")
            changed = orig(notes, **kw)
            r.stage("m2_aug_unisons", {
                "kwargs": _scalar_kwargs(_bind(orig, (notes,), kw), skip=("notes", "key_segments")),
                "key_segments": None if ks is None else [list(s) for s in ks],
                "spellings_in": before,
                "spellings": [[q.step, int(q.alter), int(q.octave)] for q in notes],
                "changed": int(changed),
            })
            return changed
        return f

    def key_segments(orig):
        def f(notes, **kw):
            segs = orig(notes, **kw)
            bound = _bind(orig_pitch_kseg, (notes,), kw)
            R().stage("key_segments", {"initial_key": list(kw.get("initial_key") or []),
                                       "kwargs": _scalar_kwargs(bound, skip=("notes",)),
                                       "segments": [list(s) for s in segs],
                                       "calls": R().scratch.pop("key_segment_calls")})
            return segs
        return f

    # Every call of pitch.estimate_key_segments, including its silence-gap recursion into sections.
    orig_pitch_kseg = pitch.estimate_key_segments
    kseg_depth = [0]

    def pitch_kseg(notes, **kw):
        calls = R().scratch.setdefault("key_segment_calls", [])
        entry = {"depth": kseg_depth[0], "num_notes": len(notes),
                 "measures": [int(n.measure) for n in notes],
                 "initial_key": None if kw.get("initial_key") is None else list(kw["initial_key"]),
                 "kwargs": _scalar_kwargs(_bind(orig_pitch_kseg, (notes,), kw), skip=("notes",))}
        calls.append(entry)
        kseg_depth[0] += 1
        try:
            segs = orig_pitch_kseg(notes, **kw)
        finally:
            kseg_depth[0] -= 1
        entry["segments"] = [list(s) for s in segs]
        return segs

    pitch.estimate_key_segments = pitch_kseg
    train_model2.estimate_key_segments = pitch_kseg

    def note_kfs(orig):
        def f(*a, **kw):
            out = orig(*a, **kw)
            R().stage("note_key_fifths", [int(v) for v in out])
            return out
        return f

    def spelling_ps13(orig):
        def f(pitches_, **kw):
            out = orig(pitches_, **kw)
            bound = _bind(orig, (pitches_,), kw)
            nkf = bound["note_key_fifths"]
            R().stage("m2_spelling_ps13", {
                "pitches": [int(p) for p in pitches_],
                "note_key_fifths": None if nkf is None else [int(v) for v in nkf],
                "kwargs": _scalar_kwargs(bound, skip=("pitches", "note_key_fifths")),
                "spellings": [list(s) for s in out],
            })
            return out
        return f

    def neural_spelling(orig):
        def f(*a, **kw):
            raise AssertionError("v0.4.x score_piece_m2 must not use neural spelling")
        return f

    def pedals_simplify(orig):
        def f(pedals_, grid, **kw):
            lines = orig(pedals_, grid, **kw)
            R().stage("pedal_lines", {
                "pedals": _pedals_json(pedals_), "grid": "m2_effective_grid",
                "kwargs": _scalar_kwargs(_bind(orig, (pedals_, grid), kw), skip=("pedals", "beat_grid")),
                "lines": _pedal_lines_json(lines),
            })
            return lines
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
            if holder.get("xml_record"):
                R().stage("clef_segments", {str(k): [list(s) for s in v] for k, v in sorted(out.items())})
            return out
        return f

    wrap(eval_m2, "trim_performance_silence", trim)
    wrap(eval_m2, "encode_piece_frames", encode_frames)
    wrap(eval_m2, "predict_piece_model1", ppm1)
    wrap(reconciler, "_reconcile_dp_rust", dp_rust)
    wrap(eval_m2, "reconcile_beats_semi_markov", reconcile)
    wrap(eval_m2, "prepend_opening_beats_for_notes", prepend)
    wrap(beat_metre_nnx, "extract_beat_sync_features", bm_feats)
    wrap(beat_metre_nnx, "_extract_beat_ts_change_peaks", ts_peaks)
    wrap(eval_m2, "refine_grid_with_beat_metre", refine)
    wrap(train_model2, "extract_note_grid_inputs", grid_inputs)
    wrap(train_model2, "decode_onsets_structured", onsets)
    wrap(train_model2, "decode_staves_viterbi", staves)
    wrap(train_model2, "estimate_key_signature", key_sig)
    wrap(train_model2, "build_pass2_extra_features", pass2_extra)
    wrap(train_model2, "decode_durations_and_voices_coupled", coupled)
    wrap(m2_decode, "compute_duration_candidates", dur_candidates)
    wrap(m2_decode, "assign_voices_structured", voices)
    wrap(m2_decode, "refine_durations_by_voice_lane", lane_refine)
    wrap(train_model2, "fix_simultaneous_augmented_unisons", aug_unisons)
    wrap(train_model2, "estimate_key_segments", key_segments)
    wrap(train_model2, "key_fifths_for_notes", note_kfs)
    wrap(train_model2, "spell_pitches_ps13", spelling_ps13)
    wrap(train_model2, "decode_pitch_spelling_neural", neural_spelling)
    wrap(train_model2, "simplify_pedals", pedals_simplify)
    wrap(train_model2, "estimate_tempo_segments", tempo_segments)
    wrap(musicxml, "estimate_clef_segments", clef_segments)

    # --- v0.4.3 engraving stages of build_musicxml_tree (recorded for the default document only) --
    def rolled_chords(orig):
        def f(qnotes, **kw):
            out = orig(qnotes, **kw)
            if holder.get("xml_record"):
                calls = R().stages.setdefault("arpeggios", [])
                calls.append({
                    "num_notes": len(qnotes),
                    "measure_map_rows": len(kw.get("measure_map") or []),
                    "groups": [{"group_id": g.group_id, "staff": g.staff, "direction": g.direction,
                                "note_indices": list(g.note_indices), "anchor_onset_quarter": g.anchor_onset_quarter,
                                "anchor_measure": g.anchor_measure, "span_sec": g.span_sec,
                                "pitch_span": g.pitch_span} for g in out.groups],
                    "adjusted_notes": {str(i): [n.onset_quarter, n.duration_quarter, n.onset_beat, n.duration_beat,
                                                n.measure, n.beat_in_measure, n.subdivision]
                                       for i, n in sorted((i, out.adjusted_notes[i]) for i in out.adjustments)},
                })
            return out
        return f

    def dynamics(orig):
        def f(qnotes, layout, **kw):
            dyns, wedges = orig(qnotes, layout, **kw)
            if holder.get("xml_record"):
                R().stage("dynamics", {
                    "events": [[d.measure, d.onset_div, d.staff, d.marking] for d in dyns],
                    "wedges": [[w.start_measure, w.start_div, w.end_measure, w.end_div, w.kind] for w in wedges],
                })
            return dyns, wedges
        return f

    def ottava(orig):
        def f(qnotes, clef_segs, layout, **kw):
            spans = orig(qnotes, clef_segs, layout, **kw)
            if holder.get("xml_record"):
                R().stage("ottava", {
                    "num_notes": len(qnotes),
                    "spans": [[s.staff, s.start_measure, s.start_div, s.end_measure, s.end_div, s.shift_type, s.size]
                              for s in spans],
                })
            return spans
        return f

    wrap(musicxml, "detect_rolled_chords", rolled_chords)
    wrap(musicxml, "estimate_dynamics_and_wedges", dynamics)
    wrap(musicxml, "estimate_ottava_spans", ottava)

    jobs = []
    for name, path in _parse_named(args.app_events):
        d = json.loads(path.read_text())
        notes = [
            NoteEvent(float(n["onset_sec"]), float(n["offset_sec"]), int(n["midi_note"]), int(n["midi_velocity"]), f"n{i}")
            for i, n in enumerate(d["notes"])
        ]
        pedals = [PedalInterval(float(p["onset_sec"]), float(p["offset_sec"]), 1.0) for p in d["pedals"]]
        jobs.append((name, notes, pedals, f"app decoder reference {path.name}", SUSTAIN_EXTENDED))
    for name, path in _parse_named(args.midi):
        notes, pedals = parse_performance_midi(path, use_sustain_extended=True)
        jobs.append((name, notes, pedals, f"MIDI {path.name} (sustain-extended)", SUSTAIN_EXTENDED))
    for name, path in _parse_named(args.midi_fr):
        notes, pedals = parse_performance_midi(path, use_sustain_extended=False)
        jobs.append((name, notes, pedals, f"MIDI {path.name} (finger-release key-up offsets + CC64 pedals)",
                     FINGER_RELEASE))

    for name, notes, pedals, source, mode in jobs:
        out_dir = args.out / name
        out_dir.mkdir(parents=True, exist_ok=True)
        r = Recorder()
        holder["r"] = r
        holder["bm_final"] = False
        offset_semantics = OFFSET_SEMANTICS[mode]

        res, grid = eval_m2.score_piece_m2(
            notes, pedals, model1=model1, model1_extra=m1_extra, model2=model2, beat_metre_model=bm_model,
            topk_rerank=1, offset_semantics=offset_semantics, title=name, composer="",
        )
        assert "reconciler_dp" in r.stages, "the Rust reconciler DP did not run"
        r.stage("grid_final", _grid_json(r, "grid_final", grid))

        (out_dir / "input.json").write_text(json.dumps({
            "source": source,
            "title": name,
            "input_mode": mode,
            "offset_semantics": offset_semantics,
            "notes": _notes_json(notes),
            "pedals": _pedals_json(pedals),
        }, indent=1))

        meta = res.metadata
        holder["xml_record"] = True
        tree = build_musicxml_tree(res, auto_clefs=True, detect_repeats=False)
        holder["xml_record"] = False
        simplified = {mode_s: build_musicxml_tree(res, auto_clefs=True, detect_repeats=False, simplify=mode_s)
                      for mode_s in ("clean", "easy")}
        expected = {
            "input_mode": mode,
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
            "measure_map": meta.get("measure_map", []),
            "notes": _qnotes_json(res.notes),
            "pedal_lines": _pedal_lines_json(res.pedal_lines),
        }
        xml_body = ET.tostring(tree.getroot(), encoding="unicode")
        header = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n'
        )
        xml_path = out_dir / "expected.musicxml"
        xml_path.write_text(header + xml_body + "\n", encoding="utf-8")
        for mode_s, tree_s in simplified.items():
            (out_dir / f"expected_{mode_s}.musicxml").write_text(
                header + ET.tostring(tree_s.getroot(), encoding="unicode") + "\n", encoding="utf-8")
        val = validate_musicxml(xml_path)
        expected["validation"] = {k: v for k, v in val.items() if k != "path"}
        (out_dir / "expected.json").write_text(json.dumps(expected, indent=1, allow_nan=False))
        r.write(out_dir)
        segs = ", ".join(f"{s.time_signature.label} (bars {s.start_bar}-{s.end_bar})" for s in grid.metre_segments)
        w = r.windows
        st = r.stages
        print(f"{name} [{mode}]: {len(notes)} notes, {len(pedals)} pedals, trim {meta.get('trim_offset_sec', 0.0):.3f} s | "
              f"windows M1 {len(w['m1'])} BM {len(w['bm'])} P1 {len(w['m2_pass1'])} P2 {len(w['m2_pass2'])} | "
              f"prepended {st['grid_prepended']['prepended_beats']} lead_shift {st['m2_lead_shift']['lead_shift']} | "
              f"key {res.key_fifths:+d} {res.key_mode} segs {meta.get('key_segments')} | "
              f"tempo {meta.get('tempo_segments')} | clefs {st.get('clef_segments')} | "
              f"beats {len(grid.beats_sec)} bars {len(grid.downbeat_indices)} pickup {grid.pickup_beats} | {segs} | "
              f"valid={val['valid']}")


if __name__ == "__main__":
    main()
