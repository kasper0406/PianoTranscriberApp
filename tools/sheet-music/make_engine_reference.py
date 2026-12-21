#!/usr/bin/env python3
"""Reference outputs of midi-to-score's own pipeline for the app's engine tests.

For every case directory under the fixtures folder that has an `input.json`, runs upstream's
`score_piece_m2` the way `score_midi.py` does (the v1.0.0 Rust `score-engine` session driven by
the JAX FP32 networks from the release checkpoints, the long beat tracker and BeatMetre on, `topk_rerank=1`, silence
trimming on) with the case's notes, pedals, offset semantics, title, composer and user locks, and
writes upstream's MusicXML with `scorer.musicxml.export_musicxml`:

  expected.musicxml              repeats as upstream detects them (its default)
  expected_unfolded.musicxml     `repeat_config=RepeatConfig(min_bars=1_000_000)`: no repeat qualifies
  expected_clean_unfolded.musicxml, expected_easy_unfolded.musicxml
                                 the same with `simplify="clean"` / `"easy"`
  expected_clean.musicxml, expected_easy.musicxml
                                 `simplify="clean"` / `"easy"` with upstream's default repeat detection
  expected_score.json            the result's measure map, repeat map, key segments, grid, metre
                                 segments and quantised notes
  models.json + models.f32z      every network row the session asked for: the SHA-256 of each
                                 input tensor row (little-endian float32, C order, batch row
                                 removed), the request's contract key, and the JAX outputs for that row (raw-DEFLATE
                                 little-endian float32, offsets in models.json)

The app's test answers the engine's model requests only with these outputs, and only when its
inputs hash to a recorded row, so the app's notes, offsets, options and locks must reach the
engine exactly as upstream's own pipeline passes them.

`input.json`: {"title", "composer", "input_mode": "sustain_extended" | "key_release",
"notes": [{"id", "onset", "offset", "pitch", "velocity"}], "pedals": [{"onset", "offset", "value"}],
"locks": [{"kind", "time_sec", "end_time_sec", "value"}]} (pedals and locks optional; lock kinds
as upstream's `UserOverrideLock`: downbeat, beat, grouping, tempo_scale, written_ts).

Usage (from a v1.0.0 checkout with `scorer._native` built, JAX on the CPU):
  JAX_PLATFORMS=cpu python make_engine_reference.py <midi-to-score dir> <checkpoints dir> <fixtures dir>
"""
import hashlib
import json
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from scorer.m2 import eval_m2  # noqa: E402
from scorer.m2.beat_metre_nnx import load_beat_metre_checkpoint  # noqa: E402
from scorer.m2.beatgrid_v2 import UserOverrideLock  # noqa: E402
from scorer.m2.vocab import PULSE_GROUPING_NAMES, WRITTEN_TS_NAMES, compatible_written_ts_ids  # noqa: E402
from scorer.m2.model1_long_nnx import load_model1_long_checkpoint  # noqa: E402
from scorer.m2.train_model1 import load_model1_checkpoint  # noqa: E402
from scorer.m2.train_model2 import load_model2_checkpoint  # noqa: E402
from scorer.musicxml import export_musicxml  # noqa: E402
from scorer.repeats import RepeatConfig  # noqa: E402
from scorer.types import NoteEvent, PedalInterval  # noqa: E402

UPSTREAM = Path(sys.argv[1])
CKPT = Path(sys.argv[2])
FIXTURES = Path(sys.argv[3])
APP_CONFIG = Path(__file__).resolve().parents[2] / "PianoTranscriber/Resources/MidiToScoreRuntimeConfig.json"

# The engine's input tensor names, as the bundled runtime_config.json gives them (Python's request
# dict always says x for the beat positions BeatMetre calls x_beats).
EVENT_INPUTS = {"ev_feats": "ev_feats", "ev_times": "ev_times", "ev_mask": "ev_mask"}
INPUT_NAMES = {
    "model1": {"x": "x", "valid_mask": "valid_mask", "x_global": "x_global", "global_mask": "global_mask", **EVENT_INPUTS},
    "model1_long": {"x": "x", "valid_mask": "valid_mask", **EVENT_INPUTS},
    "beat_metre": {"x": "x_beats", "valid_mask": "valid_mask"},
    "model2_pass1": {"x": "x", "valid_mask": "valid_mask"},
    "model2_pass2": {"x": "x", "valid_mask": "valid_mask"},
}
NO_REPEATS = RepeatConfig(min_bars=1_000_000)


def row_digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()


class Recorder:
    """Wraps a NativeSession: records each request's input rows and the outputs submitted for it."""

    def __init__(self, sess, rows):
        self.sess, self.rows, self.pending = sess, rows, {}

    def next(self):
        req = self.sess.next()
        if isinstance(req, dict):
            self.pending[int(req["request_id"])] = req
        return req

    def submit(self, req_id, payload):
        req = self.pending.pop(int(req_id))
        kind = str(req["model_kind"])
        names = INPUT_NAMES[kind]
        batch = np.asarray(req["x"]).shape[0]
        for b in range(batch):
            inputs = {names[k]: row_digest(np.asarray(req[k])[b]) for k in names if req.get(k) is not None}
            outputs = {k: np.ascontiguousarray(np.asarray(v, dtype=np.float32)[b]) for k, v in payload.items()}
            self.rows.append((kind, str(req.get("contract_key") or ""), inputs, outputs))
        return self.sess.submit(req_id, payload)

    def take_result(self):
        return self.sess.take_result()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    """What the references were made from, so they can be made again."""
    commit = subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(UPSTREAM), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return {
        "upstream_commit": commit,
        "upstream_tracked_changes": bool(dirty),
        "checkpoints_sha256": {p.name: sha256_file(p) for p in sorted(CKPT.glob("*.pkl"))},
        # The engine configuration the app's tests replay these with (exported with these checkpoints).
        "app_runtime_config_sha256": sha256_file(APP_CONFIG),
        "batch_sizes": 1,
        "jax_platform": "cpu",
    }


def main():
    m1, m1x = load_model1_checkpoint(CKPT / "model1_beat_tracker.pkl")
    m1l, m1lx = load_model1_long_checkpoint(CKPT / "model1_long_beat_tracker.pkl")
    m2, m2x = load_model2_checkpoint(CKPT / "model2_note_refiner.pkl")
    bm, bmx = load_beat_metre_checkpoint(CKPT / "beat_metre_transformer.pkl")
    original = eval_m2._run_native_session_with_jax
    # One window per network call, as the app runs its Core ML models (batch dimension 1).
    original_kwargs = eval_m2._session_model_kwargs

    def batch_one(**kw):
        out = original_kwargs(**kw)
        out["beat_metre_batch_size"] = 1
        out["model2_batch_size"] = 1
        if "model1_batch_size" in out:
            out["model1_batch_size"] = 1
        return out

    eval_m2._session_model_kwargs = batch_one
    (FIXTURES / "PROVENANCE.json").write_text(json.dumps(provenance(), indent=1, sort_keys=True) + "\n")
    # The lock vocabularies: which written time signatures each pulse grouping honours.
    vocabulary = {
        "written_ts_names": list(WRITTEN_TS_NAMES),
        "pulse_grouping_names": list(PULSE_GROUPING_NAMES),
        "compatible_written_ts_ids": [list(compatible_written_ts_ids(g)) for g in range(len(PULSE_GROUPING_NAMES))],
    }
    (FIXTURES / "vocabulary.json").write_text(json.dumps(vocabulary, indent=1) + "\n")

    for case in sorted(p.parent for p in FIXTURES.glob("*/input.json")):
        spec = json.loads((case / "input.json").read_text())
        sustain = spec["input_mode"] == "sustain_extended"
        # As upstream reads a performance MIDI file (`parse_performance_midi`), and the app its notes:
        # a note that does not end after it starts sounds for 20 ms; velocities are 1...127.
        notes = [NoteEvent(onset_sec=n["onset"], offset_sec=n["offset"] if n["offset"] > n["onset"] else n["onset"] + 0.02,
                           pitch=n["pitch"], velocity=min(127, max(1, n["velocity"])), note_id=n["id"])
                 for n in spec["notes"]]
        pedals = [PedalInterval(onset_sec=p["onset"], offset_sec=p["offset"], value=p.get("value", 1.0))
                  for p in spec.get("pedals", [])]
        locks = [UserOverrideLock(kind=lk["kind"], time_sec=lk["time_sec"], end_time_sec=lk.get("end_time_sec"),
                                  value=lk.get("value")) for lk in spec.get("locks", [])]
        rows = []
        eval_m2._run_native_session_with_jax = lambda sess, **kw: original(Recorder(sess, rows), **kw)
        try:
            result, _ = eval_m2.score_piece_m2(
                notes, pedals, model1=m1, model1_extra=m1x, model1_long=m1l, model1_long_extra=m1lx, model2=m2, model2_extra=m2x,
                beat_metre_model=bm, beat_metre_extra=bmx, topk_rerank=1,
                offset_semantics=1.0 if sustain else 0.0, locks=locks,
                title=spec["title"], composer=spec.get("composer", ""), use_rust=True)
        finally:
            eval_m2._run_native_session_with_jax = original

        export_musicxml(result, case / "expected.musicxml")
        export_musicxml(result, case / "expected_clean.musicxml", simplify="clean")
        export_musicxml(result, case / "expected_easy.musicxml", simplify="easy")
        export_musicxml(result, case / "expected_unfolded.musicxml", repeat_config=NO_REPEATS)
        for mode in ("clean", "easy"):
            export_musicxml(result, case / f"expected_{mode}_unfolded.musicxml", simplify=mode, repeat_config=NO_REPEATS)

        meta = result.metadata
        grid = result.beat_grid
        score = {
            "measure_map": meta.get("measure_map"),
            "repeat_map": meta.get("repeat_map"),
            "key_segments": meta.get("key_segments"),
            "key_fifths": result.key_fifths,
            "key_mode": result.key_mode,
            "trim_offset_sec": meta.get("trim_offset_sec"),
            "beats_sec": [float(b) for b in getattr(grid, "beats_sec", [])],
            "downbeat_indices": [int(i) for i in getattr(grid, "downbeat_indices", [])],
            "pickup_beats": int(getattr(grid, "pickup_beats", 0)),
            "metre_segments": meta.get("metre_segments"),
            "notes": [{"note_id": n.note_id, "onset_quarter": float(n.onset_quarter),
                       "duration_quarter": float(n.duration_quarter), "staff": int(n.staff), "voice": int(n.voice),
                       "step": n.step, "alter": int(n.alter)} for n in result.notes],
        }
        (case / "expected_score.json").write_text(json.dumps(score, indent=1, default=lambda o: o.__dict__ if hasattr(o, "__dict__") else list(o)) + "\n")

        blob = bytearray()
        index = []
        for kind, contract_key, inputs, outputs in rows:
            entry = {"model": kind, "contract_key": contract_key, "inputs": inputs, "outputs": {}}
            for name, arr in sorted(outputs.items()):
                entry["outputs"][name] = {"shape": list(arr.shape), "offset": len(blob) // 4, "count": int(arr.size)}
                blob += arr.astype("<f4").tobytes()
            index.append(entry)
        comp = zlib.compressobj(9, zlib.DEFLATED, -15)
        (case / "models.f32z").write_bytes(comp.compress(bytes(blob)) + comp.flush())
        (case / "models.json").write_text(json.dumps({"rows": index}, indent=0) + "\n")
        folded = bool((meta.get("repeat_map") or {}).get("folded"))
        print(f"{case.name}: {len(result.notes)} notes, {len(rows)} model rows, repeats folded: {folded}")


if __name__ == "__main__":
    main()
