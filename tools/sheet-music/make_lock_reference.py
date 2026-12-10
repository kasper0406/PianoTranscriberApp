#!/usr/bin/env python3
"""Expected beat grids with user locks, for the app's `ReconcilerLock` test.

Runs midi-to-score v0.4.3's `reconcile_beats_semi_markov(emissions, locks, config)` (the Rust DP,
C ABI v5) on the stitched emissions recorded by `make_reference.py` (`stages.json` + `stages.f64z`,
including `subbeat_probs`) with the calibrated `ReconcilerConfig`, for a set of grouping, downbeat,
beat, tempo-scale and written-time-signature locks, and writes the resulting grids to one JSON file.

`--config` is either the upstream `runtime_config.json` (`model1.reconciler_config`) or a
`MidiToScoreConfig.json`-style file (`reconciler`). Every `ReconcilerConfig` field must be present,
so the grids never silently depend on dataclass defaults.

Usage:
  python make_lock_reference.py --midi-to-score PATH --fixtures DIR --config runtime_config.json --out FILE
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi-to-score", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.midi_to_score))

    import numpy as np
    from scorer.m2 import reconciler
    from scorer.m2.beatgrid_v2 import UserOverrideLock
    from scorer.m2.reconciler import ReconcilerConfig, reconcile_beats_semi_markov

    if reconciler._reconcile_dp_rust is None or not reconciler._rust_supports_v4_next:
        raise SystemExit("scorer_reconciler (v0.4.x, C ABI v5 signature with anchor_tempo) is not installed")

    cal = json.loads(args.config.read_text())
    rc = cal["model1"]["reconciler_config"] if "model1" in cal else cal["reconciler"]
    valid = set(ReconcilerConfig.__dataclass_fields__)
    missing = sorted(valid - set(rc))
    if missing:
        raise SystemExit(f"{args.config} lacks ReconcilerConfig fields {missing}")
    config = ReconcilerConfig(**{k: v for k, v in rc.items() if k in valid})

    def load(name):
        st = json.loads((args.fixtures / name / "stages.json").read_text())
        blob = np.frombuffer(zlib.decompress((args.fixtures / name / "stages.f64z").read_bytes(), -15), dtype="<f8")

        def arr(ref):
            a = st["arrays"][ref]
            n = int(np.prod(a["shape"]))
            return blob[a["offset"]:a["offset"] + n].reshape(a["shape"])

        em = {k: arr(v).astype(np.float32) for k, v in st["emissions"].items()}
        return em, arr(st["grid_reconciled"]["beats_sec"]), st["grid_reconciled"]["downbeat_indices"]

    def lock(kind, t, end=None, value=None):
        return UserOverrideLock(kind=kind, time_sec=float(t), end_time_sec=end, value=value)

    cases = []
    for name in ["fixture", "waltz_3_4", "modulation_4_4"]:
        em, beats, dbs = load(name)
        # Without locks the config must reproduce the pipeline's own reconciled grid.
        g0 = reconcile_beats_semi_markov(em, locks=[], config=config)
        assert np.array_equal(np.asarray(g0.beats_sec), beats) and list(g0.downbeat_indices) == dbs, \
            f"{name}: --config does not reproduce stages.json grid_reconciled"
        off_beat = next(i for i in range(1, len(beats)) if i not in dbs)  # first beat that is not a downbeat
        mid = float(beats[len(beats) // 2])
        specs = [
            ("grouping 3-sim whole piece", [lock("grouping", 0.0, None, 1)]),
            ("grouping 2-sim whole piece", [lock("grouping", 0.0, None, 0)]),
            (f"downbeat on beat {off_beat}", [lock("downbeat", beats[off_beat])]),
            ("downbeat twice on one frame + beat", [lock("downbeat", beats[off_beat] + 0.004),
                                                    lock("downbeat", beats[off_beat]),
                                                    lock("beat", beats[off_beat + 1] + 0.01)]),
            ("grouping 3-sim second half", [lock("grouping", mid, None, 1)]),
            ("grouping 4-sim first half, negative end", [lock("grouping", 0.0, mid, 2), lock("grouping", mid, -1.0, 1)]),
            ("tempo_scale 2 whole piece", [lock("tempo_scale", 0.0, None, 2.0)]),
            ("written_ts 4/2 (id 15) whole piece", [lock("written_ts", 0.0, None, 15)]),
        ]
        for label, locks in specs:
            g = reconcile_beats_semi_markov(em, locks=locks, config=config)
            cases.append({
                "fixture": name, "name": label,
                "locks": [{"kind": lk.kind, "time_sec": lk.time_sec, "end_time_sec": lk.end_time_sec,
                           "value": None if lk.value is None else float(lk.value)} for lk in locks],
                "beats_sec": [float(t) for t in g.beats_sec],
                "beat_confidences": [float(c) for c in g.beat_confidences],
                "downbeat_indices": [int(i) for i in g.downbeat_indices],
                "metre_segments": [{"start_bar": s.start_bar, "end_bar": s.end_bar,
                                    "pulse_grouping_id": s.pulse_grouping_id, "written_ts_id": s.written_ts_id,
                                    "quarters_per_beat": s.quarters_per_beat, "runner_up_ts_id": s.runner_up_ts_id,
                                    "ts_margin": s.ts_margin} for s in g.metre_segments],
                "pickup_beats": int(g.pickup_beats),
                "tempo_bpm_median": float(g.tempo_bpm_median),
                "debug": {k: float(v) for k, v in g.debug.items()},
            })
            segs = [(s.start_bar, s.end_bar, s.pulse_grouping_id, s.written_ts_id) for s in g.metre_segments]
            print(f"{name:15s} {label:42s} beats {len(g.beats_sec):4d} bars {len(g.downbeat_indices):3d} "
                  f"first dbs {list(g.downbeat_indices[:4])} segs {segs}")
        print(f"{name:15s} {'(no locks)':42s} beats {len(beats):4d} bars {len(dbs):3d} first dbs {dbs[:4]}")

    args.out.write_text(json.dumps(cases, indent=1) + "\n")


if __name__ == "__main__":
    main()
