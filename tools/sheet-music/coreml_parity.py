#!/usr/bin/env python3
"""Compare the converted Core ML scorer models with the JAX reference outputs (macOS only).

Feeds every recorded network window of the fixtures written by `make_reference.py` through
`MidiToScore_BeatTracker`, `MidiToScore_BeatMetre`, `MidiToScore_NoteRefinerPass1` and
`MidiToScore_NoteRefinerPass2` (`.mlpackage`) on each compute-unit setting and reports, per output
head, the max absolute error against the recorded JAX FP32 outputs, whether any output is
non-finite, and how often the per-row argmax agrees. The fixtures come from midi-to-score v0.4.1
(both input modes, sustain-extended and finger-release); the packages are upstream's
`convert_coreml.py` conversions of the v0.4.0 StableHLO graphs (FP16 weights, float32 I/O).

Usage: python coreml_parity.py --models DIR --reference DIR [--units all,cpu,gpu,ane]
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np


def load_recordings(d: Path):
    meta = json.loads((d / "recordings.json").read_text())
    raw = zlib.decompress((d / "recordings.f32z").read_bytes(), -15)
    flat = np.frombuffer(raw, dtype="<f4")

    def get(name):
        e = meta["arrays"][name]
        n = int(np.prod(e["shape"])) if e["shape"] else 1
        return flat[e["offset"]: e["offset"] + n].reshape(e["shape"])

    return meta, get


ARGMAX_HEADS = {"event_logits", "grouping_logits", "ibi_logits", "written_ts_logits", "octave_logits",
                "duration_logits", "onset_logits", "staff_logits", "voice_logits", "spelling_logits",
                "scale_logits"}

# (window list in recordings.json, Core ML package, input names)
MODELS = (
    ("m1", "MidiToScore_BeatTracker", ["x", "valid_mask", "x_global", "global_mask"]),
    ("bm", "MidiToScore_BeatMetre", ["x_beats", "valid_mask"]),
    ("m2_pass1", "MidiToScore_NoteRefinerPass1", ["x", "valid_mask"]),
    ("m2_pass2", "MidiToScore_NoteRefinerPass2", ["x", "valid_mask"]),
)


def main() -> None:
    import coremltools as ct

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--units", default="cpu,gpu,ane,all")
    args = ap.parse_args()
    unit_map = {"cpu": ct.ComputeUnit.CPU_ONLY, "gpu": ct.ComputeUnit.CPU_AND_GPU,
                "ane": ct.ComputeUnit.CPU_AND_NE, "all": ct.ComputeUnit.ALL}

    fixtures = sorted(p for p in args.reference.iterdir() if (p / "recordings.json").is_file())
    report = {}
    for unit in args.units.split(","):
        models = {kind: ct.models.MLModel(str(args.models / f"{pkg}.mlpackage"), compute_units=unit_map[unit])
                  for kind, pkg, _ in MODELS}
        stats: dict = {}
        times: dict = {kind: [] for kind, _, _ in MODELS}
        nonfinite = 0
        for fx in fixtures:
            meta, get = load_recordings(fx)
            for kind, _, in_names in MODELS:
                for w in meta[kind]:
                    feed = {k: get(w[k])[None].astype(np.float32) for k in in_names}
                    t0 = time.perf_counter()
                    out = models[kind].predict(feed)
                    times[kind].append(time.perf_counter() - t0)
                    valid = get(w["valid_mask"]) > 0.5
                    for head, ref_name in w["outputs"].items():
                        ref = get(ref_name)
                        got = np.asarray(out[head], dtype=np.float32).reshape(ref.shape)
                        if not np.all(np.isfinite(got)):
                            nonfinite += 1
                        # Compare valid positions only (padding rows are masked out downstream).
                        if ref.ndim >= 1 and ref.shape[0] == valid.shape[0]:
                            r, g = ref[valid], got[valid]
                        elif kind == "m1" and ref.shape[0] * 2 == valid.shape[0]:
                            tv = valid.reshape(-1, 2).any(axis=1)
                            r, g = ref[tv], got[tv]
                        else:
                            r, g = ref, got
                        s = stats.setdefault(f"{kind}.{head}", {"max_abs": 0.0, "argmax_agree": [0, 0]})
                        if r.size:
                            s["max_abs"] = max(s["max_abs"], float(np.nanmax(np.abs(r - g))) if np.all(np.isfinite(g)) else float("inf"))
                            if head in ARGMAX_HEADS:
                                r2, g2 = r.reshape(-1, r.shape[-1]), g.reshape(-1, g.shape[-1])
                                s["argmax_agree"][0] += int(np.sum(np.argmax(r2, -1) == np.argmax(g2, -1)))
                                s["argmax_agree"][1] += int(r2.shape[0])
        report[unit] = {"heads": stats, "nonfinite_outputs": nonfinite,
                        "median_ms": {k: 1000 * float(np.median(v)) for k, v in times.items() if v}}
        print(f"== {unit}: nonfinite={nonfinite} median_ms={report[unit]['median_ms']}")
        for k, s in stats.items():
            agree = f" argmax {s['argmax_agree'][0]}/{s['argmax_agree'][1]}" if s["argmax_agree"][1] else ""
            print(f"   {k:32s} max|err| {s['max_abs']:.4g}{agree}")
    (args.reference / "coreml_parity_macos.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
