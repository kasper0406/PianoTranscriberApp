#!/usr/bin/env python3
"""Regenerate the transcription parity references in PianoTranscriberTests/Fixtures.

Runs the audio-to-midi release checkpoint (JAX, float32, EMA weights) on `fixture.wav` and on
its mono sum, decodes the way `infer.py --finger-release --emit-pedal-cc` does, and writes
`reference_events.json` and `reference_events_mono.json`, which `TranscriptionPipelineTests`
compares the app's Core ML model and Rust decoder against.

    cd /path/to/audio-to-midi        # checked out at the release tag, `modelutil` installed
    python /path/to/PianoTranscriberApp/tools/model/make_reference_events.py \
        --checkpoint ./audio_to_midi_checkpoints --model-name "audio-to-midi v0.7.0"

Each pedal is marked `robust` when it is reproduced within one frame with any pedal threshold,
or all three, moved by +-0.02; each note's `offset_robust` says the same for its offset when the
key_offset or key_frame threshold moves by +-0.02.
"""

import argparse
import dataclasses
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path.cwd()))

import infer  # noqa: E402  (audio-to-midi's own modules, from the current directory)
import modelutil  # noqa: E402
from labels import FINGER_RELEASE_DECODE_CONFIG, decode_finger_release_probs, velocity_norm_to_midi  # noqa: E402
from audio_to_midi_dataset import MODEL_AUDIO_LENGTH  # noqa: E402

OVERLAP_SEC = 0.5
PERTURBATION = 0.02

FIXTURES = Path(__file__).resolve().parents[2] / "PianoTranscriberTests" / "Fixtures"


def stitched_probs(model, state, path: Path):
    sample_rate = infer.get_model_sample_rate(model)
    audio = np.asarray(modelutil.load_full_audio(str(path), sample_rate))
    valid_samples = int(audio.shape[1])
    window_size = round(MODEL_AUDIO_LENGTH * sample_rate)
    overlap_samples = round(OVERLAP_SEC * sample_rate)
    step = window_size - overlap_samples
    n_windows = max(1, math.ceil((valid_samples - overlap_samples) / step))
    windows = []
    for i in range(n_windows):
        chunk = audio[:, i * step : i * step + window_size]
        if chunk.shape[1] < window_size:
            chunk = np.pad(chunk, ((0, 0), (0, window_size - chunk.shape[1])))
        windows.append(chunk)
    packed, stitched, duration_per_frame = infer.predict_and_stitch(
        model, state, np.stack(windows), MODEL_AUDIO_LENGTH, overlap=OVERLAP_SEC,
        valid_samples=valid_samples, sample_rate=sample_rate, include_finger_release=True,
    )
    layout = dict(
        sample_rate=sample_rate, window_sec=MODEL_AUDIO_LENGTH, overlap_sec=OVERLAP_SEC,
        step_samples=step, n_windows=n_windows, valid_samples=valid_samples,
        seconds_per_frame=duration_per_frame, frames_per_window=int(packed.shape[1]),
    )
    return np.asarray(stitched, dtype=np.float32), duration_per_frame, layout


def decode(probs, dpf, **changes):
    config = dataclasses.replace(FINGER_RELEASE_DECODE_CONFIG, **changes)
    return decode_finger_release_probs(probs, duration_per_frame=dpf, config=config)


def perturbed(fields, base):
    """Each field alone, then all of them together, moved by -PERTURBATION and +PERTURBATION."""
    variants = []
    for sign in (-1, 1):
        for field in fields:
            variants.append({field: getattr(base, field) + sign * PERTURBATION})
        if len(fields) > 1:
            variants.append({field: getattr(base, field) + sign * PERTURBATION for field in fields})
    return variants


def reference(probs, dpf, layout, model_name):
    base = FINGER_RELEASE_DECODE_CONFIG
    decoded = decode(probs, dpf)
    tolerance = dpf + 1e-9

    offset_variants = [decode(probs, dpf, **v).notes for v in perturbed(["offset_threshold", "frame_threshold"], base)]
    pedal_variants = [decode(probs, dpf, **v).pedals
                      for v in perturbed(["pedal_onset_threshold", "pedal_offset_threshold", "pedal_frame_threshold"], base)]

    def offset_robust(note):
        for notes in offset_variants:
            if not any(n.key == note.key and abs(n.onset_sec - note.onset_sec) <= 1e-9
                       and abs(n.offset_sec - note.offset_sec) <= tolerance for n in notes):
                return False
        return True

    def pedal_robust(pedal):
        return all(any(abs(p.onset_sec - pedal.onset_sec) <= tolerance and abs(p.offset_sec - pedal.offset_sec) <= tolerance
                       for p in pedals) for pedals in pedal_variants)

    return {
        "model": f"{model_name} EMA (JAX float32)",
        "decoder": "labels.decode_finger_release_probs = infer.py --finger-release --emit-pedal-cc",
        **layout,
        "key_is": "0..87 (MIDI = key+21); midi_note also given",
        "decode_thresholds": dataclasses.asdict(base),
        "heads": "offset <- key_offset, frame <- key_frame; onset, velocity, pedal unchanged",
        "velocity_norm": "0..1 -> midi_velocity",
        "notes": [
            {"onset_sec": n.onset_sec, "offset_sec": n.offset_sec, "key": n.key, "midi_note": n.key + 21,
             "velocity": n.velocity, "midi_velocity": velocity_norm_to_midi(n.velocity), "offset_robust": offset_robust(n)}
            for n in decoded.notes
        ],
        "pedals": [
            {"onset_sec": p.onset_sec, "offset_sec": p.offset_sec, "value": p.value, "robust": pedal_robust(p)}
            for p in decoded.pedals
        ],
        "pedal_robustness": "robust = reproduced within one frame when any pedal threshold, or all three, move by +-0.02",
        "offset_robustness": "offset_robust = offset reproduced within one frame when the key_offset or key_frame threshold moves by +-0.02",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model-name", required=True, help='e.g. "audio-to-midi v0.7.0"')
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    args = parser.parse_args()

    model, state = infer.load_newest_checkpoint(args.checkpoint)
    infer.require_finger_release_head(model)

    fixture = args.fixtures / "fixture.wav"
    stereo, sample_rate = sf.read(fixture, dtype="float32", always_2d=True)
    with tempfile.TemporaryDirectory() as tmp:
        mono_path = Path(tmp) / "fixture_mono.wav"
        sf.write(mono_path, (stereo[:, 0] + stereo[:, 1]) * 0.5, sample_rate, subtype="FLOAT")
        for source, name in ((fixture, "reference_events"), (mono_path, "reference_events_mono")):
            probs, dpf, layout = stitched_probs(model, state, source)
            result = reference(probs, dpf, layout, args.model_name)
            (args.fixtures / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
            fragile = sum(not p["robust"] for p in result["pedals"])
            print(f"{name}: {len(result['notes'])} notes, {len(result['pedals'])} pedals ({fragile} fragile)")


if __name__ == "__main__":
    main()
