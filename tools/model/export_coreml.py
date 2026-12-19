#!/usr/bin/env python3
"""Export an audio-to-midi release checkpoint to Core ML the way the app bundles it.

This is `export.py`'s export with FP16 weights and float32 compute. The model repository's own
`export.py` also computes in FP16 (`common::add_fp16_cast`). For v0.7.0 that gives NaN on the
macOS CPU and wrong key-release heads in the simulator, while float32 compute matches the JAX
model. Run it from the model repository checked out at the release tag, with the checkpoint
unpacked there:

    python /path/to/PianoTranscriberApp/tools/model/export_coreml.py \
        --checkpoint ./audio_to_midi_checkpoints --output Audio2Midi.mlpackage
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from audio_to_midi_dataset import MODEL_AUDIO_LENGTH  # noqa: E402
from export import export_model_to_coreml  # noqa: E402
from infer import change_fp_precision, get_model_attention_size, load_newest_checkpoint  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", default="Audio2Midi.mlpackage")
    args = parser.parse_args()

    jax.config.update("jax_default_prng_impl", "unsafe_rbg")
    model, state = load_newest_checkpoint(args.checkpoint, model_replication=False)
    model = change_fp_precision(model, jnp.float16)
    state = change_fp_precision(state, jnp.float16)
    export_model_to_coreml(
        model,
        state,
        sample_rate=model.dft_stem.sample_rate,
        duration=MODEL_AUDIO_LENGTH,
        attention_size=get_model_attention_size(model),
        dtype=jnp.float16,
        save_path=args.output,
        optimize=True,
        fp16_compute=False,
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
