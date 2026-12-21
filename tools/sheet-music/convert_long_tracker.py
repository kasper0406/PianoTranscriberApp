#!/usr/bin/env python3
"""Convert midi-to-score's long beat tracker to the `MidiToScore_BeatTrackerLong.mlpackage` the app ships.

    python convert_long_tracker.py <midi-to-score checkout> <StableHLO bundle> <work folder> L M S XS
    python convert_long_tracker.py <midi-to-score checkout> <StableHLO bundle> <work folder> --merge

The first form converts the lengths named (they can run at the same time, the longest needs 19 GB),
the second merges all four. It runs in the environment of the checkout's `convert_coreml.py` and
uses its conversion, with two changes:

- Positions stay fp32. Upstream computes `sin` and `cos` in fp32, but of angles and event times
  already rounded to fp16, which is too coarse from about a minute on. Against JAX the beat interval
  logits of 3.5 minutes of music (length M) were up to 7.0 off and named the same interval in 66 % of
  the frames; with fp32 positions they are up to 0.014 off, in 99.95 %. The rest of the network
  stays fp16, so the size is about the same.
- Constants with one value are stored once. The attention masks and padding are `select`s between a
  tensor and a constant stored at full size (-1e9 or 0 in every element, over 200 MB in all four
  lengths). `select` broadcasts, so one element gives the same outputs bit for bit.
"""

import pathlib
import shutil
import sys

import coremltools as ct
import numpy as np
from coremltools.converters.mil.mil.passes.defs.quantization import add_fp16_cast
from coremltools.libmilstoragepython import _BlobStorageReader

NAME = "MidiToScore_BeatTrackerLong"
LENGTHS = ("L", "M", "S", "XS")
FP32, FP16 = 11, 10  # MIL's data types


def position_ops(function, input_names):
    """The names of the operations that compute positions: all that `sin` and `cos` are of, and what
    is made of the event times before it meets the network's activations."""
    ops = list(function.operations)
    producer = {id(o): op for op in ops for o in op.outputs}

    def arguments(op):
        for v in op.inputs.values():
            yield from (a for a in (v if isinstance(v, (list, tuple)) else [v]) if a is not None)

    # The inputs are still in the contract's order (they are renamed after the conversion).
    inputs = dict(zip(input_names, function.inputs.values(), strict=True))
    activations = {id(inputs["x"]), id(inputs["ev_feats"])}
    for op in ops:
        if any(id(v) in activations for v in arguments(op)):
            activations.update(id(o) for o in op.outputs)

    keep = set()
    stack = [op for op in ops if op.op_type in ("sin", "cos")]
    assert stack and not any(id(v) in activations for op in stack for v in arguments(op))
    while stack:
        for v in arguments(stack.pop()):
            p = producer.get(id(v))
            if p is not None and p.op_type != "const" and p.outputs[0].name not in keep:
                keep.add(p.outputs[0].name)
                stack.append(p)
    times = {id(inputs["ev_times"])}
    for op in ops:
        if any(id(v) in times for v in arguments(op)) and not any(id(v) in activations for v in arguments(op)):
            keep.add(op.outputs[0].name)
            times.update(id(o) for o in op.outputs)
    return keep


def convert(convert_coreml, mlir_dir, work, length):
    key = f"model1_long_beat_tracker:{length}"
    meta = convert_coreml.load_and_validate_runtime_config(mlir_dir)["models"][key]
    keep = set()
    apply, is_valid_op = add_fp16_cast.apply, add_fp16_cast.is_valid_op

    def apply_but_positions(self, prog):
        for function in prog.functions.values():
            keep.update(position_ops(function, meta["input_names"]))
        print(f"{length}: {len(keep)} operations on positions stay fp32", flush=True)
        apply(self, prog)

    # Loading a model compiles it for the Neural Engine, which takes the longer ones many minutes
    # and is not needed to save it.
    load, convert_to = ct.models.model.MLModel.__init__, ct.convert

    def without_loading(self, *args, **kwargs):
        load(self, *args, **{**kwargs, "skip_model_load": True})

    add_fp16_cast.apply = apply_but_positions
    add_fp16_cast.is_valid_op = lambda self, op: is_valid_op(self, op) and op.outputs[0].name not in keep
    ct.models.model.MLModel.__init__ = without_loading
    ct.convert = lambda *args, **kwargs: convert_to(*args, **{**kwargs, "skip_model_load": True})
    try:
        converted = work / "converted" / f"{NAME}_{length}.mlpackage"
        convert_coreml.convert_mlir_to_mlpackage(
            mlir_dir / meta["file"], converted, input_names=meta["input_names"], output_names=meta["output_names"],
            input_shapes=meta["input_shapes"], output_shapes=meta["output_shapes"], dtypes=meta["dtypes"],
            fp16=True, model_key=key)
    finally:
        add_fp16_cast.apply, add_fp16_cast.is_valid_op = apply, is_valid_op
        ct.models.model.MLModel.__init__, ct.convert = load, convert_to
    store_fills_once(converted, work / "lengths" / converted.name)


def dims(tensor_type):
    return [d.constant.size for d in tensor_type.dimensions]


def store_fills_once(source, destination):
    """Copy the package with the large constants of one value, where a `select` broadcasts them, as one element."""
    shutil.rmtree(destination, ignore_errors=True)
    shutil.copytree(source, destination)
    data = destination / "Data" / "com.apple.CoreML"
    spec = ct.utils.load_spec(str(destination))
    weights = _BlobStorageReader(str(data / "weights" / "weight.bin"))
    saved = 0
    for function in spec.mlProgram.functions.values():
        for block in function.block_specializations.values():
            types = {i.name: i.type.tensorType for i in function.inputs}
            types.update({o.name: o.type.tensorType for op in block.operations for o in op.outputs})

            def broadcasts(op, name):
                """Whether the other arguments of a `select` have the shape of its output without this one."""
                if op.type != "select" or name not in ("a", "b"):
                    return False
                others = (op.inputs["b" if name == "a" else "a"], op.inputs["cond"])
                shapes = [dims(types[o.arguments[0].name]) for o in others]
                return list(np.broadcast_shapes(*map(tuple, shapes))) == dims(op.outputs[0].type.tensorType)

            for op in block.operations:
                if op.type != "const" or op.attributes["val"].WhichOneof("value") != "blobFileValue":
                    continue
                value = op.attributes["val"]
                kind, count = value.type.tensorType.dataType, int(np.prod(dims(value.type.tensorType)))
                if count < 100_000 or kind not in (FP32, FP16):
                    continue
                offset = value.blobFileValue.offset
                if kind == FP32:
                    values = np.asarray(weights.read_float_data(offset))
                else:
                    values = np.frombuffer(np.asarray(weights.read_fp16_data(offset)).tobytes(), np.float16)
                name = op.outputs[0].name
                uses = [(o, k) for o in block.operations for k, i in o.inputs.items() if any(a.name == name for a in i.arguments)]
                if values.min() != values.max() or name in block.outputs or not uses or not all(broadcasts(*u) for u in uses):
                    continue
                for t in (value.type.tensorType, op.outputs[0].type.tensorType):
                    for d in t.dimensions:
                        d.constant.size = 1
                value.ClearField("blobFileValue")
                if kind == FP32:
                    value.immediateValue.tensor.floats.values.append(float(values[0]))
                else:
                    value.immediateValue.tensor.bytes.values = values[:1].tobytes()
                saved += values.nbytes
    # The weights file keeps the old constants; merging writes the ones still used.
    (data / "model.mlmodel").write_bytes(spec.SerializeToString())
    print(f"{destination.name}: {saved / 1e6:.1f} MB of repeated values stored once", flush=True)


def main():
    checkout, mlir_dir, work = map(pathlib.Path, sys.argv[1:4])
    sys.path.insert(0, str(checkout))
    import convert_coreml

    if sys.argv[4:] == ["--merge"]:
        packages = [(length, work / "lengths" / f"{NAME}_{length}.mlpackage") for length in LENGTHS]
        convert_coreml.merge_multifunction_mlpackage(packages, work / f"{NAME}.mlpackage")
        return
    for length in sys.argv[4:]:
        convert(convert_coreml, mlir_dir, work, length)


if __name__ == "__main__":
    main()
