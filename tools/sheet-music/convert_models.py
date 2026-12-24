#!/usr/bin/env python3
"""Convert a midi-to-score release to the four Core ML packages the app ships.

    python convert_models.py <midi-to-score checkout> <StableHLO bundle> <work folder> [model ...]
    python convert_models.py <midi-to-score checkout> <StableHLO bundle> <work folder> --merge

The first form converts the models named, or all (they can run at the same time; the long beat
tracker's longest length needs the most memory). The second merges the long tracker's lengths and
leaves the packages in `<work folder>/packages`. It runs in the environment of the checkout's
`convert_coreml.py` and uses its conversion unchanged, but for three things:

- The note refiner's weights stay fp16. Upstream stores them as int8, which saves under 2 MB, but
  on four pieces the likeliest note value or voice then differed from JAX's for up to
  4 % of the notes; in fp16 for at most 0.6 %. The long tracker's int8 weights, upstream's choice, are
  kept: they save more, and its logits stay within 0.22 of JAX's in every length.
- Constants with one value are stored once. The long tracker's attention masks and padding are
  `select`s between a tensor and a constant stored at full size (-1e9 or 0 in every element, most of
  the package). `select` broadcasts, so one element gives the same outputs bit for bit.
- The converted models are not loaded, which would compile them for the Neural Engine: that takes
  the longer lengths many minutes and is not needed to save them.
"""

import pathlib
import shutil
import sys

import coremltools as ct
import numpy as np
from coremltools.libmilstoragepython import _BlobStorageReader

LONG = "model1_long_beat_tracker"
FP32, FP16 = 11, 10  # MIL's data types


def convert(convert_coreml, item, work):
    load, convert_to = ct.models.model.MLModel.__init__, ct.convert

    def without_loading(self, *args, **kwargs):
        load(self, *args, **{**kwargs, "skip_model_load": True})

    ct.models.model.MLModel.__init__ = without_loading
    ct.convert = lambda *args, **kwargs: convert_to(*args, **{**kwargs, "skip_model_load": True})
    name = item["standalone_pkg_name"]
    converted = work / "converted" / name
    quantize = "none" if item["model_key"].startswith("model2") else item["weight_quantize"]
    try:
        convert_coreml.convert_mlir_to_mlpackage(
            item["mlir_path"], converted, input_names=item["input_names"], output_names=item["output_names"],
            input_shapes=item["input_shapes"], output_shapes=item["output_shapes"], dtypes=item["dtypes"],
            fp16=bool(item["fp16"]), model_key=item["model_key"], weight_quantize=quantize)
    finally:
        ct.models.model.MLModel.__init__, ct.convert = load, convert_to
    if item["is_long_bucket"]:
        store_fills_once(converted, work / "lengths" / name)
    else:
        shutil.copytree(converted, work / "packages" / name, dirs_exist_ok=True)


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
    names = sys.argv[4:]
    sys.path.insert(0, str(checkout))
    import convert_coreml

    plan = convert_coreml.resolve_conversion_plan(mlir_dir)
    if names == ["--merge"]:
        lengths = [(i["bucket_name"], work / "lengths" / i["standalone_pkg_name"]) for i in plan if i["is_long_bucket"]]
        convert_coreml.merge_multifunction_mlpackage(lengths, work / "packages" / convert_coreml._COREML_PACKAGE_NAMES[LONG])
        return
    known = [i["model_key"] for i in plan]
    if unknown := set(names) - set(known):
        sys.exit(f"no model {', '.join(sorted(unknown))}; the bundle has {', '.join(known)}")
    for item in plan:
        if not names or item["model_key"] in names:
            convert(convert_coreml, item, work)


if __name__ == "__main__":
    main()
