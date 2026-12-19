"""Per-op comparison of tapped Core ML packages against the float32 one. Run on macOS:
    python3 diag/taps_compare.py
"""
import numpy as np, coremltools as ct, sys
here = __file__.rsplit('/', 1)[0]
wins = np.load(f'{here}/jax_windows_v070.npz')['windows']
w = int(sys.argv[1]) if len(sys.argv) > 1 else 2
def run(name, cu):
    m = ct.models.MLModel(f'{here}/tapped/{name}.mlpackage', compute_units=cu)
    spec = m.get_spec()
    indt = np.float16 if spec.description.input[0].type.multiArrayType.dataType == 65552 else np.float32
    out = m.predict({'samples': wins[w].astype(indt)})
    names = [o.name for o in spec.description.output]
    heads, taps = names[:7], names[7:]
    return [np.asarray(out[n], np.float32) for n in heads], [np.asarray(out[n], np.float32) for n in taps], heads
ref_h, ref_t, head_names = run('fp32', ct.ComputeUnit.CPU_ONLY)
ops = 'CLCLCCNGCNGCCNGCNGCCNGCNGCLGLNLNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLLLALNLGLNLLLALNLGLLSNLCNGLCCNGLLLLLLCNGL'
for name, cu in [('B_fp32compute', ct.ComputeUnit.CPU_ONLY), ('A_fp16', ct.ComputeUnit.CPU_AND_GPU), ('A_fp16', ct.ComputeUnit.ALL)]:
    h, t, _ = run(name, cu)
    print(f'== {name} {cu} window {w}')
    for n, a, b in zip(head_names, h, ref_h):
        print(f'  head {n:10s} maxabs={np.nanmax(np.abs(a-b)):.4f} nan={int(np.isnan(a).sum())}')
    prev = 0
    for i, (a, b) in enumerate(zip(t, ref_t)):
        scale = float(np.abs(b).max()) or 1.0
        rel = float(np.nanmax(np.abs(a - b))) / scale
        meanrel = float(np.nanmean(np.abs(a - b))) / (float(np.abs(b).mean()) or 1.0)
        flag = ' <==' if rel > max(0.02, 3 * prev) else ''
        print(f'  tap{i:03d} {ops[i]} shape={tuple(b.shape)} absmax_ref={scale:.3g} relmax={rel:.4f} relmean={meanrel:.5f} nan={int(np.isnan(a).sum())} inf={int(np.isinf(a).sum())}{flag}')
        prev = max(prev, rel)
