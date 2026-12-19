"""Compare Core ML exports of audio-to-midi v0.7.0 with the JAX float32 outputs, per head.
Run on macOS:  python3 diag/compare.py   (needs: pip install coremltools numpy)"""
import sys, glob, numpy as np, coremltools as ct
here = __file__.rsplit('/', 1)[0]
d = np.load(f'{here}/jax_windows_v070.npz'); wins, ref = d['windows'], d['jax']
heads = [('onset',0,88),('offset',88,176),('frame',176,264),('velocity',264,352),('pedal',352,355),('key_frame',355,443),('key_offset',443,531)]
thr = {'onset':0.4,'key_frame':0.3,'key_offset':0.15,'pedal':0.3}
for path in sorted(glob.glob(f'{here}/*.mlpackage')):
    for cu in (ct.ComputeUnit.CPU_ONLY,):
        m = ct.models.MLModel(path, compute_units=cu)
        indt = np.float16 if m.get_spec().description.input[0].type.multiArrayType.dataType == 65552 else np.float32
        outs = [m.predict({'samples': w.astype(indt)}) for w in wins]
        print(f'== {path.rsplit("/",1)[1]} {cu}')
        for name, a, b in heads:
            cm = np.stack([np.asarray(o[name], np.float32).reshape(250, -1) for o in outs]); r = ref[:, :, a:b]
            diff = np.abs(cm - r)
            line = f'  {name:10s} max={diff.max():.4f} mean={diff.mean():.5f} p99.9={np.quantile(diff,0.999):.4f}'
            if name in thr:
                t = thr[name]; line += f' threshold-flips={int(((cm>=t)!=(r>=t)).sum())}'
            # best time lag
            lags = {L: np.abs(cm[:, max(0,L):250+min(0,L)] - r[:, max(0,-L):250-max(0,L)]).mean() for L in (-2,-1,0,1,2)}
            line += f' best-lag={min(lags,key=lags.get)}'
            print(line)
