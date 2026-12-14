"""Create deterministic synthetic GTCRN inputs with locally advanced caches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=int, default=6)
    a = p.parse_args()
    if a.frames < 3:
        p.error('Use at least three frames to exercise nonzero history.')
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(a.model), sess_options=opts, providers=['CPUExecutionProvider'])
    names = [i.name for i in sess.get_inputs()]
    expected = ['mix', 'conv_cache', 'tra_cache', 'inter_cache']
    if names != expected:
        raise ValueError(f'This preparation helper requires GTCRN inputs {expected}, got {names}')
    sr, hop, fft = 16000, 256, 512
    rng = np.random.default_rng(20261214)
    t = np.arange(hop * a.frames) / sr
    # Generated signal has both low and high frequencies and a silent ending.
    signal = (0.13*np.sin(2*np.pi*220*t) + 0.03*np.sin(2*np.pi*5400*t)
              + 0.008*rng.standard_normal(len(t))).astype(np.float32)
    signal[-hop:] = 0
    window = np.sqrt(np.hanning(fft + 1)[:-1]).astype(np.float32)
    state_map = {n: n+'_out' for n in names if n != 'mix'}
    state = {i.name: np.zeros(i.shape, dtype=np.float32) for i in sess.get_inputs() if i.name != 'mix'}
    input_rows, output_rows = {n: [] for n in names}, {o.name: [] for o in sess.get_outputs()}
    previous = np.zeros(hop, np.float32)
    for i in range(a.frames):
        current = signal[i*hop:(i+1)*hop]
        z = np.fft.rfft(np.concatenate([previous, current])*window)
        spectrum = np.stack([z.real, z.imag], -1)[None, :, None, :].astype(np.float32)
        feed = {'mix': spectrum, **state}
        values = dict(zip(output_rows, sess.run(None, feed)))
        for n in input_rows:
            input_rows[n].append(feed[n].copy())
        for n in output_rows:
            output_rows[n].append(values[n].copy())
        state = {n: values[out].copy() for n, out in state_map.items()}
        previous = current
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out/'inputs.npz', **{n: np.stack(v) for n,v in input_rows.items()})
    np.savez_compressed(a.out/'local_outputs.npz', **{n: np.stack(v) for n,v in output_rows.items()})
    (a.out/'state_map.json').write_text(json.dumps(state_map, indent=2), encoding='utf-8')
    metadata = {'purpose':'deployment correctness only', 'source':'deterministic synthetic waveform, no recordings',
                'seed':20261214, 'sample_rate':sr, 'n_fft':fft, 'hop':hop,
                'window':'sqrt periodic Hann', 'center':False, 'left_padding':hop,
                'frames':a.frames, 'last_frame':'zero new hop with previous audio history',
                'cache_inputs':'advanced from previous local CPU reference output',
                'model_sha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),
                'quality_evaluation':False}
    (a.out/'input_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Prepared {a.frames} synthetic stateful frames in {a.out}')


if __name__ == '__main__':
    main()
