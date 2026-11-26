"""Exact log-mel frontend and frozen CLAP feature caches, split by TRAIN/VAL and TEST."""
import argparse
from functools import lru_cache
import json
import math
import time

import numpy as np
from scipy.signal import get_window, resample_poly, stft

from .dataset import decode_audio, decode_native, raw_audio, rows_for, split_indices, view_audio
from ..runtime import CFG, PATHS

def train_normalizer(features, indices):
    """Estimate per-band population mean/std from TRAIN rows only."""
    total = np.zeros(features.shape[-1], dtype=np.float64)
    squared = np.zeros_like(total)
    n = 0
    for index in indices:
        x = np.asarray(features[index], dtype=np.float64)
        total += x.sum(axis=0)
        squared += (x*x).sum(axis=0)
        n += len(x)
    mean = total / n
    std = np.sqrt(np.maximum(squared/n - mean*mean, 1e-8))
    return mean.astype(np.float32), std.astype(np.float32)

@lru_cache(maxsize=1)
def mel_bank():
    """Forty Slaney triangles over the original2048-point FFT bins."""
    # Slaney mel scale, unnormalized triangles, matching official MLP settings.
    def to_mel(hz):
        hz = np.asarray(hz)
        return np.where(hz < 1000, hz/(200/3),
                        15 + np.log(np.maximum(hz, 1)/1000)/(np.log(6.4)/27))
    def to_hz(mel):
        return np.where(mel < 15, mel*(200/3),
                        1000*np.exp((mel-15)*(np.log(6.4)/27)))
    edges = to_hz(np.linspace(to_mel(0), to_mel(22050), 42))
    freq = np.fft.rfftfreq(2048, 1/44100)
    lower = (freq[None,:]-edges[:-2,None])/(edges[1:-1]-edges[:-2])[:,None]
    upper = (edges[2:,None]-freq[None,:])/(edges[2:]-edges[1:-1])[:,None]
    return np.maximum(0, np.minimum(lower, upper)).astype(np.float32)

def log_mel(wave, sr):
    """Full30s frontend:40ms Hamming window,20ms hop,1501x40 output."""
    if wave.shape != (30*sr,) or not np.isfinite(wave).all():
        raise ValueError('Expected an entire finite 30-second mono recording')
    if sr != 44100:
        g = math.gcd(sr, 44100)
        wave = resample_poly(wave, 44100//g, sr//g).astype(np.float32)
    window = np.pad(get_window('hamming', 1764, fftbins=True), (142,142))
    _, _, z = stft(wave, fs=44100, window=window, nperseg=2048,
                   noverlap=2048-882, nfft=2048, boundary='zeros', padded=False)
    magnitude = np.abs(z).astype(np.float32) * window.sum()
    out = np.log(np.maximum(mel_bank() @ magnitude, 1e-8)).T.astype(np.float32)
    if out.shape != (1501,40) or not np.isfinite(out).all():
        raise ValueError(('Unexpected mel shape', out.shape))
    return out


def cache_files(task, kind, group):
    if group not in ('trainval', 'test'):
        raise ValueError(group)
    base = PATHS.run_dir / 'cache' / task / kind / group
    return base.with_suffix('.npy'), base.with_suffix('.json')


def group_indices(rows, group):
    splits = ['test'] if group == 'test' else ['train', 'val']
    return split_indices(rows, splits, training=group != 'test')


def load_features(task, kind, group):
    """Return a read-only feature array and its exact global manifest indices."""
    rows = rows_for(task)
    indices = group_indices(rows, group)
    path, metadata_path = cache_files(task, kind, group)
    if not path.exists() or not metadata_path.exists():
        raise ValueError(f'Missing complete feature cache: {path}')
    metadata = json.loads(metadata_path.read_text())
    if metadata['files'] != [rows[i]['file'] for i in indices]:
        raise ValueError('Feature cache recording order differs from manifest')
    features = np.load(path, mmap_mode='r')
    if len(features) != len(indices):
        raise ValueError('Incomplete feature cache')
    if kind == 'clap15_temporal' and features.shape[1:] != (195, 512):
        raise ValueError('Temporal CLAP cache must contain195x512 features per recording')
    if kind == 'clap15_latents' and features.shape[1:] != (195, 768):
        raise ValueError('Unprojected CLAP cache must contain195x768 features per recording')
    return features, indices


def cache(task, kind, group, prefix=False, latents=False):
    """Extract a complete split atomically; never rewrite TRAIN/VAL for TEST."""
    from ..training.checkpoints import digest, lock_run, save_json, verify_frozen

    lock_run()
    if group == 'test':
        verify_frozen()
    if prefix and kind not in ('clap15', 'clap15_temporal'):
        raise ValueError('--prefix applies only to fine-window CLAP features')
    if latents and kind != 'clap15_temporal':
        raise ValueError('--latents requires --features clap15_temporal')
    rows = rows_for(task)
    indices = group_indices(rows, group)
    path, metadata_path = cache_files(task, kind, group)
    prefix_path, prefix_metadata = cache_files(task, 'prefix15', group)
    latent_path, latent_metadata = cache_files(task, 'clap15_latents', group)
    if (path.exists() and metadata_path.exists() and (not prefix or prefix_metadata.exists())
            and (not latents or latent_metadata.exists())):
        load_features(task, kind, group)
        if prefix:
            load_features(task, 'prefix15', group)
        if latents:
            load_features(task, 'clap15_latents', group)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    shapes = {'logmel': (1501, 40), 'clap3': (3, 512),
              'clap15': (15, 512), 'clap15_temporal': (195, 512)}
    shape = shapes[kind]
    temporary = path.with_suffix('.tmp.npy')
    features = np.lib.format.open_memmap(temporary, mode='w+', dtype='float32',
                                       shape=(len(indices), *shape))
    prefixes = None
    latent_cache = None
    if latents:
        latent_path.parent.mkdir(parents=True, exist_ok=True)
        latent_cache = np.lib.format.open_memmap(latent_path.with_suffix('.tmp.npy'), mode='w+',
                    dtype='float32', shape=(len(indices), 195, 768))
    if prefix:
        prefix_path.parent.mkdir(parents=True, exist_ok=True)
        prefixes = np.lib.format.open_memmap(prefix_path.with_suffix('.tmp.npy'), mode='w+',
                    dtype='float32', shape=(len(indices), 15, 64, 768))
    if kind != 'logmel':
        import torch
        from transformers import ClapProcessor
        from ..models.lora import full_with_prefix, load_full
        model = load_full(PATHS.clap_model_dir).to(CFG['device'])
        processor = ClapProcessor.from_pretrained(PATHS.clap_model_dir, local_files_only=True)
    began = time.perf_counter()
    batch_size = 1 if kind == 'logmel' else 2
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        raw = [raw_audio(rows[i]) for i in batch]
        if kind == 'logmel':
            wave, rate, _ = decode_native(raw[0])
            features[start] = log_mel(wave, rate)
        else:
            waves = [decode_audio(audio)[0] for audio in raw]
            views = [view for wave in waves for view in view_audio(wave, kind)]
            inputs = processor(audio=views, sampling_rate=48000, padding='pad', return_tensors='pt')
            inputs = {key: value.to(CFG['device']) for key, value in inputs.items()}
            with torch.no_grad():
                if prefix or kind == 'clap15_temporal':
                    result = full_with_prefix(model, inputs, temporal_readout=kind == 'clap15_temporal',
                                              return_latents=latents)
                    cached_prefix, encoded, dimensions = result[:3]
                    if dimensions != (8, 8):
                        raise ValueError('Unexpected CLAP final-block resolution')
                    if prefix:
                        prefixes[start:start + len(batch)] = (
                            cached_prefix.cpu().numpy().reshape(len(batch), 15, 64, 768))
                    if latents:
                        latent_cache[start:start + len(batch)] = (
                            result[3].cpu().numpy().reshape(len(batch), 195, 768))
                else:
                    encoded = model.get_audio_features(**inputs)
                if kind != 'clap15_temporal':
                    encoded = torch.nn.functional.normalize(encoded, dim=-1)
                encoded = encoded.cpu().numpy()
            features[start:start + len(batch)] = encoded.reshape(len(batch), *shape)
        if (start + len(batch)) % 50 == 0:
            print(f'Cached {task}/{kind}/{group}: {start + len(batch)}/{len(indices)}', flush=True)
    features.flush()
    del features
    temporary.replace(path)
    metadata = dict(files=[rows[i]['file'] for i in indices], seconds=time.perf_counter() - began,
                    feature_sha256=digest(path))
    save_json(metadata_path, metadata)
    if prefix:
        prefixes.flush()
        del prefixes
        prefix_path.with_suffix('.tmp.npy').replace(prefix_path)
        save_json(prefix_metadata, dict(files=metadata['files'], feature_sha256=digest(prefix_path)))
    if latents:
        latent_cache.flush()
        del latent_cache
        latent_path.with_suffix('.tmp.npy').replace(latent_path)
        save_json(latent_metadata, dict(files=metadata['files'], feature_sha256=digest(latent_path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=CFG['tasks'], required=True)
    parser.add_argument('--features', choices=['logmel', 'clap3', 'clap15', 'clap15_temporal'], required=True)
    parser.add_argument('--split', choices=['trainval', 'test'], required=True)
    parser.add_argument('--prefix', action='store_true',
                        help='Also cache the exact CLAP final-block inputs for LoRA')
    parser.add_argument('--latents', action='store_true',
                        help='Also cache195x768 frozen temporal latents for projection LoRA')
    args = parser.parse_args()
    cache(args.task, args.features, args.split, args.prefix, args.latents)
