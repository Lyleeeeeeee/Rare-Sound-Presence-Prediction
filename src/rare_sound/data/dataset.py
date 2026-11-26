"""Official IDs, presence labels, audio decoding and the two view schedules."""
from functools import lru_cache
import io
import json
import math
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from ..evaluation.metrics import slice_windows
from ..runtime import PATHS

LEARNING_FIELDS = ('file', 'task', 'split', 'label', 'archive', 'member')


def learning_record(row):
    """Timing and EBR annotations never enter the model data interface."""
    return {key: row[key] for key in LEARNING_FIELDS}


def rows_for(task):
    records = json.loads((PATHS.data_dir / 'manifest.json').read_text())
    return [learning_record(r) for r in records if r['task'] == task]


def split_indices(rows, splits, training=False):
    if training and 'test' in splits:
        raise ValueError('TEST cannot enter training or checkpoint selection')
    return np.array([i for i, r in enumerate(rows) if r['split'] in splits], dtype=int)


def decode_native(raw):
    wave, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
    adjustment = len(wave) - 30 * rate
    if adjustment not in (0, 1):
        raise ValueError('Expected an official30-second recording')
    mono = wave[:30 * rate].mean(axis=1)
    if not np.isfinite(mono).all():
        raise ValueError('Nonfinite audio')
    audit = dict(source_sample_rate=rate, source_channels=wave.shape[1],
                 source_frames=len(wave), nominal_endpoint_sample_adjustment=adjustment)
    return mono, rate, audit


def decode_audio(raw):
    wave, rate, audit = decode_native(raw)
    if rate != 48000:
        divisor = math.gcd(rate, 48000)
        wave = resample_poly(wave, 48000 // divisor, rate // divisor).astype(np.float32)
    if wave.shape != (1440000,):
        raise ValueError('Invalid mono48 waveform')
    return wave, audit


def view_audio(wave, features):
    wave = np.asarray(wave)
    if wave.shape != (1440000,) or not np.isfinite(wave).all():
        raise ValueError('Expected complete finite mono30 audio at48kHz')
    if features == 'clap3':
        return [wave[start:start + 480000] for start in (0, 480000, 960000)]
    if features in ('clap15', 'clap15_temporal'):
        return slice_windows(wave, 15)
    raise ValueError(f'Unknown CLAP view schedule: {features}')


@lru_cache(maxsize=16)
def archive(name):
    path = PATHS.archive_dir / name
    if not path.with_suffix(path.suffix + '.verified.json').exists():
        raise ValueError(f'Run assets verification first: {name}')
    return ZipFile(path)


def raw_audio(row):
    return archive(row['archive']).read(row['member'])
