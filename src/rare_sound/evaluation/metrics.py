"""Window coverage, binary metrics, validation thresholds, and paired schedules."""

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def window_bounds(total_samples, window_samples, count):
    if total_samples < window_samples or count < 2:
        raise ValueError("Need at least two valid windows")
    starts = np.rint(np.linspace(0, total_samples - window_samples, count)).astype(int)
    bounds = [(int(s), int(s + window_samples)) for s in starts]
    if any(bounds[i + 1][0] > bounds[i][1] for i in range(count - 1)):
        raise ValueError("Window schedule leaves audio uncovered")
    return bounds


def slice_windows(wave, count):
    wave = np.asarray(wave)
    if wave.shape != (1440000,) or not np.isfinite(wave).all():
        raise ValueError("Expected a complete finite 30-second mono waveform at 48 kHz")
    return [wave[a:b] for a, b in window_bounds(len(wave), 192000, count)]


def binary_metrics(y, decisions):
    y = np.asarray(y, dtype=int)
    decisions = np.asarray(decisions, dtype=int)
    if y.ndim != 1 or y.shape != decisions.shape or set(y.tolist()) != {0, 1}:
        raise ValueError("Need matching decisions and both true classes")
    if not set(decisions.tolist()) <= {0, 1}:
        raise ValueError("Expected binary decisions, not arbitrary scores")
    tp = int(((y == 1) & (decisions == 1)).sum())
    fp = int(((y == 0) & (decisions == 1)).sum())
    tn = int(((y == 0) & (decisions == 0)).sum())
    fn = int(((y == 1) & (decisions == 0)).sum())
    return dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=(tp + tn) / len(y),
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        fpr=fp / (fp + tn),
        fnr=fn / (tp + fn),
    )


def select_threshold(y, scores, target_fpr=None):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Need finite aligned scores")
    best, chosen = -1.0, None
    for threshold in np.r_[np.nextafter(scores.max(), np.inf), np.unique(scores)[::-1]]:
        q = binary_metrics(y, scores >= threshold)
        if target_fpr is not None and q["fpr"] > target_fpr + 1e-12:
            continue
        value = q["accuracy"] if target_fpr is None else q["recall"]
        if value > best + 1e-12:
            best, chosen = value, float(threshold)
    return chosen


def make_schedule(ids, seed, updates, batch_size):
    ids = np.asarray(ids, dtype=int)
    if len(ids) == 0 or len(set(ids.tolist())) != len(ids):
        raise ValueError("Need unique nonempty training indices")
    rng = np.random.default_rng(seed)
    total = updates * batch_size
    ordered = np.concatenate(
        [rng.permutation(ids) for _ in range(int(np.ceil(total / len(ids))))]
    )
    return ordered[:total].reshape(updates, batch_size)


def require_fits(fits, expected, updates):
    actual = [(r["task"], r["arm"], r["seed"]) for r in fits if r["updates"] == updates]
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError("Every locked neural fit must finish before TEST evaluation")


def metrics(labels, probabilities, thresholds):
    return dict(ap=float(average_precision_score(labels, probabilities)),
                auroc=float(roc_auc_score(labels, probabilities)),
                bce=float(log_loss(labels, probabilities)),
                operating={name: binary_metrics(labels, probabilities >= cut)
                           for name, cut in thresholds.items()})


def choose_thresholds(labels, probabilities):
    return {name: select_threshold(labels, probabilities, budget)
            for name, budget in [('accuracy', None), ('val1', .01), ('val5', .05)]}
