"""Evaluate frozen presence models on TEST using saved VAL thresholds."""
import json

import numpy as np
import torch

from ..training.checkpoints import fit_path, lock_run, save_json, verify_frozen
from ..data.dataset import rows_for, split_indices
from ..runtime import CFG, PATHS
from ..data.inputs import Inputs
from ..models.runner import ModelRunner
from .metrics import metrics
from .inference import predict


def main():
    lock_run()
    verify_frozen()
    for task in CFG['tasks']:
        rows = rows_for(task)
        indices = split_indices(rows, ['test'])
        labels = np.array([r['label'] for r in rows])
        results = []
        for name in CFG['models']:
            for seed in CFG['seeds']:
                path = fit_path(task, name, seed)
                record = json.loads(path.read_text())
                runner = ModelRunner(name, seed)
                runner.restore(torch.load(path.with_suffix('.pt'), map_location='cpu', weights_only=False))
                inputs = Inputs(task, runner.spec, 'test', record['normalizer'])
                probabilities = predict(runner, inputs, indices)
                results.append(dict(model=name, seed=seed, probabilities=probabilities.tolist(),
                                    thresholds=record['thresholds'],
                                    metrics=metrics(labels[indices], probabilities, record['thresholds'])))
                del runner, inputs
                if CFG['device'] == 'mps':
                    torch.mps.empty_cache()
        save_json(PATHS.run_dir / 'predictions' / f'{task}.json',
                  dict(files=[rows[i]['file'] for i in indices],
                       labels=labels[indices].tolist(), results=results))
        print(f'Evaluated {task}: {len(results)} model/seed runs', flush=True)
