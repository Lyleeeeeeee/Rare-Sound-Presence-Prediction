"""Presence BCE training and validation-only checkpoint/threshold selection."""
import argparse
import hashlib
import json
import time

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn

from .checkpoints import digest, fit_path, lock_run, save_json
from ..evaluation.metrics import make_schedule, metrics, choose_thresholds
from ..evaluation.inference import predict
from ..data.dataset import rows_for, split_indices
from ..data.features import load_features
from ..data.inputs import Inputs
from ..models import AVAILABLE_MODEL_SPECS
from ..models.runner import ModelRunner
from ..runtime import CFG, PATHS


def state_hash(state):
    hasher = hashlib.sha256()
    for name, value in state.items():
        hasher.update(name.encode())
        hasher.update(value.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def fit_one(task, name, seed):
    lock_run()
    output = fit_path(task, name, seed)
    if output.exists():
        record = json.loads(output.read_text())
        if record['protocol_sha256'] != digest(PATHS.run_dir / 'protocol.json'):
            raise ValueError('Existing fit belongs to another protocol')
        return
    rows = rows_for(task)
    train = split_indices(rows, ['train'], training=True)
    val = split_indices(rows, ['val'], training=True)
    labels = np.array([r['label'] for r in rows])
    inputs = Inputs(task, AVAILABLE_MODEL_SPECS[name], 'trainval')
    native_logmel = AVAILABLE_MODEL_SPECS[name].features == 'logmel' and name != 'mlp_2017'
    torch.set_num_threads(2 if native_logmel else 4)
    runner = ModelRunner(name, seed)
    if runner.tail:
        frozen, frozen_ids = load_features(task, runner.spec.features, 'trainval')
        positions = {int(index): position for position, index in enumerate(frozen_ids)}
        check_ids = train[:2]
        with torch.no_grad():
            replay = runner.embeddings(inputs.take(check_ids)).numpy()
        expected = np.array(frozen[[positions[int(i)] for i in check_ids]])
        if float(np.max(np.abs(replay - expected))) > 3e-6:
            raise ValueError('LoRA zero-adapter replay differs from frozen CLAP features')
    initial = state_hash(runner.head.state_dict())
    groups = [dict(params=runner.head.parameters(), lr=CFG['head_lr'])]
    adapter = [p for p in runner.tail.parameters() if p.requires_grad] if runner.tail else []
    if adapter:
        groups.append(dict(params=adapter, lr=CFG['lora_lr']))
    optimizer = torch.optim.AdamW(groups, weight_decay=CFG['weight_decay'])
    schedule = make_schedule(train, seed, CFG['optimizer_updates'], CFG['effective_batch_clips'])
    best_ap = -1.
    trace = []
    began = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    for step, batch in enumerate(schedule, 1):
        runner.head.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.
        for start in range(0, len(batch), runner.microbatch):
            selected = batch[start:start + runner.microbatch]
            logits = runner.logits(inputs.take(selected))
            target = torch.tensor(labels[selected], dtype=torch.float32, device=logits.device)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
            loss = loss * (len(selected) / len(batch))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            train_loss += float(loss.detach().cpu())
        if runner.tail and step <= 2:
            if any(p.grad is not None for p in runner.tail.parameters() if not p.requires_grad):
                raise ValueError('Frozen encoder received gradients')
            if step == 2 and not any(p.grad is not None and float(p.grad.abs().sum()) > 0
                                     for n, p in runner.tail.named_parameters() if n.endswith('.A')):
                raise ValueError('LoRA adapters are not learning')
        optimizer.step()
        if step % CFG['validation_every_updates'] == 0:
            probabilities = predict(runner, inputs, val)
            ap = float(average_precision_score(labels[val], probabilities))
            trace.append(dict(update=step, train_bce=train_loss, val_ap=ap))
            if ap > best_ap:
                best_ap, best_step = ap, step
                best_probabilities = probabilities.copy()
                torch.save(runner.snapshot(), output.with_suffix('.pt'))
            save_json(PATHS.run_dir / 'progress.json',
                      dict(task=task, model=name, seed=seed, update=step, val_ap=ap, best_val_ap=best_ap))
    thresholds = choose_thresholds(labels[val], best_probabilities)
    save_json(output, dict(task=task, model=name, seed=seed, updates=CFG['optimizer_updates'],
              best_step=best_step, best_val_ap=best_ap, trace=trace,
              seconds=time.perf_counter() - began, thresholds=thresholds,
              val_probabilities=best_probabilities.tolist(),
              val_metrics=metrics(labels[val], best_probabilities, thresholds),
              normalizer=inputs.normalizer,
              initial_head_sha256=initial,
              batch_order_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),
              head_parameters=sum(p.numel() for p in runner.head.parameters()),
              adapter_parameters=sum(p.numel() for p in adapter),
              checkpoint_sha256=digest(output.with_suffix('.pt')),
              protocol_sha256=digest(PATHS.run_dir / 'protocol.json')))
    print(f'Fitted {task}/{name}/seed{seed}: VAL AP={best_ap:.4f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=CFG['tasks'])
    parser.add_argument('--model', choices=list(AVAILABLE_MODEL_SPECS))
    parser.add_argument('--seed', type=int, choices=CFG['seeds'])
    args = parser.parse_args()
    for task in [args.task] if args.task else CFG['tasks']:
        for model in [args.model] if args.model else CFG['models']:
            for seed in [args.seed] if args.seed is not None else CFG['seeds']:
                fit_one(task, model, seed)
