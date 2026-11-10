"""Presence BCE training and validation-only checkpoint/threshold selection."""
import argparse
import hashlib
import json
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
import torch
from torch import nn

from .artifacts import digest, fit_path, lock_run, save_json
from .benchmark import binary_metrics, make_schedule, select_threshold
from .data import rows_for, split_indices
from .features import load_features, train_normalizer
from .models import MODEL_SPECS, build_classifier
from .runtime import CFG, PATHS


def metrics(labels, probabilities, thresholds):
    return dict(ap=float(average_precision_score(labels, probabilities)),
                auroc=float(roc_auc_score(labels, probabilities)),
                bce=float(log_loss(labels, probabilities)),
                operating={name: binary_metrics(labels, probabilities >= cut)
                           for name, cut in thresholds.items()})


def choose_thresholds(labels, probabilities):
    return {name: select_threshold(labels, probabilities, budget)
            for name, budget in [('accuracy', None), ('val1', .01), ('val5', .05)]}


def state_hash(state):
    hasher = hashlib.sha256()
    for name, value in state.items():
        hasher.update(name.encode())
        hasher.update(value.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


class Inputs:
    """Map global recording indices to a single complete, read-only split cache."""

    def __init__(self, task, spec, group, normalizer=None):
        kind = 'prefix15' if spec.lora else spec.features
        self.features, indices = load_features(task, kind, group)
        self.positions = {int(index): position for position, index in enumerate(indices)}
        self.normalizer = normalizer
        if spec.features == 'logmel':
            if normalizer is None:
                train = split_indices(rows_for(task), ['train'], training=True)
                mean, std = train_normalizer(self.features, [self.positions[int(i)] for i in train])
                self.normalizer = dict(mean=mean.tolist(), std=std.tolist())
            mean = np.array(self.normalizer['mean'], dtype=np.float32)
            std = np.array(self.normalizer['std'], dtype=np.float32)
            self.features = (np.array(self.features) - mean) / std

    def take(self, indices):
        positions = [self.positions[int(i)] for i in indices]
        return torch.from_numpy(np.array(self.features[positions], copy=True))


class ModelRunner:
    """CPU CLAP heads; native-device baselines; optional differentiable LoRA tail."""

    def __init__(self, name, seed):
        self.spec = MODEL_SPECS[name]
        self.device = CFG['device'] if name in ('cnn_2017', 'lim_1d_crnn', 'phan_aed_net', 'phan_dnn') else 'cpu'
        self.microbatch = CFG['cnn_microbatch_clips'] if name in (
            'cnn_2017', 'lim_1d_crnn', 'phan_aed_net', 'phan_dnn') else (
            CFG['mlp_microbatch_clips'] if name == 'mlp_2017' else CFG['clap_microbatch_clips'])
        self.head = build_classifier(name, seed).to(self.device)
        self.tail = None
        if self.spec.lora:
            from .models.lora import AudioTail, load_full
            base = load_full(PATHS.clap_model_dir)
            torch.manual_seed(20261023 + seed)
            self.tail = AudioTail(base, rank=CFG['rank'], alpha=CFG['alpha']).to(CFG['device']).eval()
            del base

    def embeddings(self, features):
        if self.tail is None:
            return features.to(self.device)
        encoded = self.tail(features.flatten(0, 1).to(CFG['device']))
        return encoded.reshape(len(features), 15, 512).cpu()

    def logits(self, features):
        return self.head(self.embeddings(features))

    def snapshot(self):
        return dict(head={k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
                    adapter=self.tail.adapter_state() if self.tail else None)

    def restore(self, state):
        self.head.load_state_dict(state['head'])
        if self.tail:
            self.tail.restore_adapter(state['adapter'])


def predict(runner, inputs, indices):
    runner.head.eval()
    probabilities = []
    batch = 16 if runner.tail else runner.microbatch
    with torch.no_grad():
        for start in range(0, len(indices), batch):
            embedded = runner.embeddings(inputs.take(indices[start:start + batch]))
            for offset in range(0, len(embedded), runner.microbatch):
                logits = runner.head(embedded[offset:offset + runner.microbatch])
                if runner.spec.features == 'logmel':
                    probabilities.append(expit(logits.cpu().numpy()))
                else:
                    probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities)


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
    inputs = Inputs(task, MODEL_SPECS[name], 'trainval')
    torch.set_num_threads(2 if name in ('cnn_2017', 'lim_1d_crnn', 'phan_aed_net', 'phan_dnn') else 4)
    runner = ModelRunner(name, seed)
    if runner.tail:
        frozen, frozen_ids = load_features(task, 'clap15', 'trainval')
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
    parser.add_argument('--model', choices=list(MODEL_SPECS))
    parser.add_argument('--seed', type=int, choices=CFG['seeds'])
    args = parser.parse_args()
    for task in [args.task] if args.task else CFG['tasks']:
        for model in [args.model] if args.model else CFG['models']:
            for seed in [args.seed] if args.seed is not None else CFG['seeds']:
                fit_one(task, model, seed)
