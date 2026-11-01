"""Finite local benchmark on unchanged official 30-second recordings."""

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
from zipfile import ZipFile
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from scipy.special import expit
from transformers import ClapProcessor

from .benchmark import (
    binary_metrics,
    make_schedule,
    require_fits,
    select_threshold,
    slice_windows,
)
from .models import PoolHead, decode_audio
from .encoder import AudioTail, full_with_prefix, load_full
from .runtime import (
    CFG,
    CONFIG_PATH,
    PATHS,
    mps_allocated_bytes,
    mps_driver_bytes,
    empty_device_cache,
)

D = PATHS.run_dir
MODEL = PATHS.clap_model_dir
CONFIG_SHA = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_state(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def state_hash(state):
    h = hashlib.sha256()
    for name, value in state.items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def status(**fields):
    atomic_json(D / "progress.json", dict(pid=os.getpid(), **fields))


def lock():
    """Fingerprint this cleaned implementation, independently of old source locks."""
    code = Path(__file__).resolve().parent
    files = {"src/rare_sound/" + p.name: p for p in code.glob("*.py")}
    files.update(
        {
            "configs/official30.json": CONFIG_PATH,
            "data/official30/manifest.json": PATHS.data_dir / "manifest.json",
            "clap/config.json": MODEL / "config.json",
            "clap/preprocessor_config.json": MODEL / "preprocessor_config.json",
        }
    )
    value = dict(
        config_sha256=CONFIG_SHA,
        config=CFG,
        sources={
            name: hashlib.sha256(p.read_bytes()).hexdigest()
            for name, p in sorted(files.items())
        },
    )
    path = D / "protocol_lock.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("Locked run code/config changed; choose a new --run-dir")
    if not path.exists():
        atomic_json(path, value)
    return value


def context(task):
    rows = [
        r
        for r in json.loads((PATHS.data_dir / "manifest.json").read_text())
        if r["task"] == task
    ]
    ids = {
        s: np.array([i for i, r in enumerate(rows) if r["split"] == s], dtype=int)
        for s in ["train", "val", "test"]
    }
    y = np.array([r["label"] for r in rows], dtype=int)
    return rows, ids, y


@lru_cache(maxsize=16)
def archive(name):
    path = PATHS.archive_dir / name
    if not path.with_suffix(path.suffix + ".verified.json").exists():
        raise ValueError(("Official archive not yet checksum-verified", name))
    return ZipFile(path)


def read_wave(row):
    raw = archive(row["archive"]).read(row["member"])
    wave, audit = decode_audio(raw)
    audit.update(
        file=row["file"],
        raw_sha256=hashlib.sha256(raw).hexdigest(),
        mono48_sha256=hashlib.sha256(wave.tobytes()).hexdigest(),
    )
    return wave, audit


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def caches(task):
    c = D / "cache" / task
    c.mkdir(parents=True, exist_ok=True)
    n = len(context(task)[0])
    arrays = {}
    for name, shape in [
        ("prefix15", (n, 15, 64, 768)),
        ("features15", (n, 15, 512)),
        ("global3", (n, 512)),
    ]:
        path = c / (name + ".npy")
        arrays[name] = np.lib.format.open_memmap(
            path, mode="r+" if path.exists() else "w+", dtype="float32", shape=shape
        )
    done_path = c / "completed.npy"
    done = np.load(done_path) if done_path.exists() else np.zeros(n, dtype=bool)
    return c, arrays, done


def all_fits():
    records = []
    for task in CFG["tasks"]:
        path = D / "artifacts" / task / "fits.json"
        if path.exists():
            records.extend(json.loads(path.read_text()))
    return records


def expected_fits():
    return [
        (t, a, s)
        for t in CFG["tasks"]
        for a in CFG["neural_arms"]
        for s in CFG["seeds"]
    ]


def cache(task, splits):
    lock()
    if "test" in splits:
        require_fits(all_fits(), expected_fits(), CFG["optimizer_updates"])
    if shutil.disk_usage(D).free < 12 * 2**30:
        raise ValueError("Less than12GiB disk headroom; do not grow caches")
    rows, ids, _ = context(task)
    c, arrays, done = caches(task)
    wanted = np.concatenate([ids[s] for s in splits])
    todo = wanted[~done[wanted]]
    if not len(todo):
        return
    base = load_full(MODEL).to(CFG["device"])
    proc = ClapProcessor.from_pretrained(MODEL, local_files_only=True)
    began = time.perf_counter()
    audits = []
    batch = 2

    def encode(waves, prefix=False):
        inputs = {
            k: v.to(CFG["device"])
            for k, v in proc(
                audio=waves, sampling_rate=48000, padding="pad", return_tensors="pt"
            ).items()
        }
        if prefix:
            pr, fe, dim = full_with_prefix(base, inputs)
            if dim != (8, 8):
                raise ValueError(dim)
        else:
            pr = None
            with torch.no_grad():
                fe = base.get_audio_features(**inputs)
        return pr, torch.nn.functional.normalize(fe, dim=-1).cpu().numpy()

    for offset in range(0, len(todo), batch):
        b = todo[offset : offset + batch]
        decoded = [read_wave(rows[i]) for i in b]
        waves = [r[0] for r in decoded]
        pr, fe = encode([w for x in waves for w in slice_windows(x, 15)], prefix=True)
        arrays["prefix15"][b] = pr.cpu().numpy().reshape(len(b), 15, 64, 768)
        arrays["features15"][b] = fe.reshape(len(b), 15, 512)
        _, fe = encode([x[s : s + 480000] for x in waves for s in (0, 480000, 960000)])
        arrays["global3"][b] = unit(fe.reshape(len(b), 3, 512).mean(axis=1))
        done[b] = True
        audits.extend(r[1] for r in decoded)
        if (offset + len(b)) % 16 == 0 or offset + len(b) == len(todo):
            for array in arrays.values():
                array.flush()
            np.save(c / "completed.npy", done)
            with (c / "audio_audit.jsonl").open("a") as f:
                for audit in audits:
                    f.write(json.dumps(audit) + "\n")
            audits = []
            elapsed = time.perf_counter() - began
            status(
                stage="cache",
                task=task,
                splits=splits,
                completed=int(done.sum()),
                total=len(rows),
                seconds=elapsed,
            )
            print(
                "CACHE",
                task,
                int(done.sum()),
                "/",
                len(rows),
                round(elapsed, 1),
                "s",
                flush=True,
            )
    timing_path = c / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else []
    timing.append(
        dict(
            splits=splits,
            clips=len(todo),
            seconds=time.perf_counter() - began,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            mps_driver_bytes=mps_driver_bytes(),
        )
    )
    atomic_json(timing_path, timing)


def embedding(tail, arrays, batch, count):
    if tail is None:
        return torch.from_numpy(np.array(arrays[f"features{count}"][batch], copy=True))
    prefix = torch.from_numpy(np.array(arrays["prefix15"][batch], copy=True)).to(
        CFG["device"]
    )
    return tail(prefix.flatten(0, 1)).reshape(len(batch), 15, 512).cpu()


def predict(tail, head, arrays, indices, count):
    head.eval()
    predictions = []
    with torch.no_grad():
        for offset in range(0, len(indices), CFG["microbatch_clips"]):
            b = indices[offset : offset + CFG["microbatch_clips"]]
            predictions.append(
                torch.sigmoid(head(embedding(tail, arrays, b, count))).numpy()
            )
    return np.concatenate(predictions)


def fit(task):
    lock()
    rows, ids, y = context(task)
    c, arrays, done = caches(task)
    if not done[np.r_[ids["train"], ids["val"]]].all():
        raise ValueError("TRAIN/VAL features incomplete")
    a = D / "artifacts" / task
    a.mkdir(parents=True, exist_ok=True)
    fits_path = a / "fits.json"
    fits = json.loads(fits_path.read_text()) if fits_path.exists() else []
    finished = {(r["arm"], r["seed"]) for r in fits}
    base = load_full(MODEL)
    for seed in CFG["seeds"]:
        schedule = make_schedule(
            ids["train"], seed, CFG["optimizer_updates"], CFG["effective_batch_clips"]
        )
        order_hash = hashlib.sha256(schedule.tobytes()).hexdigest()
        torch.manual_seed(20261023 + seed)
        template = AudioTail(base, rank=CFG["rank"], alpha=CFG["alpha"])
        initial = template.adapter_state()
        del template
        for arm in CFG["neural_arms"]:
            if (arm, seed) in finished:
                continue
            count = 15
            pooling = "max" if arm.startswith("max") else "attention"
            torch.manual_seed(seed)
            head = PoolHead(pooling)
            core_hash = state_hash(
                {k: v for k, v in head.state_dict().items() if not k.startswith("att.")}
            )
            tail = None
            adapter = []
            if arm == "lora15":
                tail = AudioTail(base, rank=CFG["rank"], alpha=CFG["alpha"]).to(
                    CFG["device"]
                )
                tail.restore_adapter(initial)
                adapter = [p for p in tail.parameters() if p.requires_grad]
            groups = [dict(params=head.parameters(), lr=CFG["head_lr"])]
            if adapter:
                groups.append(dict(params=adapter, lr=CFG["lora_lr"]))
            optimizer = torch.optim.AdamW(groups, weight_decay=CFG["weight_decay"])
            best = -1.0
            best_step = 0
            history = []
            losses = []
            start = 0
            elapsed_before = 0.0
            gradient_audit = []
            last = a / f"{arm}_{seed}_last.pt"
            if last.exists():
                checkpoint = torch.load(last, map_location="cpu", weights_only=False)
                if (
                    checkpoint["config_sha256"] != CONFIG_SHA
                    or checkpoint["batch_order_sha256"] != order_hash
                ):
                    raise ValueError("Resume config mismatch")
                head.load_state_dict(checkpoint["head"])
                if tail is not None:
                    tail.restore_adapter(checkpoint["adapter"])
                optimizer.load_state_dict(checkpoint["optimizer"])
                start = checkpoint["step"]
                best = checkpoint["best_ap"]
                best_step = checkpoint["best_step"]
                history = checkpoint["history"]
                losses = checkpoint["losses"]
                elapsed_before = checkpoint["seconds"]
                gradient_audit = checkpoint["gradient_audit"]
            began = time.perf_counter()
            peak_mps = 0

            def snapshot(step):
                return dict(
                    head={
                        k: v.detach().cpu().clone()
                        for k, v in head.state_dict().items()
                    },
                    adapter=tail.adapter_state() if tail is not None else None,
                    task=task,
                    arm=arm,
                    seed=seed,
                    step=step,
                    config_sha256=CONFIG_SHA,
                    batch_order_sha256=order_hash,
                )

            for step in range(start, CFG["optimizer_updates"]):
                head.train()
                optimizer.zero_grad(set_to_none=True)
                batch = schedule[step]
                batch_loss = 0.0
                for offset in range(0, len(batch), CFG["microbatch_clips"]):
                    b = batch[offset : offset + CFG["microbatch_clips"]]
                    logits = head(embedding(tail, arrays, b, count))
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, torch.tensor(y[b], dtype=torch.float32)
                    ) * (len(b) / len(batch))
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    loss.backward()
                    batch_loss += float(loss.detach())
                    if tail is not None:
                        peak_mps = max(peak_mps, mps_allocated_bytes())
                if tail is not None and step < 2:
                    gradient_audit.append(
                        {
                            n: float(p.grad.norm().cpu())
                            for n, p in tail.named_parameters()
                            if p.requires_grad
                        }
                    )
                    if any(
                        p.grad is not None
                        for p in tail.parameters()
                        if not p.requires_grad
                    ):
                        raise ValueError("Frozen encoder received gradient")
                optimizer.step()
                losses.append(batch_loss)
                if (step + 1) % CFG["validation_every_updates"] == 0:
                    vp = predict(tail, head, arrays, ids["val"], count)
                    ap = float(average_precision_score(y[ids["val"]], vp))
                    history.append(dict(step=step + 1, ap=ap))
                    if ap > best:
                        best = ap
                        best_step = step + 1
                        save_state(a / f"{arm}_{seed}_best.pt", snapshot(step + 1))
                    elapsed = elapsed_before + time.perf_counter() - began
                    save_state(
                        last,
                        dict(
                            **snapshot(step + 1),
                            optimizer=optimizer.state_dict(),
                            best_ap=best,
                            best_step=best_step,
                            history=history,
                            losses=losses,
                            seconds=elapsed,
                            gradient_audit=gradient_audit,
                        ),
                    )
                    status(
                        stage="fit",
                        task=task,
                        arm=arm,
                        seed=seed,
                        step=step + 1,
                        val_ap=ap,
                        best_val_ap=best,
                        seconds=elapsed,
                    )
                    print(
                        "FIT",
                        task,
                        arm,
                        seed,
                        step + 1,
                        "VAL_AP",
                        round(ap, 5),
                        round(elapsed, 1),
                        "s",
                        flush=True,
                    )
            save_state(a / f"{arm}_{seed}_final.pt", snapshot(CFG["optimizer_updates"]))
            if tail is not None and not any(
                v > 0 for k, v in gradient_audit[-1].items() if k.endswith(".A")
            ):
                raise ValueError("LoRA did not receive gradients")
            fits.append(
                dict(
                    task=task,
                    arm=arm,
                    seed=seed,
                    updates=CFG["optimizer_updates"],
                    best_step=best_step,
                    best_val_ap=best,
                    history=history,
                    losses=losses,
                    seconds=elapsed_before + time.perf_counter() - began,
                    batch_order_sha256=order_hash,
                    shared_core_init_sha256=core_hash,
                    initial_adapter_sha256=(
                        state_hash(initial) if tail is not None else None
                    ),
                    head_parameters=sum(p.numel() for p in head.parameters()),
                    lora_parameters=sum(p.numel() for p in adapter),
                    peak_mps_tensor_bytes=peak_mps,
                    gradient_audit=gradient_audit,
                    config_sha256=CONFIG_SHA,
                )
            )
            atomic_json(fits_path, fits)
            del tail, head, optimizer, adapter
            empty_device_cache()


def curve_metrics(y, probabilities, thresholds):
    fpr, recall, _ = roc_curve(y, probabilities, drop_intermediate=False)
    return dict(
        ap=float(average_precision_score(y, probabilities)),
        auc=float(roc_auc_score(y, probabilities)),
        operating={
            name: dict(threshold=float(t), **binary_metrics(y, probabilities >= t))
            for name, t in thresholds.items()
        },
        diagnostic_roc_recall={
            str(b): float(max(recall[fpr <= b + 1e-12])) for b in [0.01, 0.05]
        },
    )


def evaluate(task):
    lock()
    require_fits(all_fits(), expected_fits(), CFG["optimizer_updates"])
    rows, ids, y = context(task)
    c, arrays, done = caches(task)
    if not done.all():
        raise ValueError("Missing TEST features")
    a = D / "artifacts" / task
    results = []
    base = load_full(MODEL)
    for arm in CFG["linear_arms"]:
        x = (
            np.asarray(arrays["global3"], dtype=np.float64)
            if arm == "global3"
            else unit(
                np.asarray(arrays["features" + arm[4:]], dtype=np.float64).mean(axis=1)
            )
        )
        began = time.perf_counter()
        model = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-6, max_iter=2000).fit(
            x[ids["train"]], y[ids["train"]]
        )
        if int(model.n_iter_[0]) >= 2000:
            raise ValueError("Unconverged linear baseline")
        residual = model.predict_proba(x[ids["train"]])[:, 1] - y[ids["train"]]
        gradient = np.r_[
            x[ids["train"]].T @ residual / len(ids["train"])
            + model.coef_.reshape(-1) / len(ids["train"]),
            residual.mean(),
        ]
        if abs(gradient).max() > 1e-5:
            raise ValueError("Linear optimum gradient too large")
        vp = model.predict_proba(x[ids["val"]])[:, 1]
        tp = model.predict_proba(x[ids["test"]])[:, 1]
        np.savez(
            a / f"{arm}_linear.npz",
            coef=model.coef_,
            intercept=model.intercept_,
            classes=model.classes_,
        )
        results.append(
            dict(
                arm=arm,
                seed=None,
                validation=vp.tolist(),
                test=tp.tolist(),
                fit_seconds=time.perf_counter() - began,
                trainable_parameters=513,
                train_gradient_inf=float(abs(gradient).max()),
            )
        )
    for arm in CFG["neural_arms"]:
        count = 15
        for seed in CFG["seeds"]:
            head = PoolHead("max" if arm.startswith("max") else "attention")
            ck = torch.load(
                a / f"{arm}_{seed}_best.pt", weights_only=False, map_location="cpu"
            )
            head.load_state_dict(ck["head"])
            tail = None
            if arm == "lora15":
                tail = AudioTail(base, rank=CFG["rank"], alpha=CFG["alpha"]).to(
                    CFG["device"]
                )
                tail.restore_adapter(ck["adapter"])
            vp = predict(tail, head, arrays, ids["val"], count)
            tp = predict(tail, head, arrays, ids["test"], count)
            results.append(
                dict(
                    arm=arm,
                    seed=seed,
                    validation=vp.tolist(),
                    test=tp.tolist(),
                    best_step=ck["step"],
                )
            )
            del head, tail
            empty_device_cache()
    for result in results:
        vp = np.array(result["validation"])
        tp = np.array(result["test"])
        thresholds = dict(
            val_accuracy=select_threshold(y[ids["val"]], vp),
            fixed_0_5=0.5,
            val1=select_threshold(y[ids["val"]], vp, 0.01),
            val5=select_threshold(y[ids["val"]], vp, 0.05),
        )
        result["validation_metrics"] = curve_metrics(y[ids["val"]], vp, thresholds)
        result["test_metrics"] = curve_metrics(y[ids["test"]], tp, thresholds)
    atomic_json(
        a / "results.json",
        dict(
            task=task,
            results=results,
            validation_files=[rows[i]["file"] for i in ids["val"]],
            test_files=[rows[i]["file"] for i in ids["test"]],
            validation_labels=y[ids["val"]].tolist(),
            test_labels=y[ids["test"]].tolist(),
            config_sha256=CONFIG_SHA,
        ),
    )
    print("EVALUATED", task, len(results), "model runs", flush=True)


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["cache-trainval", "fit", "cache-test", "evaluate", "lock"],
    )
    parser.add_argument("task", nargs="?", choices=CFG["tasks"])
    args = parser.parse_args()
    if args.action == "lock":
        lock()
    elif args.action == "cache-trainval":
        cache(args.task, ["train", "val"])
    elif args.action == "cache-test":
        cache(args.task, ["test"])
    elif args.action == "fit":
        fit(args.task)
    elif args.action == "evaluate":
        evaluate(args.task)


if __name__ == "__main__":
    main()
