"""Synthetic masked-MQAR reproduction. No downloads or prepared data."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .operator import Model

KEYS, VALUES = 4096, 256
MASK = KEYS + VALUES
SEEDS = (915001, 915002)
LOADS = (64, 128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096)


def batch(size, facts, generator):
    if not 1 <= facts <= KEYS:
        raise ValueError(f"facts must be between 1 and {KEYS}")
    keys = torch.rand(size, KEYS, generator=generator).argsort(-1)[:, :facts]
    values = torch.randint(KEYS, MASK, (size, facts), generator=generator)
    order = torch.rand(size, facts, generator=generator).argsort(-1)
    query_keys, labels = keys.gather(1, order), values.gather(1, order)
    context = torch.stack((keys, values), -1).flatten(1)
    query = torch.stack((query_keys, torch.full_like(query_keys, MASK)), -1).flatten(1)
    tokens = torch.cat((context, query), -1)
    targets = torch.full_like(tokens, -100)
    targets[:, 2 * facts::2] = labels
    return tokens, targets


def input_digest(x, y):
    digest = hashlib.sha256(x.numpy().astype("<i8", copy=False).tobytes())
    digest.update(y.numpy().astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for part in iter(lambda: source.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


@torch.inference_mode()
def recall(model, x, y, facts, device, batch_size):
    counts = []
    was_training = model.training
    model.eval()
    for tokens, labels in zip(x.split(batch_size), y.split(batch_size)):
        h = model.hidden(tokens.to(device))
        pred = model.head(model.ln(h[:, 2 * facts::2])).argmax(-1).cpu()
        counts.extend((pred == labels[:, 2 * facts::2]).sum(-1).tolist())
    model.train(was_training)
    return counts


def train(config, path, device, *, resume=False):
    """Run the specified schedule, with an atomic resume file at every checkpoint."""
    torch.manual_seed(config["seed"])
    model = Model(config["cells"], config["route"], seed=config["seed"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config["lr"], total_steps=config["steps"], pct_start=0.1)
    rng = torch.Generator().manual_seed(config["seed"])
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = path / "resume.pt"
    previous_step = 0
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("resume configuration differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        rng.set_state(saved["data_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        previous_step = saved["step"]
        if scheduler.last_epoch != previous_step:
            raise ValueError("checkpoint and scheduler steps differ")
    elif checkpoint.exists():
        raise FileExistsError("output already has a checkpoint; pass --resume or choose a new directory")
    validation_rng = torch.Generator().manual_seed(1234)
    validation_size = config.get("validation_size", 256)
    validation_facts = config["curriculum"][-1][1]
    validation = [batch(validation_size, validation_facts, validation_rng)
                  for _ in range(config.get("validation_batches", 4))]
    for step in range(previous_step + 1, config["steps"] + 1):
        facts = next(facts for last, facts in config["curriculum"] if step <= last)
        x, y = batch(config["batch"], facts, rng)
        loss = F.cross_entropy(model(x.to(device)).flatten(0, 1), y.to(device).flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % config["eval_every"] == 0 or step == config["steps"]:
            correct = sum(sum(recall(model, vx, vy, validation_facts, device, min(32, validation_size)))
                          for vx, vy in validation)
            metric = correct / (len(validation) * validation_size * validation_facts)
            print(json.dumps({"step": step, "loss": loss.item(), "validation_recall": metric}), flush=True)
        if step % config["checkpoint_every"] == 0 or step == config["steps"]:
            saved = dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), step=step, data_rng=rng.get_state(),
                         cpu_rng=torch.get_rng_state())
            tmp = path / "resume.tmp"
            torch.save(saved, tmp)
            tmp.replace(checkpoint)
    return checkpoint


def score(path, loads, device, eval_batch):
    fingerprint = file_digest(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    model = Model(cfg["cells"], cfg["route"], seed=cfg["seed"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    results = {}
    for facts in loads:
        counts, hashes = [], []
        for seed in SEEDS:
            x, y = batch(16, facts, torch.Generator().manual_seed(seed))
            hashes.append(input_digest(x, y))
            counts.append(recall(model, x, y, facts, device, eval_batch))
        results[facts] = {"recall_percent": 100 * sum(map(sum, counts)) / (32 * facts),
                          "counts_by_seed": counts, "inputs_sha256": hashes}
    if file_digest(path) != fingerprint:
        raise RuntimeError("checkpoint changed during scoring")
    return {"checkpoint_sha256": fingerprint, "step": saved["step"],
            "training_complete": saved["step"] == cfg["steps"], "seeds": SEEDS,
            "scores": results, "config": cfg}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--resume", action="store_true")
    evaluate = sub.add_parser("score")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--loads", type=int, nargs="+", default=LOADS)
    evaluate.add_argument("--eval-batch", type=int, default=2)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--output", type=Path, required=True)
    for command in (fit, evaluate, smoke):
        command.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
        command.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    if a.command == "train":
        train(json.loads(a.config.read_text()), a.output, a.device, resume=a.resume)
    elif a.command == "score":
        result = score(a.checkpoint, a.loads, a.device, a.eval_batch)
        a.output.write_text(json.dumps(result, indent=2) + "\n")
    else:
        cfg = {"cells": 256, "route": "drawers", "seed": 0, "steps": 2, "batch": 2,
               "curriculum": [[2, 2]], "lr": 0.001, "eval_every": 1, "checkpoint_every": 1,
               "validation_size": 2, "validation_batches": 1}
        for route in ("drawers", "pk"):
            cfg["route"] = route
            checkpoint = train(cfg, a.output / route, a.device)
            result = score(checkpoint, (2,), a.device, 2)
            (checkpoint.parent / "score.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps({"route": route, "train_score_smoke": result["training_complete"]}), flush=True)


if __name__ == "__main__":
    main()
