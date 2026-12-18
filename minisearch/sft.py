"""SFT-only study on the first 250 training questions of the overnight manifest."""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from statistics import mean

import torch

from .experiment import collect
from .fixtures import normalize
from .hotpot import REVISION, load
from .overnight import ROOT
from .policy import MODEL, REV
from .train import (
    SFT_BATCH_SIZE,
    SFT_LR,
    make_demos,
    new_policy,
    sft_optimizer,
    train_epoch,
    validation_loss,
    write,
)


def split_tasks(tasks, seed):
    items = list(tasks)
    ids = {t["task_id"] for t in items}
    questions = {" ".join(t["question"].casefold().split()) for t in items}
    if len(items) < 2 or len(ids) != len(items) or len(questions) != len(items):
        raise ValueError("need distinct task IDs and questions")
    random.Random(seed).shuffle(items)
    n = max(1, len(items) // 5)
    return items[n:], items[:n]


def cold_metrics(groups):
    distinct, mixed = [], []
    for group in groups:
        if len(group) != 4 or len({r["task"]["task_id"] for r in group}) != 1:
            raise ValueError("expected four samples per question")
        answers = {normalize(r["answer"]) for r in group if r["reason"] == "answer"}
        distinct.append(len(answers))
        mixed.append(len({r["reward"] for r in group}) > 1)
    return dict(
        distinct_answers=mean(distinct),
        nonzero_rate=mean(mixed),
        sample_em=mean(r["reward"] for g in groups for r in g),
    )


@torch.no_grad()
def evaluate(p, tasks, labels, seed, folder):
    greedy, groups = [], []
    for i, task in enumerate(tasks):
        gold = labels[task["task_id"]]
        greedy.append(collect(task, gold, "h1", p, seed, False))
        groups.append(
            [collect(task, gold, "h1", p, seed + 4 * i + j, True) for j in range(4)]
        )
        if (i + 1) % 10 == 0:
            print(folder.name, "evaluated", i + 1, "/", len(tasks), flush=True)
    p.sample = False
    write(folder / "greedy.json", greedy)
    write(folder / "samples.json", groups)
    return dict(
        em=mean(r["reward"] for r in greedy),
        f1=mean(r["f1"] for r in greedy),
        valid_rate=mean(r["reason"] == "answer" for r in greedy),
        searches=mean(r["searches"] for r in greedy),
        coverage=mean(r["coverage"] for r in greedy),
        **cold_metrics(groups),
    )


def warm_start(p, tasks, labels, out, *, epochs=5, patience=2, seed=42):
    from .sft_report import report

    if out.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("runs/ten-hour is read-only for this experiment")
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    fit, valid = split_tasks(tasks, seed)
    out.mkdir(parents=True, exist_ok=False)
    demos = make_demos(p, fit, labels)
    held = make_demos(p, valid, labels)
    write(out / "demos.json", demos)
    write(out / "validation-demos.json", held)
    meta = dict(
        model=MODEL,
        revision=REV,
        dataset=REVISION,
        seed=seed,
        epochs=epochs,
        patience=patience,
        train_ids=[t["task_id"] for t in fit],
        validation_ids=[t["task_id"] for t in valid],
        train_demos=len(demos),
        validation_demos=len(held),
        batch_size=SFT_BATCH_SIZE,
        lr=SFT_LR,
        sample=dict(temperature=1.0, top_k=0, top_p=1.0, group_size=4),
    )
    write(out / "manifest.json", meta)
    print(
        "SFT demos",
        len(demos),
        "validation demos",
        len(held),
        "questions",
        len(valid),
        flush=True,
    )
    opt = sft_optimizer(p)
    rng = random.Random(seed)
    history = []
    best_loss, best_epoch = math.inf, 0
    params = [x for x in p.model.parameters() if x.requires_grad]
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        folder = out / f"epoch-{epoch:02d}"
        rng.shuffle(demos)
        before = [x.detach().clone() for x in params]
        log = train_epoch(p, opt, demos)
        delta = (
            torch.stack(
                [(x.detach() - b).square().sum() for x, b in zip(params, before)]
            )
            .sum()
            .sqrt()
            .item()
        )
        loss = validation_loss(p.model, held)
        if not math.isfinite(loss):
            raise ValueError("nonfinite validation loss")
        p.model.save_pretrained(str(folder), save_embedding_layers=False)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            # Only adapter files exist here. Keep evaluation traces out of best/.
            shutil.copytree(folder, out / "best", dirs_exist_ok=True)
        write(folder / "steps.json", log)
        stats = dict(
            epoch=epoch,
            steps=len(log),
            train_loss=sum(s["loss"] * s["batch_size"] for s in log) / len(demos),
            val_loss=loss,
            grad_norm=mean(s["grad_norm"] for s in log),
            delta=delta,
            **evaluate(p, valid, labels, seed, folder),
            seconds=time.perf_counter() - start,
        )
        history.append(stats)
        write(out / "metrics.json", history)
        stopped = epoch - best_epoch >= patience
        write(
            out / "selection.json",
            dict(best_epoch=best_epoch, val_loss=best_loss, early_stopped=stopped),
        )
        print(stats, "best epoch", best_epoch, flush=True)
        report(out, meta, history, best_epoch, stopped)
        if stopped:
            break
    return out / "best"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/sft-warm-01"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience) < 1:
        parser.error("epochs and patience must be positive")
    if args.out.exists() or args.out.resolve().is_relative_to(ROOT.resolve()):
        parser.error("choose a new directory outside runs/ten-hour")
    data = ROOT / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    tasks, labels = load("train", data)
    ids = [t["task_id"] for t in tasks]
    if (
        manifest["revision"] != REVISION
        or ids != manifest["train"]
        or len(ids) < 250
        or len(set(ids)) != len(ids)
        or set(ids).intersection(manifest["validation"])
    ):
        raise ValueError("unexpected manifest or overlapping task IDs")
    best = warm_start(new_policy(), tasks[:250], labels, **vars(args))
    print("Selected SFT adapter", best, flush=True)


if __name__ == "__main__":
    main()
