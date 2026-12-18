"""Pair fresh H1 evaluations with the fixed night-2 baseline by task ID."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .experiment import OUT
from .hotpot import load


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def summarize(rows):
    return dict(
        n=len(rows),
        correct=sum(r["reward"] for r in rows),
        answers=sum(r["reason"] == "answer" for r in rows),
        f1=mean(r["f1"] for r in rows),
        searches=mean(r["searches"] for r in rows),
        both=sum(r["coverage"] for r in rows),
        duplicate=sum(r["duplicates"] for r in rows),
        generated=sum(r["generated"] for r in rows),
        first_invalid=sum(r["events"][0]["action"] == "invalid" for r in rows),
    )


def report(folder):
    meta = read(folder / "meta.json")
    dev, labels = load("validation")
    methods = {
        "base": [
            read(OUT / "validation" / f"{i:02d}.json")["rows"][2]
            for i in range(len(dev))
        ]
    }
    for name in ("sft", "final"):
        path = folder / f"{name}-dev.json"
        if path.exists():
            methods[name] = read(path)
    ids = [t["task_id"] for t in dev]
    previous = None
    for name, rows in methods.items():
        if [r["task"]["task_id"] for r in rows] != ids or any(
            r["mode"] != "h1" or r["sample"] for r in rows
        ):
            raise ValueError("unpaired dev data")
        print(name, summarize(rows))
        if previous:
            for sign in [1, -1]:
                print(
                    "gains" if sign == 1 else "losses",
                    [
                        i
                        for i, (a, b) in enumerate(zip(previous, rows))
                        if b["reward"] - a["reward"] == sign
                    ],
                )
            print(
                "changed answers",
                sum(a["answer"] != b["answer"] for a, b in zip(previous, rows)),
            )
        previous = rows
    with (folder / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        fields = ["reward", "answer", "reason", "searches", "coverage"]
        writer.writerow(
            ["index", "question", "gold"]
            + [name + "_" + k for name in methods for k in fields]
        )
        for i, t in enumerate(dev):
            writer.writerow(
                [i, t["question"], labels[ids[i]]["answer"]]
                + [rows[i][k] for rows in methods.values() for k in fields]
            )
    groups = [read(p) for p in sorted(folder.glob("group-*.json"))]
    steps = 0
    for i, g in enumerate(groups):
        if g["version"] != steps or g["index"] != i or len(g["rows"]) != 4:
            raise ValueError("stale or missing group")
        if bool(g["stats"]) != (len(set(g["rewards"])) == 2):
            raise ValueError("unexpected update")
        steps += int(bool(g["stats"]))
    if steps != meta["steps"] or len(groups) != meta["groups"] and steps != 20:
        raise ValueError("incomplete run")
    print("online", summarize([r for g in groups for r in g["rows"]]))
    print("updates", [(g["index"], g["rewards"]) for g in groups if g["stats"]])
    if steps:
        for k in ["max_error", "ratio", "grad_norm", "delta", "clip_fraction"]:
            vals = [g["stats"][k] for g in groups if g["stats"]]
            print(k, min(vals), max(vals))
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
