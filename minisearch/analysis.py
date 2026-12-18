"""Offline paired summaries. No calls to generate or optimizer.step."""

import csv
import json
import sys
from pathlib import Path

from collections import Counter


def read(p):
    return json.loads(p.read_bytes())


def save(p, x):
    p.write_text(
        json.dumps(x, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf8"
    )


def actions(row):
    searches = [e for e in row["events"] if e["action"] == "search" and "hits" in e]
    queries = [e["value"] for e in searches]
    ids = [h["id"] for e in searches for h in e["hits"]]
    reads = [e["value"] for e in row["events"] if e["action"] == "read" and "hits" in e]
    return dict(
        searches=len(queries),
        reads=len(reads),
        duplicate_queries=len(queries) - len(set(queries)),
        duplicate_docs=len(ids) - len(set(ids)),
        duplicate_reads=len(reads) - len(set(reads)),
        legal=len(queries) + len(reads) + int(row["reason"] == "answer"),
    )


def paired(a, b):
    assert [r["task"]["task_id"] for r in a] == [r["task"]["task_id"] for r in b]
    diff = {}
    for i, (x, y) in enumerate(zip(a, b)):
        change = y["reward"] - x["reward"]
        if change:
            diff[i] = dict(delta=change, old=x["answer"], new=y["answer"])
    return diff


def row_summary(r, label):
    counts = actions(r)
    if "facts" in r:
        facts = r["facts"]
    else:
        shown = {
            h["id"]
            for i, e in enumerate(r["events"])
            if i + 1 < len(r["calls"])
            and r["calls"][i + 1]["stop_reason"] != "overflow"
            for h in e.get("hits", [])
            if 0 < label["support_end"].get(str(h["id"]), -1) <= len(h["text"])
        }
        facts = int(set(label["support"]) <= shown)
    return dict(
        task=r["task"]["task_id"],
        answer=r["answer"],
        reason=r["reason"],
        **counts,
        calls=len(r["calls"]),
        zero=int(counts["searches"] == 0),
        valid=int(r["reason"] == "answer"),
        em=r["reward"],
        f1=r["f1"],
        retrieved=r["recall"],
        opened=r["visible_recall"],
        coverage=r["coverage"],
        facts=facts,
        inputs=r["input_tokens"],
        generated=r["generated"],
        seconds=r["seconds"],
    )


def summarize(out):
    labels = read(Path("runs/ten-hour/data/validation.private.json"))
    config = read(out / "config.json")
    groups = {}
    comparisons = {}
    table = []
    for name in ("h1", "c2", "h2", "h3", "dense2", "dense5", "cost", "conditional"):
        path = (
            out / name / "final-dev.json"
            if name in ("cost", "conditional")
            else out / (name + ".json")
        )
        rows = read(path)
        assert [r["task"]["task_id"] for r in rows] == config["validation"][
            : 10 if name.startswith("dense") else 30
        ]
        summaries = [row_summary(r, labels[r["task"]["task_id"]]) for r in rows]
        table.extend(dict(mode=name, index=i, **s) for i, s in enumerate(summaries))
        counts = {
            key: sum(s[key] for s in summaries)
            for key in summaries[0]
            if key not in ("answer", "task", "reason")
        }
        for key in ("f1", "retrieved", "opened"):
            counts[key] /= len(rows)
        counts.update(
            n=len(rows),
            reasons=dict(Counter(r["reason"] for r in rows)),
            max_error=max(
                (d["max_error"] for r in rows for d in r.get("audit", [])), default=None
            ),
        )
        groups[name] = counts
        if name in ("h1", "dense2", "h2"):
            comparisons[name] = rows
        if name not in ("h1", "dense2"):
            reference = {"dense5": "dense2", "h3": "h2"}.get(name, "h1")
            counts["changes"] = paired(comparisons[reference], rows)
    with (out / "paired.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    save(out / "summary.json", groups)
    save(
        out / "updates.json",
        {
            mode: training_counts(out / mode, config["train"])
            for mode in ("cost", "conditional")
        },
    )


def training_counts(folder, tasks):
    """Distinguish zero variance from excluded groups and verify version history."""
    counts = Counter()
    for i, uid in enumerate(tasks):
        group = read(folder / f"group-{i:03d}.json")
        assert group["version"] == counts["updated"]
        assert len(group["rows"]) == 4
        for j, row in enumerate(group["rows"]):
            assert row["task"]["task_id"] == uid and row["seed"] == 42 + i * 4 + j
        status = (
            "updated"
            if group["stats"]
            else "excluded"
            if group.get("excluded")
            else "equal"
        )
        assert (len(set(group["returns"])) == 1) == (status == "equal")
        counts[status] += 1
        correct = sum(r["reward"] for r in group["rows"])
        category = "wrong" if not correct else "correct" if correct == 4 else "mixed"
        counts[category + "_" + status] += 1
    assert counts["updated"] == read(folder / "result.json")["steps"]
    return counts


def diagnostics(out):
    root = Path("runs/sft-warm-01")
    a, b = [read(root / f"epoch-{i:02d}/greedy.json") for i in (3, 5)]
    result = dict(sft_changes=paired(a, b))
    for i in (3, 5):
        samples = read(root / f"epoch-{i:02d}/samples.json")
        result[f"mixed_{i}"] = sum(
            len({r["reward"] for r in group}) > 1 for group in samples
        )
    from .overnight import reward

    old = Path("runs/ten-hour/0.5B/cost")
    counts = Counter()
    for path in sorted(old.glob("group-*.json")):
        g = read(path)
        rows = g["rows"]
        assert g["returns"] == [reward(r, "cost") for r in rows]
        correct = sum(r["reward"] for r in rows)
        key = "wrong" if not correct else "correct" if correct == 4 else "mixed"
        counts[key] += 1
        for mode in ("cost", "conditional"):
            counts[key + "_" + mode] += int(len({reward(r, mode) for r in rows}) > 1)
        counts[key + "_updates"] += int(bool(g.get("stats")))
    result["old"] = dict(counts)
    save(out / "diagnostics.json", result)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if "offline" in sys.argv:
        diagnostics(path)
    else:
        summarize(path)
