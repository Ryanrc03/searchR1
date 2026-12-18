"""Paired, label-blind BM25 retrieval followed by offline scoring."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .runtime import Search, words


def corpus(tasks):
    ids, mapping = {}, {}
    for task in tasks:
        mapping[task["task_id"]] = [ids.setdefault(doc, len(ids)) for doc in task["docs"]]
    return list(ids), mapping


def rank(scores, candidates):
    return sorted((i for i in candidates if scores[i] > 0), key=lambda i: (-scores[i], i))


def metrics(order, gold):
    count = len(gold.intersection(order[:2]))
    return dict(hit=int(count > 0), recall=count / len(gold), full=int(count == len(gold)))


def search(index, query, ids):
    start = perf_counter()
    scores = dict(zip(ids, map(float, index.index.get_scores(words(query)))))
    order = rank(scores, ids)
    return scores, order, (perf_counter() - start) * 1000


def explain(engine, query):
    idx = engine.index
    return dict(avgdl=idx.avgdl, terms={
        w: dict(df=sum(w in d for d in idx.doc_freqs), idf=idx.idf.get(w, 0))
        for w in words(query)
    })


def retrieve(tasks, out, n):
    docs, mapping = corpus(tasks)
    save(out / "corpus.json", dict(docs=docs, mapping=mapping))
    start = perf_counter()
    shared = Search(docs)
    shared_ms = (perf_counter() - start) * 1000
    rows = []
    for i, task in enumerate(tasks[:n]):
        uid, q = task["task_id"], task["question"]
        ids = mapping[uid]
        unique = list(dict.fromkeys(ids))
        start = perf_counter()
        local = Search([docs[j] for j in unique])
        build_ms = (perf_counter() - start) * 1000
        sa, a, ta = search(local, q, unique)
        sc, c, tc = search(shared, q, range(len(docs)))
        b = rank(sc, unique)
        assert b == [j for j in c if j in unique]
        legacy = [ids[h["id"]] for h in Search(task["docs"])(q)]
        if len(unique) == len(ids):
            assert legacy == sorted((j for j in ids if sa[j] > 0), key=lambda j: -sa[j])[:2]
        rows.append(dict(index=i, task_id=uid, question=q, A=a, B=b, C=c, legacy=legacy,
                         local_ms=ta, shared_ms=tc, build_ms=build_ms,
                         local_scores=sa, shared_scores=sc, local=explain(local, q),
                         shared=explain(shared, q)))
    save(out / "ranking.json", rows)
    return mapping, rows, shared_ms


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, choices=[3, 30], default=30)
    args = parser.parse_args()
    out = args.out
    root = Path("runs/ten-hour/data")
    manifest = json.loads((root / "manifest.json").read_bytes())
    public = json.loads((root / "validation.public.json").read_bytes())
    by_id = {t["task_id"]: t for t in public}
    tasks = [by_id[k] for k in manifest["validation"][:30]]
    assert len({t["task_id"] for t in tasks}) == 30
    out.mkdir(parents=True, exist_ok=False)
    mapping, rows, build = retrieve(tasks, out, args.n)
    labels = json.loads((root / "validation.private.json").read_bytes())
    table = []
    for row in rows:
        uid = row["task_id"]
        ids = mapping[uid]
        support = labels[uid]["support"]
        assert support and all(0 <= j < len(ids) for j in support)
        gold = {ids[j] for j in support}
        result = dict(index=row["index"], task_id=uid, gold=sorted(gold))
        for arm in "ABC":
            order = row[arm]
            result[arm] = order[:2]
            result.update({arm+"_"+k: v for k, v in metrics(order, gold).items()})
        assert result["C_recall"] <= result["B_recall"]
        table.append(result)
    with (out / "paired.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    summary = dict(n=args.n, revision=manifest["revision"], k=2, query="question",
                   raw=sum(map(len, mapping.values())), unique=len(set().union(*mapping.values())),
                   legacy_diffs=[r["index"] for r in rows if r["legacy"] != r["A"][:2]],
                   shared_build_ms=build, local_build_total_ms=sum(r["build_ms"] for r in rows))
    for key in ("local_ms", "shared_ms"):
        summary[key] = median(r[key] for r in rows)
    for arm in "ABC":
        summary[arm] = {k: mean(r[arm+"_"+k] for r in table) for k in ("hit","recall","full")}
    for x,y in ("AB","BC","AC"):
        diff = [r[y+"_recall"] - r[x+"_recall"] for r in table]
        summary[x+y] = dict(up=sum(v>0 for v in diff), same=diff.count(0), down=sum(v<0 for v in diff))
    save(out / "summary.json", summary)
    print(summary)
    for r in table:
        if args.n == 3 or r["A_recall"] != r["B_recall"] or r["B_recall"] != r["C_recall"]:
            print(r["index"],r["gold"],r["A"],r["B"],r["C"])


if __name__ == "__main__":
    main()
