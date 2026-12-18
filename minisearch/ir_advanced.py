"""Scale, query replay and hybrid retrieval, before reading labels."""

import hashlib
import json
import time
from pathlib import Path
from statistics import median
import numpy as np

from .ir import corpus, rank, save
from .runtime import Search, words

ROOT = Path("runs/ten-hour")
DATA = ROOT / "data"
clock = time.perf_counter


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    manifest = read(DATA / "manifest.json")

    def items(split, n):
        by = {r["task_id"]: r for r in read(DATA / f"{split}.public.json")}
        return [by[k] for k in manifest[split][:n]]

    tasks = items("validation", 30)
    docs, mapping = corpus(tasks + items("train", 1000))
    return tasks, docs[:10000], {t["task_id"]: mapping[t["task_id"]] for t in tasks}


def embed(out):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tasks, docs, mapping = inputs()
    out.mkdir(parents=True, exist_ok=False)
    save(out / "corpus.json", dict(docs=docs, mapping=mapping))
    name = "Qwen/Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(
        name, local_files_only=True, padding_side="left"
    )
    model = (
        AutoModel.from_pretrained(
            name, local_files_only=True, torch_dtype=torch.float16
        )
        .cuda()
        .eval()
    )

    @torch.inference_mode()
    def encode(text):
        x = tok(
            text, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to("cuda")
        return (
            torch.nn.functional.normalize(
                model(**x, use_cache=False).last_hidden_state[:, -1].float()
            )
            .cpu()
            .numpy()
        )

    start = clock()
    encode(docs[:64])
    print("pilot64", clock() - start, flush=True)
    lens = tok(docs, return_length=True)["length"]
    key = hashlib.sha256(
        json.dumps([docs, model.config._commit_hash, 512, "last-l2-fp16"]).encode()
    ).hexdigest()
    cache = out.parent / (key + ".npy")
    start = clock()
    cached = cache.exists()
    if not cached:
        ids = np.argsort(lens)
        vectors = np.empty((len(docs), 1024), np.float32)
        for i in range(0, len(ids), 32):
            batch = ids[i : i + 32]
            vectors[batch] = encode([docs[j] for j in batch])
            if i % 1024 == 0:
                print(i, clock() - start, flush=True)
        assert np.isfinite(vectors).all()
        np.save(cache, vectors)
    vectors = np.load(cache)
    elapsed = clock() - start
    prefix = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
    orders, times = [], []
    for t in tasks:
        start = clock()
        scores = vectors @ encode([prefix + t["question"]])[0]
        orders.append(np.argsort(-scores, kind="stable")[:20].tolist())
        times.append(clock() - start)
    save(
        out / "dense.json",
        dict(
            orders=orders,
            revision=model.config._commit_hash,
            cache=str(cache),
            cached=cached,
            seconds=elapsed,
            bytes=vectors.nbytes,
            truncated=sum(int(n > 512) for n in lens),
            prefix=prefix,
            median_ms=1000 * median(times),
            peak_mb=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def first(row):
    return next(
        (e["value"] for e in row["events"] if e["action"] == "search" and "hits" in e),
        None,
    )


def bm(out):
    tasks, docs, mapping = inputs()
    assert read(out / "corpus.json") == dict(docs=docs, mapping=mapping)
    qs = {"question": [t["question"] for t in tasks]}
    for key, file in [("sft", "sft-dev.json"), ("evidence", "evidence/final-dev.json")]:
        by = {r["task"]["task_id"]: first(r) for r in read(ROOT / "0.5B" / file)}
        qs[key] = [by[t["task_id"]] for t in tasks]
    rows = []
    for n in (300, 1000, len(docs)):
        start = clock()
        idx = Search(docs[:n]).index
        print(n, clock() - start)
        for mode, queries in qs.items():
            for i, q in enumerate(queries):
                if q is None:
                    continue
                start = clock()
                scores = idx.get_scores(words(q))
                order = rank(scores, range(n))
                ms = (clock() - start) * 1000
                local = mapping[tasks[i]["task_id"]]
                rows.append(
                    dict(
                        n=n,
                        mode=mode,
                        i=i,
                        q=q,
                        B=rank(scores, local),
                        C=order[:20],
                        foreign=next(
                            ((j, d) for j, d in enumerate(order, 1) if d not in local),
                            None,
                        ),
                        ms=ms,
                    )
                )
    save(out / "bm.json", rows)


def fusion(*lists):
    scores = {}
    for order in lists:
        for r, j in enumerate(dict.fromkeys(order), 1):
            scores[j] = scores.get(j, 0) + 1 / (60 + r)
    return sorted(scores, key=lambda j: (-scores[j], j))[:20]


def rerank(out):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True)
        .cuda()
        .eval()
    )
    docs = read(out / "corpus.json")["docs"]
    dense = read(out / "dense.json")["orders"]
    rows = []
    for x in read(out / "bm.json"):
        if x["mode"] != "question" or x["n"] != len(docs):
            continue
        d = dense[x["i"]]
        pool = fusion(x["C"], d)
        start = clock()
        inputs = tok(
            [x["q"]] * len(pool),
            [docs[j] for j in pool],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            logits = model(**inputs).logits[:, 0].cpu().tolist()
        order = [j for _, j in sorted(zip(logits, pool), key=lambda pair: -pair[0])]
        assert sorted(order) == sorted(pool)
        rows.append(
            dict(
                bm=x["C"],
                dense=d,
                rrf=pool,
                cross=order,
                logits=logits,
                ms=(clock() - start) * 1000,
            )
        )
    save(out / "hybrid.json", dict(revision=model.config._commit_hash, rows=rows))


def metric(order, g, k):
    count = len(g.intersection(order[:k]))
    rr = next((1 / j for j, d in enumerate(order[:10], 1) if d in g), 0)
    return [
        int(count > 0),
        count / k,
        count / len(g),
        int(count == len(g)),
        rr,
        count,
        len(order[:k]),
    ]


def report(out):
    tasks, docs, mapping = inputs()
    labels = read(DATA / "validation.private.json")
    gold = [
        {mapping[t["task_id"]][j] for j in labels[t["task_id"]]["support"]}
        for t in tasks
    ]
    bmrows = read(out / "bm.json")
    common = set.intersection(
        *[
            {x["i"] for x in bmrows if x["mode"] == m}
            for m in ("question", "sft", "evidence")
        ]
    )
    result = {}
    for n in (300, 1000, len(docs)):
        for mode in ("question", "sft", "evidence"):
            rows = [
                x
                for x in bmrows
                if x["mode"] == mode and x["n"] == n and x["i"] in common
            ]
            b, c = [[metric(x[key], gold[x["i"]], 2)[-2] for x in rows] for key in "BC"]
            foreign = [x for x in rows if x["foreign"] and x["foreign"][0] <= 2]
            train = sum(any(d >= 300 for d in x["C"][:2]) for x in rows)
            stats = [
                len(rows),
                sum(b),
                sum(c),
                len(foreign),
                train,
                sum(i > j for i, j in zip(b, c)),
                round(median(x["ms"] for x in rows), 3),
            ]
            result[f"{n}-{mode}"] = stats
            print(n, mode, stats)
    hybrid = read(out / "hybrid.json")["rows"]
    assert len(hybrid) == len(gold) == 30
    print("cross ms", median(r["ms"] for r in hybrid))
    for m in ["bm", "dense", "rrf", "cross"]:
        stats = {}
        for k in [1, 2, 5, 10, 20]:
            a = np.array([metric(x[m], g, k) for x, g in zip(hybrid, gold)])
            stats[k] = a.mean(0).tolist()
        result[m] = stats
        print(m, [round(stats[k][2] * 60) for k in stats], np.round(stats[2], 3))
    import collections

    print(
        collections.Counter(
            (j in x["bm"][:2], j in x["dense"][:2])
            for x, g in zip(hybrid, gold)
            for j in g
        )
    )
    for i in [0, 6, 10]:
        print(
            i,
            gold[i],
            [
                (x["q"][:15], x["B"][:2], x["C"][:2])
                for x in bmrows
                if x["i"] == i and x["n"] == 10000
            ],
        )
        print([hybrid[i][m][:3] for m in ["bm", "dense", "rrf", "cross"]])
    save(
        out / "metrics.json",
        dict(
            scale_columns="n, B_hits, C_hits, foreign_questions, train_questions, loss_questions, median_ms",
            mean_columns="hit, precision, recall, full, MRR10, hits, returned",
            results=result,
            gold=[sorted(g) for g in gold],
        ),
    )


if __name__ == "__main__":
    import argparse

    steps = {"embed": embed, "bm": bm, "rerank": rerank, "report": report}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=steps)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    steps[args.step](args.output)
