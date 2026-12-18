"""Prepare a fixed, label-blind sample of HotpotQA distractor."""
import json
import random
from pathlib import Path

REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
ROOT = Path("runs/hotpot") / REVISION


def read_split(split, shards, n):
    import pyarrow.parquet as pq
    import requests
    files = []
    for i in range(shards):
        name = f"{split}-{i:05d}-of-{shards:05d}.parquet"
        path = ROOT / name
        if not path.exists():
            url = f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REVISION}/distractor/{name}"
            tmp = path.with_suffix(".part")
            with requests.get(url, stream=True, timeout=60) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in response.iter_content(1024**2):
                        f.write(chunk)
            pq.ParquetFile(tmp).close()
            tmp.replace(path)
        files.append(pq.ParquetFile(path))
        print(name, files[-1].metadata.num_rows, flush=True)

    indices = random.Random(42).sample(range(sum(f.metadata.num_rows for f in files)), n)
    wanted = set(indices)
    rows = {}
    offset = 0
    for f in files:
        for batch in f.iter_batches(batch_size=1024):
            for i in wanted.intersection(range(offset, offset + len(batch))):
                rows[i] = batch.slice(i-offset, 1).to_pylist()[0]
            offset += len(batch)
    return [rows[i] for i in indices]


def prepare(root=ROOT, train_size=100, dev_size=30):
    root.mkdir(parents=True, exist_ok=True)
    seen = set()
    manifest = {"revision": REVISION, "seed": 42}
    for split, shards, n in [("validation", 1, dev_size), ("train", 2, train_size)]:
        public, private = [], {}
        for row in read_split(split, shards, n):
            uid, ctx, facts = row["id"], row["context"], row["supporting_facts"]
            if uid in seen:
                raise ValueError(uid)
            seen.add(uid)
            docs = [title + ": " + "".join(sentences) for title, sentences in
                    zip(ctx["title"], ctx["sentences"])]
            supports = sorted({ctx["title"].index(title) for title in facts["title"]})
            public.append(dict(task_id=uid, question=row["question"], docs=docs))
            ends = {}
            for title, sid in zip(facts["title"], facts["sent_id"]):
                idx = ctx["title"].index(title)
                sentences = ctx["sentences"][idx]
                end = len(title + ": " + "".join(sentences[:sid+1]).rstrip())
                ends[idx] = max(ends.get(idx, 0), end if sid < len(sentences) else -1)
            private[uid] = dict(answer=row["answer"], support=supports, facts=facts,
                                support_end=ends)
        manifest[split] = list(private)
        for kind, data in [("public", public), ("private", private)]:
            (root / f"{split}.{kind}.json").write_text(json.dumps(data), encoding="utf8")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


def load(split, root=ROOT):
    return tuple(json.loads((root / f"{split}.{kind}.json").read_text(encoding="utf8"))
                 for kind in ("public", "private"))


if __name__ == "__main__":
    prepare()
