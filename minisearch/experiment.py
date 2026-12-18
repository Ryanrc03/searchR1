"""Paired dev evaluation and independent four-rollout train groups."""
import argparse
import html
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .fixtures import normalize
from .hotpot import REVISION, load
from .policy import HF, MODEL, REV
from .runtime import Episode, PublicTask, Search, parse, run

MODES = ("direct", "rag", "h1", "oracle")
OUT = Path("runs/night2")


def grade(ep, gold):
    if ep.reason.startswith("infra"):
        raise RuntimeError(ep.reason)
    if ep.reason != "answer":
        return 0, 0.
    a, b = normalize(ep.answer), normalize(gold)
    if a == b:
        return 1, 1.
    if {a, b} & {"yes", "no", "noanswer"}:
        return 0, 0.
    common = sum((Counter(a.split()) & Counter(b.split())).values())
    return 0, 2 * common / (len(a.split()) + len(b.split()))


def single(task, policy, hits):
    messages = [
        dict(role="system", content="Answer the question using the evidence when supplied. "
             "Output only <answer>short answer</answer>. No explanation."),
        dict(role="user", content="Where was the author of Frost Road born?"),
        dict(role="assistant", content="<answer>Leeds</answer>"),
        dict(role="user", content="Who wrote Winter Sun?"),
        dict(role="assistant", content="<answer>Tim Fox</answer>")]
    obs = ""
    if hits:
        body = "\n".join(f"[{h['id']}] {html.escape(h['text'])}" for h in hits)
        obs = f"<information>\n{body}\n</information>\n"
    messages.append(dict(role="user", content=obs+task.question))
    call = policy.generate(messages)
    act = parse(call.text)
    ep = Episode(task, [call], [dict(call_id=0, action=act.kind, value=act.value,
                                     hits=hits, observation=obs)])
    if call.stop_reason in ("overflow", "length"):
        ep.reason = call.stop_reason
    elif act.kind == "answer":
        ep.reason, ep.answer = "answer", act.value
    else:
        ep.reason = "invalid"
    return ep


def play(task, policy, search, passages, mode, oracle_ids=()):
    if mode == "h1":
        return run(task, policy, search, "guided")
    hits = []
    if mode == "rag":
        hits = search(task.question)
    elif mode == "oracle":
        hits = [dict(id=i, rank=j, text=passages[i]) for j, i in enumerate(oracle_ids, 1)]
    elif mode != "direct":
        raise ValueError(mode)
    return single(task, policy, hits)


def collect(item, labels, mode, policy, seed, sample):
    import torch
    torch.manual_seed(seed)
    policy.sample = sample
    tok = policy.tok
    task = PublicTask(item["task_id"], item["question"], REVISION)
    start = time.perf_counter()
    passages = [tok.decode(tok.encode(doc, add_special_tokens=False)[:160]) for doc in item["docs"]]
    index = Search(item["docs"])

    def search(query):
        return [dict(hit, text=passages[hit["id"]]) for hit in index(query)]

    ep = play(task, policy, search, passages, mode, labels["support"] if mode == "oracle" else ())
    seconds = time.perf_counter()-start
    reward, f1 = grade(ep, labels["answer"])
    retrieved, visible = set(), set()
    obs_tokens = 0
    for i, e in enumerate(ep.events):
        ids = {h["id"] for h in e.get("hits", [])}
        retrieved.update(ids)
        dest = i+1 if mode == "h1" else i
        if dest < len(ep.calls) and ep.calls[dest].stop_reason != "overflow":
            visible.update(ids)
            obs_tokens += len(tok.encode(e.get("observation", ""), add_special_tokens=False))
    support = set(labels["support"])
    queries = [e["value"] for e in ep.events if mode == "h1" and "hits" in e]
    return dict(mode=mode, seed=seed, sample=sample, seconds=seconds, reward=reward, f1=f1,
                searches=len(queries)+int(mode == "rag"), duplicates=len(queries)-len(set(queries)),
                recall=len(retrieved & support)/len(support), coverage=int(support <= visible),
                visible_recall=len(visible & support)/len(support), observation_tokens=obs_tokens,
                generated=sum(len(c.completion_token_ids) for c in ep.calls),
                input_tokens=sum(len(c.prompt_token_ids) for c in ep.calls),
                **asdict(ep))


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=int, default=30, choices=range(31))
    parser.add_argument("--groups", type=int, default=30, choices=range(31))
    args = parser.parse_args()
    start = time.perf_counter()
    policy = HF()
    for split, count in [("validation", args.dev), ("train", args.groups)]:
        sample = split == "train"
        tasks, labels = load(split)
        folder = OUT / split
        folder.mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(tasks[:count]):
            path = folder / f"{i:02d}.json"
            if path.exists():
                old = json.loads(path.read_text())
                if old["id"] != item["task_id"] or old["revision"] != REV or len(old["rows"]) != 4:
                    raise ValueError(path)
                continue
            torch.cuda.reset_peak_memory_stats()
            rows = [collect(item, labels[item["task_id"]], mode, policy,
                            42 + 4*i+j if sample else 42, sample)
                    for j, mode in enumerate(["h1"]*4 if sample else MODES)]
            group = dict(id=item["task_id"], split=split, index=i, model=MODEL, revision=REV,
                         dataset=REVISION, prompt="guided", temperature=1., top_p=1.,
                         top_k=0 if sample else None, max_passage=160, max_new_tokens=128,
                         peak_mib=torch.cuda.max_memory_allocated()/2**20, rows=rows)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(group, allow_nan=False), encoding="utf8")
            tmp.replace(path)
            print(split, i, [r["reward"] for r in rows], [r["reason"] for r in rows],
                  round(sum(r["seconds"] for r in rows), 2), flush=True)
    print("elapsed", time.perf_counter()-start)


if __name__ == "__main__":
    main()
