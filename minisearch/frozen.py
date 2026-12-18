"""Frozen comparisons. Reconstruct tool events without calling the language model."""

import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .experiment import grade
from .grpo import token_logps
from .hotpot import load, REVISION
from .overnight import ROOT, read
from .runtime import PublicTask, Search, tools_episode, replay_messages
from .study import BEST
from .train import new_policy, write


class Dense:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModel

        base = Path("runs/learn-3d/ir-advanced-01")
        meta = read(base / "dense.json")
        data = read(base / "corpus.json")
        self.docs, self.mapping = data["docs"], data["mapping"]
        self.vectors = np.load(meta["cache"], mmap_mode="r")
        self.prefix = meta["prefix"]
        name = "Qwen/Qwen3-Embedding-0.6B"
        opts = dict(revision=meta["revision"], local_files_only=True)
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left", **opts)
        self.enc = (
            AutoModel.from_pretrained(name, **opts, torch_dtype=torch.float16)
            .cuda()
            .eval()
        )

    @torch.inference_mode()
    def search(self, q, k):
        x = self.tok(
            [self.prefix + q], return_tensors="pt", truncation=True, max_length=512
        ).to("cuda")
        h = self.enc(**x, use_cache=False).last_hidden_state[:, -1].float()
        scores = self.vectors @ torch.nn.functional.normalize(h)[0].cpu().numpy()
        return [
            dict(id=int(j), rank=i + 1)
            for i, j in enumerate(np.argsort(-scores, kind="stable")[:k])
        ]


def audit(policy, ep, mode, read_limit):
    # Rebuild every call separately. Only generated tokens are prediction targets.
    details = []
    for i, c in enumerate(ep.calls):
        messages = replay_messages(ep.task, mode, ep.events[:i], ep.calls[:i], read_limit)
        ids = policy.tok.apply_chat_template(messages, add_generation_prompt=True)
        assert ids == c.prompt_token_ids
        n = len(c.completion_token_ids)
        assert n == len(c.old_logprobs) == len(c.loss_mask)
        if not n:
            continue
        with torch.no_grad():
            lp = token_logps(policy.model, asdict(c))
            err = (lp - lp.new_tensor(c.old_logprobs)).abs().max().item()
        details.append(
            dict(
                call=i,
                prompt=len(ids),
                first_logit=len(ids) - 1,
                active=sum(c.loss_mask),
                max_error=err,
                first_old=c.old_logprobs[0],
                first_new=lp[0].item(),
            )
        )
    return details


def trial(policy, item, label, mode, dense=None, k=2):
    task = PublicTask(item["task_id"], item["question"], REVISION)
    docs = dense.docs if dense else item["docs"]
    search = (lambda q: dense.search(q, k)) if dense else Search(docs)
    limit = 2 if dense else 3
    start = time.perf_counter()
    ep = tools_episode(task, policy, policy.tok, docs, search, mode, read_limit=limit)
    seconds = time.perf_counter() - start
    log = audit(policy, ep, mode, limit)

    # Replay using saved calls and document IDs; observations are rebuilt from docs.
    class Replay:
        def __init__(self):
            self.calls = iter(ep.calls)

        def generate(self, messages):
            return next(self.calls)

    saved = iter(
        e["hits"] for e in ep.events if e["action"] == "search" and "hits" in e
    )
    copy = tools_episode(
        task, Replay(), policy.tok, docs, lambda q: next(saved), mode, read_limit=limit
    )
    assert copy == ep
    reward, f1 = grade(ep, label["answer"])
    mapping = dense.mapping[task.task_id] if dense else range(len(docs))
    gold = {mapping[j] for j in label["support"]}
    ends = {mapping[int(j)]: v for j, v in label["support_end"].items()}
    seen, opened, facts = set(), set(), set()
    for i, e in enumerate(ep.events):
        for h in e.get("hits", []):
            j = h["id"]
            seen.add(j)
            if i + 1 >= len(ep.calls) or ep.calls[i + 1].stop_reason == "overflow":
                continue
            if mode == "c2" or e["action"] == "read":
                opened.add(j)
            if 0 < ends.get(j, -1) <= len(h["text"]) and docs[j].startswith(
                h["text"][: ends[j]]
            ):
                facts.add(j)
    generated = sum(len(c.completion_token_ids) for c in ep.calls)
    assert generated <= 512 and all(e.get("tool_left", 0) >= 0 for e in ep.events)
    return dict(
        **asdict(ep),
        mode=mode,
        k=k,
        seconds=seconds,
        reward=reward,
        f1=f1,
        generated=generated,
        input_tokens=sum(len(c.prompt_token_ids) for c in ep.calls),
        recall=len(seen & gold) / len(gold),
        visible_recall=len(opened & gold) / len(gold),
        coverage=int(gold <= opened),
        facts=int(gold <= facts),
        audit=log,
    )


def main(out):
    dev, labels = load("validation", ROOT / "data")
    assert [t["task_id"] for t in dev[:30]] == read(out / "config.json")["validation"]
    model = new_policy(BEST)
    dense = None
    for name in ("c2", "h2", "h3", "dense2", "dense5"):
        n = 10 if name.startswith("dense") else 30
        if n == 10 and dense is None:
            dense = Dense()
        mode = name if n == 30 else "h2"
        path = out / (name + ".json")
        rows = read(path) if path.exists() else []
        for i in range(len(rows), n):
            item = dev[i]
            row = trial(
                model,
                item,
                labels[item["task_id"]],
                mode,
                dense,
                5 if name == "dense5" else 2,
            )
            rows.append(row)
            write(path, rows)
            if i in (2, n - 1):
                print(
                    name,
                    len(rows),
                    sum(r["reward"] for r in rows),
                    sum(r["seconds"] for r in rows),
                    torch.cuda.max_memory_allocated() / 2**20,
                    flush=True,
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
