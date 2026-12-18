"""Local SFT warm start and on-policy H1 GRPO training."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from .experiment import collect
from .grpo import terms, token_logps, update
from .hotpot import load, REVISION
from .policy import HF, MODEL, REV
from .runtime import ModelCall, PublicTask, Search, run, words

SFT_BATCH_SIZE = 8
SFT_LR = 1e-4


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1), encoding="utf8")
    tmp.replace(path)


def new_policy(adapter=None, model_id=MODEL, revision=REV, trainable=False):
    p = HF(model_id=model_id, revision=revision)
    if adapter:
        p.model = PeftModel.from_pretrained(p.model, str(adapter), is_trainable=trainable).eval()
    else:
        cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
            revision=revision,
        )
        p.model = get_peft_model(p.model, cfg).eval()
        for x in p.model.parameters():
            if x.requires_grad:
                x.data = x.data.float()
    return p


def checkpoint(policy, path, probe):
    policy.model.save_pretrained(str(path), save_embedding_layers=False)
    other = new_policy(path)
    ids = torch.tensor([probe], device="cuda")
    with torch.inference_mode():

        def last(p):
            return p.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits

        a, b = last(policy), last(other)
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-5)
        return (a - b).abs().max().item()


class Teacher:
    def __init__(self, tok, actions):
        self.tok = tok
        self.actions = iter(actions)

    def generate(self, messages):
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True)
        text = next(self.actions)
        y = self.tok.encode(text, add_special_tokens=False)
        if len(ids) + 128 > 2048 or len(y) > 128:
            return ModelCall("", "overflow", ids)
        return ModelCall(text, "demo", ids, y, [], [True] * len(y))


def demonstrate(item, label, tok):
    # Privileged train-only titles. Prefer a title that appears in the question.
    q = set(words(item["question"]))
    titles = list(dict.fromkeys(label["facts"]["title"]))
    titles.sort(key=lambda t: -len(q.intersection(words(t))))
    docs = item["docs"]
    index = Search(docs)

    def search(query):
        hits = index(query)
        for h in hits:
            h["text"] = tok.decode(
                tok.encode(h["text"], add_special_tokens=False)[:160]
            )
        return hits

    queries, seen = [], {}
    for title in titles:
        if set(label["support"]) <= seen.keys():
            break
        queries.append(f"<search>{title}</search>")
        seen.update({h["id"]: h["text"] for h in search(title)})
    if not all(
        0 < end <= len(seen.get(int(i), "")) for i, end in label["support_end"].items()
    ):
        return None
    teacher = Teacher(tok, queries + [f"<answer>{label['answer']}</answer>"])
    ep = run(PublicTask(item["task_id"], item["question"], REVISION), teacher, search)
    if ep.reason == "answer" and ep.answer == label["answer"]:
        return asdict(ep)


def make_demos(p, tasks, labels):
    demos = [demonstrate(t, labels[t["task_id"]], p.tok) for t in tasks]
    demos = [d for d in demos if d]
    if not demos:
        raise RuntimeError("no demos")
    return demos


@torch.no_grad()
def validation_loss(model, demos):
    # Same action mask and per-episode weighting as update(..., sft=True).
    total = 0.0
    for call, weight, _ in terms(demos):
        lp = token_logps(model, call)
        total -= lp[call["loss_mask"]].sum().item() * weight
    return total


def sft_optimizer(p):
    return torch.optim.AdamW(
        [x for x in p.model.parameters() if x.requires_grad], lr=SFT_LR, weight_decay=0.0
    )


def train_epoch(p, opt, demos):
    log = []
    for start in range(0, len(demos), SFT_BATCH_SIZE):
        batch = demos[start : start + SFT_BATCH_SIZE]
        stats = update(p.model, opt, batch, sft=True)
        log.append(dict(stats, batch_size=len(batch)))
        print("SFT", start, len(demos), stats, flush=True)
    return log


def warm_start(p, tasks, labels, out):
    """Reproduce the original single pass in the combined RL experiments."""
    demos = make_demos(p, tasks, labels)
    write(out / "demos.json", demos)
    log = train_epoch(p, sft_optimizer(p), demos)
    write(out / "sft.json", log)
    return demos[0]["calls"][0]["prompt_token_ids"]


def evaluate(p, out, name):
    tasks, labels = load("validation")
    rows = [collect(t, labels[t["task_id"]], "h1", p, 42, False) for t in tasks]
    write(out / f"{name}-dev.json", rows)
    print(
        name,
        "correct",
        sum(r["reward"] for r in rows),
        "answers",
        sum(r["reason"] == "answer" for r in rows),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-sft", action="store_true")
    parser.add_argument("--groups", type=int, choices=range(1, 31), default=30)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    tasks, labels = load("train")
    dev, _ = load("validation")
    assert not {t["task_id"] for t in tasks} & {t["task_id"] for t in dev}
    p = new_policy()
    params = [x for x in p.model.parameters() if x.requires_grad]
    meta = dict(
        model=MODEL,
        revision=REV,
        dataset=REVISION,
        seed=42,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        trainable=sum(x.numel() for x in params),
        sft=not args.no_sft,
        groups=args.groups,
        lr=5e-6,
        clip=0.2,
        beta=0,
        sample=dict(temperature=1.0, top_k=0, top_p=1.0),
        prompt="guided",
    )
    write(out / "meta.json", meta)
    if not args.no_sft:
        probe = warm_start(p, tasks[30:], labels, out)
        meta["sft_reload"] = checkpoint(p, out / "sft", probe)
        evaluate(p, out, "sft")
    opt = torch.optim.AdamW(params, lr=5e-6, weight_decay=0.0)
    steps = 0
    for i, t in enumerate(tasks[: args.groups]):
        rows = [
            collect(t, labels[t["task_id"]], "h1", p, 42 + 4 * i + j, True)
            for j in range(4)
        ]
        group = dict(
            index=i, version=steps, rows=rows, rewards=[r["reward"] for r in rows]
        )
        path = out / f"group-{i:02d}.json"
        write(path, group)
        stats = update(p.model, opt, rows)
        if stats:
            steps += 1
            probe = rows[0]["calls"][0]["prompt_token_ids"]
            if steps == 1:
                meta["first_reload"] = checkpoint(p, out / "first", probe)
            p.model.save_pretrained(str(out / "latest"), save_embedding_layers=False)
        group.update(stats=stats, elapsed=time.perf_counter() - start)
        write(path, group)
        print("group", i, group["rewards"], "step", steps, stats or "skip", flush=True)
        if steps >= 20:
            break
    if steps:
        meta["final_reload"] = checkpoint(p, out / "final", probe)
        evaluate(p, out, "final")
    meta.update(
        steps=steps,
        seconds=time.perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write(out / "meta.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
