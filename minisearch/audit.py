"""Verify all paired runs and export per-episode metrics."""
import csv
import json
import argparse
from collections import Counter
from statistics import mean

from .experiment import OUT, MODES, play, grade
from .fixtures import normalize
from .hotpot import load, REVISION
from .inspect_trace import Replay, check
from .policy import HF, MODEL, REV
from .runtime import Search, PublicTask


def audit(split, tok, model):
    tasks, labels = load(split)
    result = []
    for i, item in enumerate(tasks[:30]):
        group = json.loads((OUT / split / f"{i:02d}.json").read_text(encoding="utf8"))
        uid = item["task_id"]
        label = labels[uid]
        sample = split == "train"
        check(group["id"] == uid and group["revision"] == REV, "wrong group")
        check([r["mode"] for r in group["rows"]] == (["h1"]*4 if sample else list(MODES)),
              "missing mode")
        task = PublicTask(uid, item["question"], REVISION)
        docs = item["docs"]
        passages = [tok.decode(tok.encode(d, add_special_tokens=False)[:160]) for d in docs]
        index = Search(docs)

        def search(query):
            return [dict(hit, text=passages[hit["id"]]) for hit in index(query)]

        for j, row in enumerate(group["rows"]):
            check(row["seed"] == (42+4*i+j if sample else 42), "unexpected seed")
            replay = Replay(row, tok, model if sample else None)
            ep = play(task, replay, search, passages, row["mode"],
                      label["support"] if row["mode"] == "oracle" else ())
            check(ep.events == row["events"] and replay.count == row["generated"], "events")
            check((ep.reason, ep.answer) == (row["reason"], row["answer"]), "answer")
            check(grade(ep, label["answer"]) == (row["reward"], row["f1"]), "grade")
            sets = [{h["id"] for h in e["hits"]} for e in ep.events if "hits" in e]
            bare = ep.calls[-1].text.removesuffix("<|im_end|>")
            result.append(dict(index=i, id=uid, question=task.question, gold=label["answer"],
                               bare_match=int(ep.reason == "invalid" and
                                              normalize(bare) == normalize(label["answer"])),
                               same_second=int(len(sets)>1 and sets[0] == sets[1]),
                               new_second=int(len(sets)>1 and bool(sets[1]-sets[0])),
                               peak_mib=group["peak_mib"], calls=len(ep.calls),
                               valid=sum(e["action"] != "invalid" for e in ep.events),
                               full_facts=int(row["coverage"] and all(
                                   0 < end <= len(passages[int(k)])
                                   for k, end in label["support_end"].items())),
                               lp_error=replay.max_error if sample and model else "",
                               **{k: v for k, v in row.items() if k not in ("calls","events","task")}))
    return result


def summarize(rows):
    print(len(rows), "episodes", sum(r["reward"] for r in rows), "correct",
          Counter(r["reason"] for r in rows))
    print("valid/calls", sum(r["valid"] for r in rows), sum(r["calls"] for r in rows),
          "peak", max(r["peak_mib"] for r in rows))
    for key in ["f1", "recall", "visible_recall", "coverage", "full_facts",
                "searches", "duplicates", "generated", "input_tokens", "observation_tokens", "seconds"]:
        print(key, round(mean(r[key] for r in rows), 4), end="  ")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = HF().model if args.score else None
    for split in ["validation", "train"]:
        rows = audit(split, tok, model)
        with (OUT / f"{split}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        if split == "validation":
            for mode in MODES:
                print(mode)
                summarize([r for r in rows if r["mode"] == mode])
        else:
            summarize(rows)
            print("successes per group", Counter(sum(r["reward"] for r in rows[i:i+4])
                                                 for i in range(0, len(rows), 4)))
            if model:
                err = max(r["lp_error"] for r in rows)
                print("max logprob error", err)
                check(err < 0.1, "FP16 smoke tolerance exceeded")
