import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .fixtures import DOCS, TASKS, LABELS, score, script
from .runtime import run, Search
from .policy import HF, Scripted, MODEL, REV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["scripted", "hf", "sample"], default="scripted")
    parser.add_argument("--task", choices=[t.task_id for t in TASKS])
    parser.add_argument("--adapter", type=Path, help="Local LoRA checkpoint for hf or sample")
    parser.add_argument("--prompt", choices=["original", "guided"], default="guided")
    args = parser.parse_args()
    if args.adapter and args.policy == "scripted":
        parser.error("--adapter requires --policy hf or sample")
    started = time.perf_counter()
    search = Search(DOCS)
    model = None
    if args.policy != "scripted":
        import torch
        model = HF(args.policy == "sample")
        if args.adapter:
            from peft import PeftModel
            model.model = PeftModel.from_pretrained(model.model, str(args.adapter)).eval()
    path = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + args.policy)
    path.mkdir(parents=True)
    print(path, flush=True)
    with (path / "episodes.jsonl").open("w", encoding="utf8") as f:
        for i, task in enumerate(TASKS):
            if args.task and args.task != task.task_id:
                continue
            start = time.perf_counter()
            ep = run(task, model or Scripted(script(i)), search, args.prompt)
            reward = score(ep, LABELS[task.task_id])
            row = dict(schema=1, run_id=path.name, policy=args.policy, seed=42, prompt=args.prompt,
                       adapter=str(args.adapter.resolve()) if args.adapter else None,
                       harness="H1/C0", max_searches=3, retrieval_k=2,
                       decoding=("sample" if args.policy == "sample" else "greedy") if model else None,
                       sampling_config=dict(temperature=1.0, top_p=1.0, top_k=0)
                       if args.policy == "sample" else None,
                       model=MODEL if model else None, revision=REV if model else None,
                       seconds=time.perf_counter()-start, reward=reward, **asdict(ep))
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(task.task_id, ep.reason, reward, ascii([c.text for c in ep.calls]), flush=True)
    print("seconds", round(time.perf_counter()-started, 2))
    if model:
        print("peak allocated MiB", torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    main()
