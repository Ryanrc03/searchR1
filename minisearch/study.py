"""Run the two short online arms, deliberately restarting after the pilot."""

import time
from pathlib import Path
import sys
import torch
from .overnight import run_arm, ROOT, read
from .train import new_policy, write
from .hotpot import load
from .experiment import collect
from .policy import MODEL, REV
from .grpo import token_logps

BEST = Path("runs/sft-warm-01/best")


def study(out):
    start = time.time()
    out.mkdir(parents=True)
    dev, labels = load("validation", ROOT / "data")
    manifest = read(ROOT / "data" / "manifest.json")
    for split in ("validation", "train"):
        assert [t["task_id"] for t in load(split, ROOT / "data")[0]] == manifest[split]
    write(
        out / "config.json",
        dict(
            model=MODEL,
            revision=REV,
            start=start,
            adapter=str(BEST),
            seed=42,
            train=manifest["train"][250:280],
            validation=manifest["validation"][:30],
        ),
    )
    p = new_policy(BEST)
    rows = []
    for i, t in enumerate(dev[:30]):
        rows.append(collect(t, labels[t["task_id"]], "h1", p, 42, False))
        if i == 2:
            print("pilot", sum(r["seconds"] for r in rows), flush=True)
            write(out / "pilot.json", rows)
    write(out / "h1.json", rows)
    del p
    for count in (2, 30):
        for mode in ("cost", "conditional"):
            d = out / mode
            run_arm(
                "0.5B", mode, start + 9 * 3600, adapter=BEST, study=out, groups=count
            )
            state = torch.load(d / "state.pt", weights_only=True, map_location="cpu")
            assert state["next"] == count and state["seed"] == 42 + 4 * count
            steps = state["steps"]
            if steps:
                assert all(
                    int(s["step"]) == steps
                    for s in state["optimizer"]["state"].values()
                )
            if count == 2:
                (d / "result.json").rename(d / "pilot-result.json")
                (d / "final-dev.json").rename(d / "pilot-dev.json")
                (d / "pilot.pt").write_bytes((d / "state.pt").read_bytes())
            else:
                groups = [read(d / f"group-{j:03}.json") for j in range(count)]
                first = next((g for g in groups if g["stats"]), None)
                if first:
                    p = new_policy(d / "step-1")
                    with torch.no_grad():
                        lp = token_logps(p.model, first["rows"][0]["calls"][0])
                    assert torch.isfinite(lp).all()
                    del p
                write(
                    d / "audit.json",
                    dict(
                        steps=steps,
                        next=state["next"],
                        seed=state["seed"],
                        first=first["index"] if first else None,
                        seconds=time.time() - start,
                    ),
                )


if __name__ == "__main__":
    study(Path(sys.argv[1]))
