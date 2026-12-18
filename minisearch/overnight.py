"""Bounded HotpotQA study. One GPU, sequential on-policy updates."""
import json
import time
import traceback
from pathlib import Path
from statistics import mean

import torch
from .train import new_policy, warm_start, write
from .grpo import update
from .experiment import collect
from .hotpot import load
from .policy import MODEL, REV

ROOT = Path("runs/ten-hour")
BIG = ("Qwen/Qwen2.5-1.5B-Instruct","989aa7980e4cf806f80c7fef2b1adb7bc71aa306")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def evaluate(p, path, dev, labels):
    rows = [collect(t,labels[t["task_id"]],"h1",p,42,False) for t in dev]
    write(path,rows)
    return dict(correct=sum(r["reward"] for r in rows),
                f1=mean(r["f1"] for r in rows),
                valid=sum(r["reason"]=="answer" for r in rows),
                coverage=sum(r["coverage"] for r in rows),
                searches=sum(r["searches"] for r in rows),
                duplicates=sum(r["duplicates"] for r in rows),
                tokens=sum(r["generated"] for r in rows))


def reward(row, mode):
    if mode == "conditional":
        return row["reward"] * (1 - .02*row["searches"])
    if mode == "cost":
        return row["reward"] - .02*row["searches"]
    if mode == "evidence":
        return row["reward"] + .1*row["visible_recall"]
    return row["reward"]


def run_arm(size, mode, deadline, *, adapter=None, study=None, groups=750):
    start = time.time()
    if (study is None) != (adapter is None):
        raise ValueError("provide both adapter and study")
    base = ROOT/size if study is None else study
    base.mkdir(exist_ok=True)
    out = base/mode
    out.mkdir(exist_ok=True)
    train, gold = load("train",ROOT/"data")
    dev, labels = load("validation",ROOT/"data")
    assert len(train)==1000 and len(dev)==100 and not set(gold).intersection(labels)
    model, rev = BIG if size=="1.5B" else (MODEL,REV)
    torch.cuda.reset_peak_memory_stats()
    if study is not None:
        dev = dev[:30]
        train = train[:250+groups]
    elif not (base/"ready.json").exists():
        p = new_policy(None,model,rev)
        baseline = evaluate(p,base/"base-dev.json",dev,labels)
        print(size,"base",baseline,flush=True)
        warm_start(p,train[:250],gold,base)
        p.model.save_pretrained(str(base/"sft"),save_embedding_layers=False)
        del p
        p = new_policy(base/"sft",model,rev,True)
        sft = evaluate(p,base/"sft-dev.json",dev,labels)
        write(base/"ready.json",dict(base=baseline,sft=sft,model=model,revision=rev))
        print(size,"sft",sft,flush=True)
        del p
    state = out/"state.pt"
    prev = torch.load(state,weights_only=True,map_location="cpu") if state.exists() else None
    steps = prev["steps"] if prev else 0
    first = prev["next"] if prev else 0
    start_adapter = adapter or base/"sft"
    p = new_policy(out/f"step-{steps}" if steps else start_adapter,model,rev,True)
    opt = torch.optim.AdamW([x for x in p.model.parameters() if x.requires_grad],
                             lr=5e-6,weight_decay=0.)
    if prev:
        opt.load_state_dict(prev["optimizer"])
    for i,t in enumerate(train[250:],start=0):
        if i<first:
            continue
        if time.time()>=deadline:
            break
        rows = [collect(t,gold[t["task_id"]],"h1",p,42+i*4+j,True) for j in range(4)]
        shaped = [dict(r,reward=reward(r,mode)) for r in rows]
        record = dict(index=i,version=steps,rows=rows,returns=[r["reward"] for r in shaped])
        path = out/f"group-{i:03d}.json"
        if path.exists():
            old = read(path)
            if old["version"] != steps or any(
                a["calls"] != b["calls"] or a["events"] != b["events"]
                for a,b in zip(old["rows"],rows)
            ):
                raise RuntimeError(f"nonidentical replay: {path}")
            record["replay_verified"] = True
        write(path,record)
        try:
            stats = update(p.model,opt,shaped)
        except ValueError as exc:
            if not str(exc).startswith("behavior mismatch "):
                raise
            # No step was taken. Keep the group for accounting and discard gradients.
            opt.zero_grad(set_to_none=True)
            stats = None
            record["excluded"] = str(exc)
            print("rejected",size,mode,i,str(exc),flush=True)
        if stats:
            steps+=1
            p.model.save_pretrained(str(out/f"step-{steps}"),save_embedding_layers=False)
        if stats or study is not None:
            tmp = state.with_suffix(".tmp")
            torch.save(dict(steps=steps,next=i+1,seed=42+(i+1)*4,optimizer=opt.state_dict()),tmp)
            tmp.replace(state)
        record.update(stats=stats,elapsed=time.time()-start)
        write(path,record)
        if stats or i%10==0:
            print(size,mode,i,steps,record["returns"],round(time.time()-start),flush=True)
        if i>=29 and not steps:
            break
    del p,opt
    torch.cuda.empty_cache()
    if steps or study is not None:
        p = new_policy(out/f"step-{steps}" if steps else start_adapter,model,rev)
        metrics = evaluate(p,out/"final-dev.json",dev,labels)
    else:
        metrics = read(base/"ready.json")["sft"]
    result = dict(steps=steps,dev=metrics,seconds=time.time()-start,
                  peak=torch.cuda.max_memory_allocated()/2**20)
    write(out/"result.json",result)
    print(size,mode,result,flush=True)


def main():
    budget = ROOT/"start.json"
    if not budget.exists():
        write(budget,dict(start=time.time()))
    deadline = read(budget)["start"]+8.75*3600
    for size,mode in [("0.5B","em"),("0.5B","cost"),("0.5B","evidence"),("1.5B","em")]:
        out = ROOT/size/mode
        if (out/"result.json").exists() or time.time()>deadline-900:
            continue
        try:
            run_arm(size,mode,deadline)
        except Exception:
            error = traceback.format_exc()
            print(error,flush=True)
            (out/"error.txt").write_text(error,encoding="utf8")
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
