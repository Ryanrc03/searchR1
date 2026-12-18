# MiniSearchHarness — PLAN.md (v2)

**Date:** 2026-12-15  
**Replaces:** MiniSearch-R1 implementation plan  
**Goal:** learn Agent Harness Engineering and Agentic RL deeply in one runnable search project, using a single RTX 3060 (12 GB VRAM). Build the runtime and learning loop ourselves; use existing frameworks as references, not as black boxes. Search-R1 is the first experimental baseline, not the entire project.

## 0. Project charter / instructions for Codex

Build a small, readable, testable repository incrementally. The deliverable is an independently runnable search agent, a harness-independent trace-to-training interface, and a reproducible model/harness optimization loop. Do not implement a general-purpose distributed RL platform or a production search engine. Do not fabricate benchmark results or mark unexecuted tests as passed. Start with Phase 0–1 only; proceed to subsequent phases after their acceptance gates. Keep working commands, configs and measured results in README.md and a dated experiment log. Prefer typed Python dataclasses/protocols, small pure functions, pytest, JSONL and PyTorch over framework abstractions. Keep this plan under version control as PLAN.md.

Research questions:
1. Can a 0.5B/0.6B policy learn multi-turn query decomposition and search with verifiable rewards?
2. How do tool granularity, context management and explicit evidence state change learning efficiency at fixed model size?
3. How can a real agent runtime emit faithful RL training data even when its prompt is rebuilt between calls?
4. Under matched rollout/compute budgets, do model updates, harness changes, or both improve answer accuracy and search efficiency?
5. Can failure-driven, validated harness configuration changes improve a frozen policy without retraining it?

Non-goals for v1: live web search, full Wikipedia, multi-agent orchestration, distributed/asynchronous training, arbitrary code execution, external LLM judges, autonomous source-code rewriting, or claims of novel algorithms without literature review.

## 1. Reading map and design choices

| Reference | What to learn / implement |
|---|---|
| [Search-R1 paper](https://arxiv.org/abs/2503.09516), [code](https://github.com/PeterGriffinJin/Search-R1) | Search-action protocol, interleaved rollout, observation masking, answer reward; implement H1. |
| [Agent Lightning v1.0](https://www.microsoft.com/en-us/research/publication/agent-lightning-v1-0-towards-harnessed-agentic-rl/), [repo](https://github.com/microsoft/agent-lightning), [trainer docs](https://microsoft.github.io/agent-lightning/1.0.0/4-trainer-configuration/) | Runtime/trainer boundary, per-call traces, rollout-level advantages and normalization. Implement a minimal synchronous local analogue; not a full reproduction. |
| [Harness-1](https://arxiv.org/abs/2606.02373) | Externalize state and manage evidence; inspiration for H3, not a reproduction of its 20B agent. |
| [Harness-G](https://arxiv.org/abs/2607.27652) | Structured action space and retrieval-equivalent behavior; optional graph-based actions only after H1–H3. |
| [FineEnvs multi-harness RL](https://fineenvs-multi-harness-rl.hf.space/) | Train across distinct harnesses; compare transfer, not claim this concept is new. |
| [EviBack](https://arxiv.org/abs/2607.23955) | Sparse reward mitigation; optional later evidence-constrained teacher experiments. |
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | Supporting facts and multi-hop QA evaluation. |

Stack: Python on WSL2/Linux, PyTorch, Transformers, PEFT, datasets, rank-bm25, pytest, TensorBoard optional. CPU BM25, local HF model inference and synchronous training on the same GPU. Start with Qwen/Qwen2.5-0.5B-Instruct; compare Qwen/Qwen3-0.6B (explicit non-thinking mode) and Qwen/Qwen2.5-1.5B-Instruct if necessary. Pin actual working dependencies and model/data revisions after smoke tests. No paid API required. No claim that any configuration below already fits or trains on 12 GB.

## 2. System design: one harness, two optimization loops

```text
                      Experiment Manager
             configs / evaluation / diagnosis / gates
                   |                         |
             model optimization         harness optimization
             SFT / GRPO / curriculum    context / tools / budgets
                   |                         |
                   +----------+--------------+
                              v
 Task -> Agent Runtime -> ContextBuilder -> PolicyClient.generate()
               ^                               |
               |                         ModelCall trace
               |                               v
               +-- State update <- ToolRegistry <- ActionParser
                         |              |
                    EvidenceStore    SearchEnvironment (BM25)
                         |
                     Episode result -> Verifier (gold isolated)
                                         |
                      TraceStore -> RolloutCollector -> GRPO Trainer
                                                             |
                                                       new policy version
```

Boundaries: the harness runs with a scripted, HF, or future remote policy; the trainer consumes generic episodes/model-call records and does not import SearchEnvironment internals. The exact harness used for evaluation can also be used for rollout. The runtime never receives answer labels or supporting-fact labels. The grader and trainer receive those only through a separate evaluator-side task record.

### 2.1 Contracts (conceptual signatures; implement and test)

```python
class PolicyClient(Protocol):
    def generate(self, request: ModelRequest) -> ModelResponse: ...

class Environment(Protocol):
    def reset(self, task: PublicTask) -> AgentState: ...
    def step(self, state: AgentState, action: Action) -> StepResult: ...

class ContextBuilder(Protocol):
    def build(self, state: AgentState) -> ModelRequest: ...

class Harness(Protocol):
    def run(self, task: PublicTask, policy: PolicyClient, config: HarnessConfig) -> Episode: ...

class Verifier(Protocol):
    def score(self, episode: Episode, private_labels: Labels) -> RewardResult: ...
```

- PublicTask: task_id, question, corpus_ref only. Labels: accepted answers and support paragraph/sentence IDs; separate storage/access path.
- AgentState: turn, question, current status, query history, retrieved IDs, evidence store, observations, remaining budgets, final answer. Reset per episode; no cross-task leakage.
- Action: typed search/read/save_evidence/answer/invalid with validated arguments. ToolRegistry declares schema, execution, cost and errors. Environment owns authoritative observations and permitted document IDs.
- Termination: answer, invalid-action limit, tool/turn/token budget, or runtime error. Distinguish model failure from infrastructure failure (retry/flag infra failures, do not silently treat them as model mistakes).
- Event hooks: episode_start, model_start/end, action_parsed, tool_start/end, state_updated, episode_end, reward_assigned. No hook may change policy input in v1; hooks can collect diagnostics.

## 3. Harness engineering track

### H1 — Minimal Search-R1

Action protocol: `<search>query</search>` or `<answer>short answer</answer>` with optional `<think>` text. Parse only generated text, never retrieved text. Stop at a complete action, record exact generated IDs including stop delimiters. Inject retrieved text as delimited `<information>` observations; escape or quote reserved action markers in untrusted text. Multiple/malformed actions => explicit error; first implementation terminates, later add a bounded recovery policy as a distinct harness config. Use append-only context initially, no silent truncation. Permit one final answer attempt after search budget is used; no hidden gold hints. Search returns top-k passage text, IDs and ranks.

### H2 — Structured search/read

Separate `search(query)` (titles/short snippets/IDs) from `read(doc_id)` (bounded full passage) and `answer(text)`. Read only IDs exposed by search. Keep same retriever, data, policy and evaluation, and count both search and read costs. Use the same tag convention when possible so switching harnesses is less confounded by format changes. Explicitly document different observation sizes and action budgets; match total retrieved text/token and generation budgets in controlled comparisons.

### H3 — Stateful evidence harness

Add external evidence store with immutable passage IDs, snippets and optional model-selected `save_evidence(doc_id, span_id)`; verify selected spans exist, do not invent citations. State owns query history, visited IDs, remaining budget and evidence. Experiment with **one feature at a time**: deterministic state rendering vs tool changes vs context compaction. Provide all needed information to the model via the context builder; the external store is not magical model memory.

### Context strategies (independent of tool set where practical)

C0 append-only full history; C1 sliding window (preserve task, schema, budget, key evidence); C2 evidence-focused context (dedup retrieved passages, retain IDs and queries); C3 deterministic compaction (later optionally model-generated summary, whose calls must also be traced if trainable). Test prompt/token budgets and ensure no supporting fact labels drive runtime selection. Compare context variants under frozen weights before RL. For C1–C3, contexts may be non-prefix-consistent, so **never concatenate their model calls into a fictitious token sequence**.

### Trace and replay

Persist JSONL with schema version, run/episode/attempt/group IDs, task ID, harness/config/corpus/tokenizer revisions, policy version, seed, ordered events, per-call records, tool inputs/outputs, termination and reward components. Save state snapshots or deterministic deltas. Implement:
- `replay`: use stored actions/observations and reconstruct state/context without inference; check hashes and event order.
- `rerun`: run fresh inference with recorded configuration; sampled output need not be bitwise identical.
- `inspect`: CLI trace timeline and failure report; optional Streamlit UI only after tests and RL work.

## 4. Data, search environment and evaluation

Stage A0: 5–10 handcrafted fixtures (one-hop, two-hop, impossible, malformed action, duplicate queries, context overflow) with deterministic results. Stage A1: HotpotQA distractor setting, ~100–300 training tasks, 30 dev smoke tasks. Each task has its own small candidate-passage pool (~10 paragraphs); model sees only question and retrieved evidence. This is a restricted retrieval experiment, not comparable to original open-domain Search-R1 numbers.

Stage B: deduplicated shared corpus from hundreds/thousands of contexts; freeze IDs, tokenizer and BM25 configuration. Create train/dev/final-test task manifests before tuning. Report corpus overlap and entity/document-disjoint evaluation as an additional harder setting if feasible. If indexing a shared corpus including held-out answer-bearing passages, index raw passages only, not held-out question/answer labels. Avoid gold-conditioned ranking or per-question private metadata in the shared-corpus experiment. Reserve final test IDs (e.g. 200) and never optimize on them. Scale only after small corpus experiments are stable.

Retriever interface: `search(query, top_k, corpus_ref) -> list[Passage]`; deterministic tie-break; CPU BM25 lowercased word tokenizer; top-2, 128–192 tokens per passage initially; test for support loss from truncation. Future dense retrieval / FAISS CPU and query rewrite are optional extensions.

Baselines (same questions, frozen data): direct answer, one-shot RAG with original question, prompted H1 multi-turn, oracle RAG with labeled supporting paragraphs (diagnostic only). Run deterministic EM/F1 and separately sampled Pass@4. Oracle performance tells us whether the bottleneck is search or reasoning; neither guarantees RL success. First diagnose format validity, support retrieval and oracle reading before deciding whether SFT is needed.

Evaluation metrics:
- Answer: normalized exact match (primary), token F1 (HotpotQA conventions), Pass@4 (fraction of questions with >=1 success among 4 samples).
- Retrieval: supporting paragraph recall, both-hop coverage, duplicate queries, duplicate retrieval results (Jaccard over returned IDs or rank-aware comparison), unique evidence per call. Distinguish retrieved vs actually inserted into context evidence; do not claim causal grounding from recall alone.
- Runtime: valid-action rate, search/read/save counts, total/generated/observation tokens, latency, budget stops, peak VRAM, failure category.
- RL: reward distribution, mixed/all-zero/all-one groups, sampled vs updated groups, policy loss, KL/clip fraction, gradient norm, effective tokens and optimizer steps.

Failure taxonomy (ordered or multi-label, document rules): invalid format, no answer/budget, no retrieved support, partial support, support retrieved but not visible in context, visible support but wrong answer, duplicate retrieval, infra error, unknown. These are observable proxies, not definitive reasoning explanations. Compare failure distributions after each phase.

## 5. Agentic RL track: exact traces, not just text logs

### 5.1 Model-call record (the critical contract)

For every actual generation, capture:

```python
@dataclass
class ModelCall:
    episode_id: str
    call_id: int
    policy_version: str
    prompt_token_ids: list[int]       # exact rendered, tokenized input
    completion_token_ids: list[int]   # exact generated IDs, including action delimiter
    old_logprobs: list[float]         # aligned to completion tokens
    loss_mask: list[bool]             # generated valid tokens; excludes padding
    sampling_config: dict
    stop_reason: str
```

Never re-tokenize parsed text to reconstruct training IDs; decoded strings are for debugging. Capture attention/position details if needed for exact replay. Observe the causal shift: a completion token at index p is predicted by logits at p-1. For H1 append-only, an interleaved sequence with a mask is valid only if exact prefixes/token boundaries are preserved. For non-prefix C1–C3, each `(prompt, completion)` is an independent teacher-forced sample, grouped by episode; prompt tokens (including previous actions and observations) do not get a direct loss again. They are attended normally and may influence gradients through the current prediction. Episode reward is assigned at termination, not to every call as a separate reward group.

Start with sampling temperature=1, top_p=1, no top-k or repetition/other distribution-changing processors; verify the behavior distribution and recomputed old logprobs match. If using temperature or other processors later, define the exact behavior and target distributions and compute ratios consistently. Disable dropout for reproducible scoring, keep adapter weights unchanged during group collection, no-grad inference, and train with cache disabled. Record any deviation from these assumptions.

### 5.2 Cold-start SFT (only if needed)

If format validity or mixed rewards are too low, create 100–300 verified train-only demonstrations using handcrafted examples or gold supporting titles to plan queries; execute actual BM25 and retain successful paths. Mark the use of gold titles as privileged supervision, not pure RL. Do not use final-test tasks. Train LoRA on only generated completion tokens using exact per-call prompt/completion IDs; previous actions present in a later prompt must not be trained again. Keep examples grouped by task for splitting. Compare Base, SFT-only, RL-only (where feasible), SFT+RL. Do not let SFT become the whole project.

### 5.3 Handwritten grouped policy update (GRPO-style)

For each question and a fixed harness config, sample G=4 independent episodes under policy version v. Binary reward R_i = normalized EM of a valid terminal answer; invalid/missing answer = 0; exclude/retry infrastructure failures under a predeclared rule. Group advantage A_i = (R_i - mean(R))/(population_std(R)+eps). If all equal and beta=0, skip optimization for that group and log it. Do not group different questions or different harnesses together in first implementation.

For action token t in call c of episode i, ratio r_ict = exp(logp_current - logp_old). Minimize negative clipped surrogate:

```text
L_i = - sum_c sum_t mask_ict * min(r_ict A_i,
                     clip(r_ict, 1-eps_clip, 1+eps_clip) A_i) / N_i
L   = mean_i L_i
N_i = total valid generated action tokens across all calls in episode i
```

This gives equal episode weight within a group (not equal call weight), and avoids over-weighting episodes with many turns. Accumulate per-call gradients scaled by `1/(G*N_i)` or the equivalent batch normalization, not by number of calls. This is a specified GRPO-style objective; compare variants only explicitly. Begin beta=0; optional reference KL to frozen base/SFT policy later. Collect complete group before update; first do one optimizer step per group, then experiment with multiple optimization passes or multiple groups per update, monitoring stale policy ratios. With one step and unchanged weights clipping may not activate; unit-test clipped regimes and optional second optimization pass rather than claim clipping was exercised.

Core tests: shift/mask correctness; old/current equality at unchanged weights; sampled logprobs vs recomputed logprobs; all-zero and all-one groups; signs of advantages and gradients; positive/negative clipping; per-call weighting vs full-prefix masked objective on synthetic prefix-consistent fixture (disable dropout, allow numeric tolerance); non-prefix contexts; no gradient loss on tool observations; checkpoint reload reproduces logits. Verify a mixed group changes LoRA parameters and log actual optimizer/gradient statistics.

### 5.4 Credit assignment and sparse reward research (after baseline)

Outcome GRPO shares advantage across all calls, including redundant searches. First compare binary EM vs `EM - lambda * search_calls` and EM + bounded evidence recall bonus (gold support labels permitted only in training scorer); test for reduced accuracy, premature guessing, and reward hacking. Use same evaluation metrics across all reward variants. Next explore potential-based evidence progress or turn-level advantages as a separately documented algorithm, not label an arbitrary per-turn heuristic as standard GRPO. Compare uniform sampling vs adaptive curriculum with exploration floor. For independent Bernoulli success probability p and G samples, mixed-group probability is `1-p**G-(1-p)**G`; real trajectories may be correlated, measure empirical mixed rate. Investigate retrieval-equivalent groups, not just text-query diversity. Keep all attempted rollouts in metrics even if they do not update the model.

## 6. Harness optimization track: frozen model first

Make harnesses versioned declarative configs (tool set, protocol, context strategy, top_k, observation length, budgets, invalid-action retry); record full config/hash in every episode. Treat model weights and harness config as separate experimental variables.

Ablations, in order:
1. Fixed model/retriever: C0 vs C1 vs C2 on H1 with comparable token budgets.
2. Fixed model/context: H1 vs H2 vs H3, noting extra action schemas and matched total retrieval/generation budgets.
3. Fixed H1: Base vs SFT vs GRPO vs SFT+GRPO (use same data and matched rollout budgets for RL comparisons).
4. Cross-harness: evaluate a policy trained in H1 on H2/H3 and vice versa; report transfer matrix, explicitly account for new action formats and consider a shared-format SFT warm start for fair comparisons.
5. Multi-harness RL: sample H1/H2/H3 configurations during training, but keep each GRPO group within one task+harness initially; compare to single-harness training under matched budget.

Minimal self-improvement loop (optional final milestone, not an LLM that rewrites itself):

```text
frozen model + current harness -> dev rollouts -> failure statistics
  -> generate bounded candidate config patches -> validate schema/budget
  -> paired evaluation on selection-dev -> accept only if objective + guardrails pass
  -> log diff, evidence, and rollback pointer -> next iteration
```

Examples: duplicate retrieval -> try dedup; missing visible support -> increase passage budget or evidence-focused context; invalid syntax -> simplify action format or bounded retry. Start with deterministic rules/grid search. Acceptance: pre-register an objective (e.g. maximize EM subject to token/call budget and no material increase in invalid actions); compare paired tasks, record uncertainty and all rejected trials. Keep a separate confirmation-dev/final test to detect overfitting from repeated patch selection. Never use final-test outcomes to propose patches. Add human review before any source-code mutation; no automatic arbitrary execution. Compare against random/grid search for the same evaluation budget before claiming adaptive optimization helps.

## 7. Initial local configuration

Values are starting hypotheses, not measured capacity. Prefer simplest viable serial generation and per-call scoring. No vLLM/Ray initially. Profile CUDA allocated/reserved memory, CPU RAM, wall time and tokens/sec before increasing scale. Choose bf16 only if supported and validated; otherwise use suitable fp16 with scaling for training or fp32 for tiny tests. If OOM: reduce context/observation/rollout size, enable gradient checkpointing, then consider QLoRA if necessary.

```yaml
model: Qwen/Qwen2.5-0.5B-Instruct
seed: 42
harness:
  tools: h1
  context: full_history
  max_search_calls: 3
  max_turns: 4
  max_new_tokens_per_turn: 128
  max_context_tokens: 2048
  max_total_generated_tokens: 512
retrieval:
  backend: bm25_cpu
  top_k: 2
  max_passage_tokens: 160
rollout:
  group_size: 4
  temperature: 1.0
  top_p: 1.0
  top_k: 0
  sequential: true
lora:
  r: 16
  alpha: 32
  dropout: 0.0
  target_modules: [q_proj, k_proj, v_proj, o_proj]
sft:
  learning_rate: 0.0001
  epochs: 1
  batch_size: 1
  gradient_accumulation_steps: 8
grpo:
  learning_rate: 0.000005
  clip_epsilon: 0.2
  beta: 0.0
  max_optimizer_steps: 20
  max_group_attempts: 100
  gradient_checkpointing: true
```

Use explicit context overflow policy; do not silently truncate generated actions. After 30–50 group attempts with no mixed groups, stop and inspect validity, oracle performance, retrieval coverage and SFT needs rather than burning GPU time. First verify on fixtures, then actual model rollout. A synthetic mixed group proves trainer mechanics only, not agent learning.

## 8. Repository and CLI contracts

```text
mini-search-harness/
  README.md  PLAN.md  pyproject.toml  .gitignore
  configs/{smoke,h1,h2,h3,sft,grpo,experiment}.yaml
  src/minisearch/
    core/{types,events,contracts}.py
    runtime/{agent,parser,tools,state,context,memory}.py
    envs/search/{data,corpus,retriever,environment}.py
    models/{client,hf_policy,scripted_policy}.py
    tracing/{schema,store,replay}.py
    rl/{collector,batch,logprobs,advantages,loss,sft,trainer}.py
    eval/{grader,baselines,metrics,diagnose}.py
    experiments/{runner,compare,harness_optimizer}.py
  scripts/{prepare_data,run_agent,eval,inspect_trace,train_sft,train_grpo,ablate,optimize_harness}.py
  tests/                 # unit, fixture integration and optional GPU smoke tests
  runs/                  # gitignored trace/metrics/checkpoints; publish small sanitized examples
  docs/{architecture,training_math,experiment_log}.md
```

Proposed commands (implement incrementally; not existing commands):

```bash
python scripts/prepare_data.py --config configs/smoke.yaml
pytest -q
python scripts/run_agent.py --config configs/smoke.yaml --task-id fixture_2hop --policy scripted
python scripts/run_agent.py --config configs/smoke.yaml --task-id fixture_2hop --policy hf
python scripts/eval.py --config configs/smoke.yaml --mode all --split dev_smoke
python scripts/inspect_trace.py --run runs/<run_id> --episode <episode_id> --replay
python scripts/train_sft.py --config configs/sft.yaml
python scripts/train_grpo.py --config configs/grpo.yaml
python scripts/ablate.py --config configs/experiment.yaml
python scripts/optimize_harness.py --config configs/experiment.yaml
```

Experiment artifacts: config/revision manifest, task IDs, seeds, metrics JSON/CSV, trajectory traces, checkpoint metadata, paired evaluation results and failure breakdown. Save adapter checkpoints with base revision and tokenizer identity. Keep test data separate and provide a reproducible command for every reported result.

## 9. Milestones and acceptance gates

Schedule is an aspirational sequence, not a promise about training runtime. No new phase before previous core interfaces work; H2/H3 context work and SFT/GRPO can proceed independently after H1 tracing works.

| Phase | Target | Acceptance gate | Learning outcome |
|---|---|---|---|
| 0 (tonight) | Repo, environment, fixture corpus and BM25 | CUDA generation; 5+ fixtures; deterministic retrieval and grader tests | Search environment, test isolation |
| 1 (tonight) | H1 runtime, state machine, parser, trace collector | Scripted 2-hop success + malformed/timeout tests; real model episode; exact call IDs saved; 30-question baseline if feasible | Runtime, tool protocol, termination, trace |
| 2 | Trace replay + per-call scoring | Replay state hashes match; old/current logprob test; direct/RAG/agent/oracle report | Observability, data alignment |
| 3 | H2/H3, C1/C2 and evidence state | Non-prefix trace tests; frozen model paired ablation | Context engineering, memory, action design |
| 4 | SFT if needed + handwritten GRPO smoke | Mask tests; one real mixed-reward group and verified adapter update, or documented sparsity blocker | Advantage, ratio, clipping, policy update |
| 5 | Small controlled training study | Saved checkpoint; Base/SFT/RL metrics on dev; reward and cost logs | Sample efficiency and failure diagnosis |
| 6 | Shared corpus and cross-harness experiments | Frozen manifests; transfer matrix, budget comparisons; optional multi-harness RL | Generalization, harness-policy coupling |
| 7 | Failure-driven harness optimizer | Validated config changes, paired selection/confirmation, rollback, final test once | Evaluation-driven improvement |

### Tonight: the exact implementation order (P0/P1)

1. Initialize repo, dependencies, check `nvidia-smi`, CUDA availability and one 0.5B generation. Log actual versions and peak VRAM; if GPU unavailable use scripted fixture tests while debugging setup.
2. Implement `PublicTask`, `Labels`, `Action`, `AgentState`, `ModelCall`, `Episode`, then fixture environment, BM25, verifier. Verify correct/wrong answer and label isolation.
3. Implement H1 parser, tools, context builder and agent loop with a scripted policy. Run a deterministic two-hop fixture and invalid-action/budget tests. Do not install a large agent framework.
4. Add HF policy adapter, exact call token IDs and old logprobs, JSONL event recorder, basic trace inspector. Run one real episode (a failure is acceptable if traced correctly); verify one observation round-trip and loss boundaries with scripted or actual policy.
5. Run direct / RAG / prompted H1 / oracle on the same 30 dev smoke questions if feasible; inspect failures. If model cannot parse, try a simpler prompt or 0.6B and record variant. Do not change several variables silently.
6. Stretch: score one full episode with teacher forcing; synthetic GRPO unit test. Real SFT/GRPO only if baseline/trace is sound and time/VRAM permits.

**Tonight's minimum deliverable:** tested H1 runtime and one real-model trace with local retrieval. **Target deliverable:** baseline table and exact-call replay/scoring. **Stretch deliverable:** first verified RL update (not a requirement tonight). Stop after each gate and record actual blockers. No need to implement H2/H3 or UI tonight.

## 10. Final experiment report (fill with measured results only)

| Policy / training | H1/C0 EM | H2 EM | H3 EM | F1 | Search calls | Tokens/task | VRAM | GPU time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5B Base | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 0.5B SFT | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 0.5B H1 RL | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 0.5B SFT+RL | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 0.5B multi-harness RL | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 1.5B control | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

Report per-harness cost rather than pooling incompatible settings; the table is a compact placeholder. Include confidence intervals/paired bootstrap across tasks, multiple seeds when feasible, actual attempt counts, wall-clock and generated-token budgets. Use dev for development, held-out final test for final report; 30 examples are smoke diagnostics, not evidence of a general improvement. No success claims before measured evaluation.

Final deliverables: runnable runtime; reproducible local search environment; inspectable event traces and per-call training samples; handwritten GRPO-style loss and unit tests; adapter checkpoint(s) if successful; ablation/failure report; validated harness optimization prototype if feasible. Include lessons learned and negative results. The main learning milestone is being able to explain the full path from a search action to a model parameter update, and separately explain how a harness change alters the policy's observed state without changing its weights.
