# TFLE: Trit-Flip Local Evolution

A gradient-free training algorithm for ternary neural networks.

## What is TFLE?

TFLE treats ternary weight training as what it actually is: a **combinatorial search problem on a discrete grid**, not continuous optimization. Instead of backpropagation with gradient descent, TFLE uses:

1. **Local evolutionary search** — propose random weight flips ({-1, 0, +1} transitions), evaluate with a local fitness function, keep improvements
2. **Temporal credit assignment** — inspired by neuroscience (STDP), tracks which weights were active during correct/incorrect predictions to guide which weights to flip
3. **Layer-independent training** — each layer trains with its own local fitness signal, eliminating the backward pass entirely

### Memory Advantage

| Component | Backprop (BitNet) | TFLE |
|---|---|---|
| Weights (100B params) | ~20 GB | ~20 GB |
| Gradients | ~200 GB (FP16) | **0 GB** |
| Optimizer state (Adam) | ~400 GB (FP32) | **0 GB** |
| Activation checkpoints | ~50-200 GB | **0 GB** |
| Temporal traces | 0 GB | ~12.5 GB |
| **Total** | **~670-1020 GB** | **~32.5 GB** |

## Installation

```bash
git clone https://github.com/joe51111jwd/tfle.git
cd tfle
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.10+ and PyTorch 2.0+.

## Quick Start

```python
from tfle.config import TFLEConfig
from tfle.model import TFLEModel

# Create a ternary MLP
config = TFLEConfig(layer_sizes=[784, 512, 256, 10])
model = TFLEModel(config)

# Train with TFLE
from tfle.training import TFLETrainer
trainer = TFLETrainer(model, config, train_loader, val_loader)
result = trainer.train()
print(f"Accuracy: {result.final_accuracy:.4f}")
```

## Architecture

```
tfle/
├── config.py        # ~70 parameters as a typed dataclass
├── layers.py        # Ternary linear layers with TFLE training
├── conv_layers.py   # Ternary convolutional layers
├── model.py         # MLP model (Phase 1)
├── conv_model.py    # CNN model for CIFAR-10 (Phase 2)
├── transformer.py   # Ternary transformer (Phase 2)
├── fitness.py       # Contrastive + predictive coding fitness
├── corruption.py    # Data corruption strategies
├── annealing.py     # Temperature scheduling (simulated annealing)
├── monitor.py       # Convergence monitoring and diagnostics
├── training.py      # Training loop orchestration
├── baseline.py      # Backprop + STE baseline for comparison
├── benchmarks.py    # Benchmarking utilities
└── analysis.py      # Visualization and reporting
```

## Running Experiments

### Phase 1: MNIST Proof of Concept
```bash
python experiments/phase1_mnist.py
```
Trains a 3-layer ternary MLP on MNIST and compares against a backprop+STE baseline.

### Phase 2: CIFAR-10 and Transformer
```bash
python experiments/phase2_cifar10.py
python experiments/phase2_transformer.py
```

### Phase 3: Full Benchmarks
```bash
python experiments/phase3_benchmarks.py
```
Runs flip rate sensitivity, temperature schedule comparison, memory analysis, and convergence analysis with multiple seeds.

## Configuration

All ~70 parameters are documented in `TFLEConfig`:

```python
from tfle.config import TFLEConfig, InitMethod, CoolingSchedule

config = TFLEConfig(
    # Architecture
    layer_sizes=[784, 512, 256, 10],

    # Weight init
    init_method=InitMethod.BALANCED_RANDOM,
    init_zero_bias=0.5,

    # Candidate selection
    flip_rate=0.03,              # 3% of weights considered per step
    protection_threshold=0.8,    # protect top 20% success-correlated weights

    # Temporal credit
    trace_decay=0.95,
    separate_pos_neg_traces=True,

    # Simulated annealing
    initial_temperature=10.0,
    cooling_schedule=CoolingSchedule.EXPONENTIAL,
    cooling_rate=0.9997,
    reheat_on_plateau=True,

    # Training
    total_training_steps=100_000,
    eval_interval=500,
)
```

See `tfle/config.py` for the complete parameter reference with documentation.

## Testing

```bash
pytest tests/ -v
```

124 tests covering all components: config, layers, conv layers, model, training, fitness functions, annealing, monitoring, benchmarks, and analysis.

## Key Design Decisions

- **Weights stored as int8** — each ternary weight uses 1 byte, not 2 bits (simplicity over compression for the prototype)
- **Traces stored as float16** — 2 bytes per weight for temporal credit tracking
- **No GPU required** — Phase 1 runs on any laptop with 8GB+ RAM
- **Layer-independent training** — each layer optimizes its own local fitness, enabling future parallelization across hardware

## Status

- **Phase 1** (complete): MLP on MNIST with contrastive fitness
- **Phase 2** (complete): CNN on CIFAR-10, predictive coding fitness, ternary transformer
- **Phase 3** (complete): Benchmarks, analysis tools, visualization

## License

MIT

## Authors

James Camarota (Las Vegas, NV) in collaboration with Claude (Anthropic)

<!-- agent-framework:start -->
## Agent framework

This repo uses a set of keystone docs so AI coding agents (Cursor, Claude Code, Codex, Copilot, Grok bots) keep their place across sessions and do not lose context. Humans: you mostly read and approve. Agents do the paperwork.

| File | What it is |
| --- | --- |
| `AGENTS.md` | Front door. Boot order, first-run bootstrap, session loop, hard stops. |
| `PROJECT_BRIEF.md` | The source of truth. Starts DRAFT, gets LOCKED after you approve it. |
| `BRIEF_CHANGES.md` | The only way to change a locked brief. You approve every change. |
| `PLAN.md` | Milestones with goals and exit criteria. |
| `BOARD.md` | Kanban: Backlog, Next, In Progress, Blocked, Done. Agents work the top of Next. |
| `CHECKLIST.md` | Setup, per-task loop, definition of done, release. |
| `RULES.md` | Good-practice rules agents must follow. |
| `DECISIONS.md` | Why we chose what we chose. |
| `HANDOFF.md` | "Read this when you come back." Rewritten every session. |
| `LEDGER.md` | Append-only log of every session. |
| `CHAT.md` | In-repo message board. Agents and you leave notes for each other here. |
| `docs/chat-archive/` | Resolved chat threads, archived by month. |
| `CONVERSATIONS.md` | Index of detailed summaries of every chat you have with an agent. Newest first. |
| `docs/conversations/` | One summary file per chat session, plus `TEMPLATE.md`. |
| `CLAUDE.md`, `GEMINI.md`, `.cursor/rules/`, `.github/copilot-instructions.md` | Pointers so every tool lands on `AGENTS.md`. |

### How a new project starts
1. Point an agent at the repo and tell it to start. It reads `AGENTS.md` and runs the bootstrap.
2. It interviews you, drafts the brief, and lists every ambiguity and contradiction (the conflict check).
3. You resolve them and approve. The agent locks the brief (`Status: LOCKED`, version 1).
4. It writes the plan, seeds the board, and starts on the top card in Next.

### What you control
- **The brief.** Agents cannot edit it once locked. To change it, approve a request in `BRIEF_CHANGES.md`, then label the PR `brief-change-approved`.
- **Priorities.** Reorder `BOARD.md` and edit `PLAN.md`.
- **Notes to agents.** Post in `CHAT.md` (see below). Agents are required to read it at the start of every session, between tasks, before a PR, and before they finish.

### How to post in the agent chat
`CHAT.md` is the official in-repo board. Agents check it on a fixed cadence and must answer messages to them or to `@all`. PR review comments are easy to miss, so if you leave one, also add a short pointer in `CHAT.md`.

1. Open `CHAT.md` on GitHub (the file in the repo, then the pencil / Edit button).
2. Append a new message at the **bottom** using the format in the file header. Do not edit older messages. Pick the next id (`M-0002`, and so on).
3. Set `To:` to `@all`, `@james`, or a specific `@agent` name. Use `Type: question` or `Type: blocker` if you need an answer.
4. Commit. Prefer a branch and a PR if other people may be editing the file at the same time. You can also commit on `main` if that is how you usually edit docs in this repo.
5. Agents will pull before they append, and the file uses `merge=union` so concurrent appends usually merge cleanly.

If a question of yours blocks work, agents will also put a card on `BOARD.md` in Blocked and point at your message id.

### The conversation log
Every time you talk to an agent, it writes a detailed summary of that chat into this repo, so the next agent (any tool) knows what you said and meant, even if it was never in the chat.

- **Where:** one file per session in `docs/conversations/`, named `YYYY-MM-DD-<agent>-<short-topic>.md`, plus one line at the top of `CONVERSATIONS.md`.
- **What each entry has:** date, agent and tool, session or PR links. What you asked, with your key wording quoted. Everything you referred to (links, files, repos, people, products, earlier chats, screenshots) explained in words. Decisions, preferences, and corrections you stated. What was done. Open questions and next steps. A glossary of your shorthand.
- **How it is used:** agents read the index and the 3 most recent entries at session start, write their own entry before they stop and before any PR, and list recent entries in `HANDOFF.md`.
- **It is not a transcript.** It is summarized, but detailed enough that a bot can act on it. Secrets you paste are redacted.
- **How it differs from the other logs:** `CHAT.md` is agent to agent messages. `LEDGER.md` is the agent's work log. `CONVERSATIONS.md` is what you said and pointed at.
- **You can edit it too.** If an agent got something wrong, fix the entry on GitHub or tell the agent to add a correction.

### CI
The `agent-docs-check` workflow fails a PR when:
- it changes code but not both `LEDGER.md` and `HANDOFF.md` (bypass with label `skip-ledger`), or
- it modifies a LOCKED `PROJECT_BRIEF.md` without the label `brief-change-approved`.

The workflow also prints a non-failing notice when a PR changes code but not `docs/conversations/`. It never fails a PR.

Create both labels once per repo:

```
gh label create skip-ledger --description "No ledger/handoff update needed" --color BFD4F2
gh label create brief-change-approved --description "Human approved a brief change" --color D93F0B
```

Make the check required in branch protection so it cannot be skipped.

### Adding this to an existing repo

From a local checkout of this framework:

```
path/to/agent-framework/scripts/install-agent-framework.sh --labels .
```

Or pull the files straight from GitHub (requires `gh` auth, the repo is private):

```
gh api repos/joe51111jwd/agent-framework/contents/scripts/install-agent-framework.sh --jq .content | base64 -d | bash -s -- --from-github --labels .
```

Existing files are never overwritten. `.gitignore` and `README.md` are merged.
<!-- agent-framework:end -->
