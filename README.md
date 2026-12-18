<div align="center">

# SEER: When Does Runtime Visual Feedback Help Software Repair?

[Yuanpeng Tu](https://yuanpengtu.github.io/)<sup>1</sup>, Zhe Wang<sup>2</sup>, Yunpeng Chen<sup>3</sup>

<sup>1</sup>The University of Hong Kong &nbsp;·&nbsp; <sup>2</sup>University of California, Irvine &nbsp;·&nbsp; <sup>3</sup>National University of Singapore

[![Paper](https://img.shields.io/badge/Paper-ResearchGate-00ccbb?style=flat-square)](https://www.researchgate.net/publication/419454096_SEER_When_Does_Runtime_Visual_Feedback_Help_Software_Repair)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72ff?style=flat-square)](https://yuanpengtu.github.io/seer/)
[![Supplementary](https://img.shields.io/badge/Supplementary-PDF-b31b1b?style=flat-square)](supplementary.pdf)
[![Benchmark](https://img.shields.io/badge/SWE--bench-Multimodal-6f42c1?style=flat-square)](https://www.swebench.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE.md)

</div>

<p align="center"><img src="assets/teaser.png" width="100%"></p>

## 🔥 News

- **[2026/12]** The paper is available on [ResearchGate](https://www.researchgate.net/publication/419454096_SEER_When_Does_Runtime_Visual_Feedback_Help_Software_Repair).
- **[2026/12]** Code and supplementary material are released.

## 💡 TL;DR

A third of the visual issues in SWE-bench Multimodal contain fewer than 60 words; the rest of the specification is in the screenshots. Giving a coding agent the screenshots is not enough: it must also **see what its own patch renders**. SEER adds this render-and-look loop to a text-only agent team and elects among candidates that perceive the issue differently. With the same base model it resolves **59.6%** of the SWE-bench Multimodal test instances with public execution images, against 53.3% for Live-SWE-agent; counting all 517 test instances it resolves **55.3%**, against 37.9% for the best published system.

## 📊 Results at a glance

| SWE-bench M test (480) | vs. Live-SWE-agent | SWE-bench Verified | Sonnet 5.5 with SEER |
|:---:|:---:|:---:|:---:|
| **59.6%** | **+6.2** (same model, p < 10<sup>-4</sup>) | **91.2%** (vs. 88.8%, same model) | **38 → 48** (on par with Opus 5.5 Live-SWE-agent, 47) |
| 55.3% of all 517; best published 37.9% | | | |

<p align="center"><img src="assets/venn.png" width="45%"></p>
<p align="center"><sub>Perception modes fail on different instances: 293 instances are solved by at least one of three modes.</sub></p>

## 🧭 Method: See · Render · Elect

<p align="center"><img src="assets/framework.png" width="100%"></p>

SEER is a training-free framework for GitHub issues whose specification lies partly in screenshots (SWE-bench Multimodal).

- **See.** One vision call reads the issue images and writes a textual *visual contract* (observed defect, expected appearance, transcribed text and values, UI elements, checkable assertions). It is appended to the task of every role of a text-only multi-role agent team.
- **Render.** The executor renders its fix with the headless browser shipped in the task image and calls the look tool, `mswea-look out.png "<question>"`; a vision model compares the rendering with the issue images and the contract and answers *fixed*, *still broken* or *not exercised*. A look gate rejects (once) any submission whose rendering was never inspected.
- **Elect.** Five candidates that perceive the issue differently: the visual engine (See + Render), the same engine without visual input, Live-SWE-agent at T=0 and two Live-SWE-agent samples at T=0.7. A strict majority of identical (normalized) patches wins; otherwise an LLM judge that reads only the issue text and the candidate diffs votes once per candidate position, rotating the order so every candidate takes every position.

Agents and the judge see only the issue text, the issue images and the repository at the base commit. Hidden tests (`FAIL_TO_PASS`/`PASS_TO_PASS`), hints and reference patches are never passed to them; the engine discards any that a caller supplies. Reference patches are scored once, only to validate the evaluation environment (see "Scoring").

**Scope.** This release reproduces the SWE-bench Multimodal main results (Table 2 of the paper). The other benchmarks (SWE-bench Verified, Multilingual and Pro, Design2Code, ChartMimic) and the Sonnet/Haiku backbone runs are not covered.

**Credits.** The agent is built on [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) (MIT license, see `LICENSE.md`). The Live-SWE-agent configurations in `live-swe-agent/config/` are taken from [Live-SWE-agent](https://github.com/OpenAutoCoder/live-swe-agent) (MIT license, Copyright (c) 2025 OpenAutoCoder, see `live-swe-agent/LICENSE`).

**Live-SWE-agent baseline as run in the paper.** This fork is mini-SWE-agent v2. It applies the configs' `system_template`, `instance_template`, `step_limit` and `cost_limit`, and it ignores their v1-layout `action_observation_template` and `format_error_template`, so Live-SWE-agent's per-step reflection prompt ("Reflect on the previous trajectories…") is not shown. The model runs in mini-SWE-agent v2's default tool-calling mode. This matches the paper's Live-SWE-agent runs, whose stored trajectories contain no reflection prompt, and reproduces the reported baseline; it is Live-SWE-agent's prompts on the mini-SWE-agent v2 scaffold, not the upstream Live-SWE-agent runtime.

## 📦 Layout

| Path | Content |
|---|---|
| `src/minisweagent/agents/clean_multi_agent.py` | Multi-role engine used in the paper; See (visual contract, contract gate), Render (look tool, look gate, optional coverage feedback) |
| `src/minisweagent/agents/multi_agent.py` | Base multi-role control flow (scouts, executor attempts, reviewers). The clean subclass replaces its repository- and task-specific heuristics with generic behavior. A few inherited test-runner and patch-scope rules for SWE-bench Verified Python repositories (Django, astropy, sympy, sphinx, matplotlib) remain; they match on those repository names and never fire on SWE-bench Multimodal instances |
| `src/minisweagent/agents/ccr.py` | Completeness retry (other call sites of changed functions), enabled in the paper configs |
| `src/minisweagent/agents/{bcs,fgps,metamorphic,state_conditioned_evidence}.py` | Optional research modules, off in the paper configs |
| `config/clean_multi_agent.yaml` | Text-only engine (p2) |
| `config/clean_multi_agent_visual_lookgate.yaml` | Visual engine (p1): See + Render with look gate |
| `config/clean_multi_agent_visual_lookcov.yaml` | Visual engine with coverage feedback (ablation) |
| `live-swe-agent/config/livesweagent_swebench.yaml`, `..._t07.yaml` | Live-SWE-agent at T=0 (p3) and T=0.7 (p4, p5) |
| `scripts/prepare_data.py` | Writes the harness dataset, `problems`, `ids` and reference-patch files from a local SWE-bench Multimodal copy |
| `scripts/select_patches.py` | Elect stage |
| `scripts/paired_table.py`, `scripts/env_adjusted_report.py` | Environment-adjusted labels and paired comparisons |
| `scripts/extract_contracts.py` | Collects the visual contracts recorded in trajectories (judge-with-contract ablation) |
| `run_generation.sh` | Generate predictions for one configuration |
| `eval_only5.sh` | Official SWE-bench harness (swebench 5.x) on prebuilt images |
| `patches/swebench-5.0.2-prismjs-log-parser.patch` | Log-parser fix applied to the harness in the paper |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                                   # agent
python -m venv .venv-swb5 && .venv-swb5/bin/pip install "swebench==5.0.2"   # scoring harness (path: PYBIN5)
# PrismJS log-parser fix used in the paper (identical results on every log the stock parser handles):
patch -d "$(.venv-swb5/bin/python -c 'import os, swebench; print(os.path.dirname(os.path.dirname(swebench.__file__)))')" \
  -p1 < patches/swebench-5.0.2-prismjs-log-parser.patch
```

The stock swebench 5.0.2 PrismJS parser fails when the test output contains braces before mocha's JSON report; the patch starts parsing at the `{"stats"` report instead.

Docker or podman is needed. Task containers run through `docker` by default (`CONTAINER_EXE=podman` for podman).

## Data

Put a local copy of SWE-bench Multimodal (dev and test splits, loadable with `datasets.load_dataset`) in `data/mm`, and the issue images as `visual_assets/<instance_id>__<k>.png` (they are part of the public problem statement). Then:

```bash
python scripts/prepare_data.py --dataset data/mm --split test
```

This writes `data/mm_test.json` (dataset for the harness), `data/problems_test.json` (issue texts for the judge), `data/ids_test.txt` (instance ids) and `data/gold_test.json` (reference patches, for the environment adjustment only). Of the 517 test instances, 480 have public execution images and labels.

## Generating the five candidates

All models are reached through an OpenAI-compatible endpoint:

```bash
export OPENAI_COMPATIBLE_BASE_URL=http://localhost:8000/v1
export OPENAI_COMPATIBLE_API_KEY=...
export MSWEA_MODEL_NAME=openai/<model-name>   # the paper uses Claude Opus 5.5 for every agent and the judge
```

```bash
export SPLIT=test
CONFIG=config/clean_multi_agent_visual_lookgate.yaml RUN_ID=p1_visual STEP_LIMIT=240 bash run_generation.sh
CONFIG=config/clean_multi_agent.yaml                 RUN_ID=p2_text   STEP_LIMIT=240 bash run_generation.sh
CONFIG=live-swe-agent/config/livesweagent_swebench.yaml     RUN_ID=p3_lsa    STEP_LIMIT=250 bash run_generation.sh
CONFIG=live-swe-agent/config/livesweagent_swebench_t07.yaml RUN_ID=p4_lsa_s1 STEP_LIMIT=250 bash run_generation.sh
CONFIG=live-swe-agent/config/livesweagent_swebench_t07.yaml RUN_ID=p5_lsa_s2 STEP_LIMIT=250 bash run_generation.sh
```

Each run writes `runs/<RUN_ID>/preds.json` (`{instance_id: {"model_patch": ...}}`). Task containers run without network access (`--network none`, set by `run_generation.sh`).

As in the paper, Live-SWE-agent submissions that contain a diff summary instead of a patch are re-run once; the re-run's predictions override the original ones (`NAME=a.json,b.json` in `select_patches.py`, comma-separated report roots in `paired_table.py`):

```bash
IDS=$(python -c "import json,sys; p=json.load(open(sys.argv[1])); print(' '.join(i for i,r in p.items() if (r.get('model_patch') or '').strip() and not r['model_patch'].lstrip().startswith('diff --git')))" runs/p3_lsa/preds.json)
[ -n "$IDS" ] && IDS="$IDS" CONFIG=live-swe-agent/config/livesweagent_swebench.yaml RUN_ID=p3_lsa_fix STEP_LIMIT=250 bash run_generation.sh
```

## Electing one patch per instance

```bash
export JUDGE_MODEL=<model-name>
python scripts/select_patches.py --problems data/problems_test.json --out runs/seer_preds.json --votes 0 --require-diff --workers 4 \
  M4g=runs/p1_visual/preds.json M1=runs/p2_text/preds.json M0=runs/p3_lsa/preds.json \
  S1=runs/p4_lsa_s1/preds.json S2=runs/p5_lsa_s2/preds.json
```

The order of the pools is the priority order used to break judge ties. `--votes 0` gives one judge vote per candidate position (the headline protocol); `--votes 3` gives three rotated votes (283 on test). Other options used in the paper's analyses: `--images DIR` (issue screenshots for the judge), `--families NAME=family,...` (family-aware majority), `--reuse PREV.json` (keep a previous run's judge decisions and re-decide only instances whose rule outcome changes). A log of every decision is written next to the output (`*.selection_log.json`).

## Scoring

```bash
PREDS=runs/seer_preds.json RUN_ID=seer SPLIT=test WORKERS=8 bash eval_only5.sh
PREDS=data/gold_test.json  RUN_ID=gold SPLIT=test WORKERS=8 bash eval_only5.sh   # reference patches, once
```

`eval_only5.sh` talks to your own container engine through `DOCKER_HOST`. If `DOCKER_HOST` is unset and podman is installed, it starts a rootless podman API service on a private socket, with network-less evaluation containers (as in the paper) and no pids limit; otherwise it uses the docker default socket. No root access is needed.

Some tests fail in the public execution images even with the reference patch. To compare systems fairly, we score the reference patches once and compute environment-adjusted labels for every system alike:

```bash
python scripts/paired_table.py --gold logs/run_evaluation/gold/gold --ids data/ids_test.txt \
  SEER=logs/run_evaluation/seer/<model_dir> LSA=logs/run_evaluation/p3_lsa/<model_dir>,logs/run_evaluation/p3_lsa_fix/<model_dir>
```

It prints resolved counts and exact McNemar tests for every pair and writes the adjusted labels (`{system: [resolved instance ids]}`) to `--out` (default `paired_table_adjusted.json`). In the paper, the reference patches resolve 440 of the 480 instances.

## Reproducing the main table (SWE-bench M test, 480 instances)

Score every prediction file with `eval_only5.sh`, score the reference patches once, then run `paired_table.py` with all runs; every row is environment-adjusted against the reference-patch run.

| Row | Predictions |
|---|---|
| Live-SWE-agent | `p3_lsa` |
| Live-SWE-agent, mean / best of 5 | `p3_lsa`, `p4_lsa_s1`, `p5_lsa_s2` and two more T=0.7 runs (`RUN_ID=p6_lsa_s3`, `p7_lsa_s4`) |
| Multi-role engine (text only) | `p2_text` |
| Live-SWE-agent x5 + our judge | `select_patches.py --votes 0 --require-diff` over the five Live-SWE-agent runs |
| SEER (single configuration) | `p1_visual` |
| + coverage feedback | `CONFIG=config/clean_multi_agent_visual_lookcov.yaml` |
| SEER | `runs/seer_preds.json` from the election above (`--votes 0`) |

The judge is stochastic, so re-running the election can move a few judge-decided instances; the paper reports the run used for the headline.

## Citation

```bibtex
@misc{tu2026seer,
  title   = {SEER: When Does Runtime Visual Feedback Help Software Repair?},
  author  = {Tu, Yuanpeng and Wang, Zhe and Chen, Yunpeng},
  year    = {2026},
  url     = {https://www.researchgate.net/publication/419454096_SEER_When_Does_Runtime_Visual_Feedback_Help_Software_Repair}
}
```
