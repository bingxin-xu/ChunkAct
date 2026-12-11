# ChunkAct: Action Chunking for Agentic Robotics

Code for the paper [ChunkAct: Action Chunking for Agentic Robotics](https://arxiv.org/abs/2610.18874).

Agentic robotics puts an LLM planner in the control loop and lets it call perception, motion and VLA tools one primitive at a time, reading a memory along the way. ChunkAct compiles that memory offline into executable **action chunks**. At test time the planner launches a chunk with a single call; the chunk chains the primitives of a sub-goal on the tool server without further LLM requests, and returns control through a **typed exit** only when a stage fails. No memory is read at test time.

## Repository layout

| Path | Content |
|---|---|
| `chunkact/executor.py` | The action chunks (`approach`, `verify_and_finish`), registered as tools on the LIBERO toolkit |
| `chunkact/family.py` | Chunk parameters compiled from memory, by object and receptacle class |
| `chunkact/language.py` | Parsing of an instruction into typed sub-goals |
| `chunkact/perception.py` | Geometric perception used inside a chunk |
| `chunkact/planner.py` | Entry point: the unmodified Harness VLA planner with the chunk tools, the memory-free prompt and the auto-finish on termination |
| `chunkact/no_planner.py` | Entry point of the no-planner ablation: SAM3 text grounding and chunks, zero LLM requests |
| `scripts/` | Launch scripts and the result summary |
| `configs/` | Settings template and the empty memory directory used at test time |
| `patches/` | robosuite 1.5 patch for LIBERO-Plus |

ChunkAct builds on [Harness VLA (RPent)](https://github.com/RLinf/RPent), which provides the planner harness, the primitives and the model servers. RPent is not modified; ChunkAct adds its tools at run time.

## Installation

The experiments were run on Ubuntu 24.04 with an NVIDIA GPU (the two model servers take about 17 GB), Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
sudo apt-get install -y ffmpeg libegl1 libgl1 libglvnd0

git clone https://github.com/bingxin-xu/ChunkAct.git && cd ChunkAct
git clone https://github.com/RLinf/RPent.git rpent && git -C rpent checkout 72686b8

uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python --no-deps -e rpent
```

`requirements.txt` is the frozen environment of the experiments (torch 2.7.1+cu128, robosuite 1.5.2, openai-codex 0.160.0).

### Model weights

```bash
.venv/bin/hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT --exclude optimizer.pt --local-dir checkpoints/pi05-libero-130-fullshot-sft
pip install -U modelscope && modelscope download facebook/sam3 --local-dir checkpoints/sam3
```

### Benchmark assets

Download the simulator assets before the first episode:

```bash
.venv/bin/libero-download-assets --skip-existing        # LIBERO
.venv/bin/liberopro-download-assets --skip-existing     # LIBERO-Pro
.venv/bin/python scripts/fix_liberopro_files.py         # replaces six broken files of the rpent-liberopro package
```

### Settings

```bash
cp configs/env.example chunkact.env
```

Fill in the planner API (`CODEX_BASE_URL`, `CODEX_API_KEY`, `CODEX_MODEL`) and the two checkpoint paths.

## Running

All commands are run from the repository root. Every command takes the benchmark as its first argument (`libero`, `pro` or `plus`); the chunks and the settings are the same for all three.

### 1. Start the model servers

```bash
bash scripts/start_services.sh <gpu>
```

This starts the VLA server (port 43011) and the SAM3 server (port 43012) and returns; the servers are ready after about two minutes. Stop them with `kill $(cat logs/vla.pid) $(cat logs/sam3.pid)`.

### 2. Run one episode

```bash
bash scripts/run_episode.sh <benchmark> <suite> <task> <seed>
```

| Benchmark | Suites |
|---|---|
| `libero` | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` |
| `pro` | `libero_spatial_task`, `libero_spatial_swap`, `libero_object_task`, `libero_object_swap`, `libero_goal_task`, `libero_goal_swap`, `libero_10_task`, `libero_10_swap` |
| `plus` | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` |

`<task>` is the task index in the suite. For example:

```bash
bash scripts/run_episode.sh libero libero_spatial <task> <seed>
bash scripts/run_episode.sh pro libero_goal_swap <task> <seed>
bash scripts/run_episode.sh plus libero_object <task> <seed>
```

### 3. Run a benchmark

```bash
bash scripts/run_benchmark.sh <benchmark> <seed>                    # every suite of the benchmark
bash scripts/run_benchmark.sh <benchmark> <seed> <suite> [<suite> ...]   # only the listed suites
```

By default task indices 0 to 9 of each suite are run, which is every task of a LIBERO or LIBERO-Pro suite. Set `TASKS` to choose other indices, for example for the larger LIBERO-Plus suites:

```bash
TASKS="<task indices>" bash scripts/run_benchmark.sh plus <seed> libero_spatial
```

Episodes that already have an output directory are skipped, so an interrupted sweep can be restarted with the same command, and starting the command a second time runs two episodes in parallel.

### 4. Run without a planner

Prefix either command with `MODE=no_planner`:

```bash
MODE=no_planner bash scripts/run_episode.sh <benchmark> <suite> <task> <seed>
MODE=no_planner bash scripts/run_benchmark.sh <benchmark> <seed>
```

The planner is replaced by SAM3 text grounding with a fixed retry policy, and the same chunks are executed. No LLM request is made; the model servers are still required. `CHUNKACT_MAX_CALLS` (default 20) and `CHUNKACT_WALL_S` (default 600) bound the chunk calls and the seconds per episode. When the task language of the environment is not a plain instruction (LIBERO-Plus language variants), pass the plain instruction in `CHUNKACT_INSTRUCTION`.

### 5. Outputs

Each episode writes to `runs/<run>/<suite>_t<task>_s<seed>/`, where `<run>` defaults to `<benchmark>_<mode>` and can be set with `RUN=<name>`. The directory holds the planner transcript, the per-step states and images, `console.log` and the chunk log `chunkact_log.jsonl` (one line per chunk call with its stages and typed exit).

```bash
python3 scripts/summarize.py runs/<run>
```

writes `runs/<run>/RECORD.md` and `RECORD.csv`: success, LLM calls, input and output tokens, and chunk exits per episode. `run_benchmark.sh` calls it at the end.

### Settings

All settings are in `chunkact.env`: the planner model and API, `REASONING_EFFORT`, the per-episode budgets `MAX_TURNS` and `PLANNER_TIMEOUT_S` (RPent's defaults when unset), the checkpoint paths and the server endpoints.

### LIBERO-Plus setup

LIBERO-Plus needs its own package and assets before `plus` can be used:

```bash
sudo apt-get install -y libmagickwand-dev
git clone https://github.com/RLinf/LIBERO-plus.git deps/LIBERO-plus && git -C deps/LIBERO-plus checkout ce59d7e
( cd deps/LIBERO-plus && git apply ../../patches/liberoplus_robosuite15.patch )      # LIBERO-Plus targets robosuite 1.4
uv pip install --python .venv/bin/python Wand==0.7.2 scikit-image==0.26.0
```

Download the LIBERO-Plus assets (`assets.zip`, linked from the [LIBERO-Plus README](https://github.com/sylvestf/LIBERO-plus)) and unpack them to `deps/liberoplus_assets/`, then link them into the package, which reads part of its assets from its own directory:

```bash
ln -s ../../../liberoplus_assets deps/LIBERO-plus/liberoplus/liberoplus/assets
```

### Harness VLA baseline

The baseline is the official RPent command, run from `rpent/` with the environment activated and the settings of `chunkact.env` exported. `.libero_config/<benchmark>` is written by `scripts/run_episode.sh` the first time that benchmark is run:

```bash
source .venv/bin/activate
set -a; . ./chunkact.env; set +a
export LIBERO_CONFIG_PATH=$PWD/.libero_config/<libero|pro|plus> MUJOCO_GL=egl
cd rpent
rpent --robot libero --libero-type <standard|pro|plus> --suite <suite> --task <task> --seed <seed> \
  --planner codex --model <model> \
  --vla-endpoint http://127.0.0.1:43011 --sam3-endpoint http://127.0.0.1:43012 --output-dir <dir>
```

## Citation

```bibtex
@article{xu2026chunkact,
  title={ChunkAct: Action Chunking for Agentic Robotics},
  author={Xu, Bingxin and Bao, Wenrui and Liu, Xinxin and Zhou, Jiawei and Shang, Yuzhang and Ferrara, Emilio},
  journal={arXiv preprint arXiv:2610.18874},
  year={2026}
}
```

## Acknowledgements

This code builds on [Harness VLA / RPent](https://github.com/RLinf/RPent), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Pro](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), π0.5 and SAM 3.
