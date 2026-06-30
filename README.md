# SFC: Structured Football Commentary with BART

SFC is a small research prototype for generating English football commentary from structured game-state features. The target scenario is an electronic football game or a football simulation pipeline where a local play state can be represented as discrete, controllable features.

The project does not try to build an industrial commentary system or understand raw match video directly. Its goal is narrower: verify that a compact structured representation can be linearized into text and used by a lightweight seq2seq model, BART-base with LoRA, to generate factual commentary.

## Core Idea

The live pipeline is:

```text
structured_input
-> linearize_structured_input()
-> BART encoder
-> BART decoder
-> target_commentary
```

The central design choice is to avoid feeding raw coordinates or high-level tactical labels directly into the language model. Instead, each local football state is represented with low-semantic fields such as:

- current subject
- ball status
- control state
- nearby player counts
- surrounding players
- each surrounding player's role, relative position, and movement direction

The structured feature object is then converted into a stable prompt-like text sequence. This makes the input closer to a compressed, incomplete text description, which BART can learn to rewrite as natural commentary.

## Project Layout

```text
SFC/
├── data/sample/
│   ├── train.jsonl
│   ├── valid.jsonl
│   └── scenes/demo_scenes.json
├── exp/
│   ├── input_representation_3_1/results/
│   └── paper_draft_cn.md
├── outputs/loss_curves/
├── scripts/
│   ├── build_curated_dataset.py
│   └── input_representation_experiment.py
├── src/sfc_commentary/
│   ├── data.py
│   ├── train.py
│   ├── infer.py
│   └── demo.py
├── tests/
├── Design.md
├── Experiment_Plan_CN.md
├── Theory.md
├── requirements.txt
└── pyproject.toml
```

Important paths:

- `data/sample/train.jsonl` and `data/sample/valid.jsonl`: current curated training and validation data.
- `scripts/build_curated_dataset.py`: regenerates the curated overlap/underlap dataset.
- `src/sfc_commentary/data.py`: source-of-truth linearization logic.
- `src/sfc_commentary/train.py`: BART + LoRA training script.
- `src/sfc_commentary/infer.py`: single-record generation script.
- `src/sfc_commentary/demo.py`: Gradio tactical-board demo.
- `exp/input_representation_3_1/results/`: saved results for the input-representation contrast experiment.
- `outputs/loss_curves/`: saved loss curve CSV/PNG artifacts. Model weights are intentionally ignored.

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

The first training run downloads `facebook/bart-base` from Hugging Face.

## Dataset Format

The dataset is the core of the project. Each training sample is one JSON object per line in JSONL format.

Required fields:

- `event_id`: unique sample id.
- `structured_input`: structured football state.
- `target_commentary`: target English commentary sentence.

Minimal example:

```json
{
  "match_id": "curated-overlap-underlap-stages",
  "event_id": "overlap-wait-runner-001",
  "structured_input": {
    "subject": "Messi",
    "ball_status": "ground",
    "clock": "11'",
    "ball_control_state": "overlap_wait_runner",
    "nearby_opponent_count": 1,
    "nearby_teammate_count": 1,
    "surrounding_players": [
      {
        "name": "Messi",
        "side": "self",
        "relative_position": "center",
        "movement_direction": "hold"
      },
      {
        "name": "Van Dijk",
        "side": "opponent",
        "relative_position": "front-left",
        "movement_direction": "side-left"
      },
      {
        "name": "Dani Alves",
        "side": "teammate",
        "relative_position": "outside-left",
        "movement_direction": "forward-left"
      }
    ]
  },
  "target_commentary": "Messi slows down and waits for Dani Alves outside him."
}
```

### Structured Input Fields

The current model code serializes these fields:

| Field | Meaning |
| --- | --- |
| `subject` | The player this commentary sentence focuses on. |
| `ball_status` | Current ball state, usually `ground` in the sample data. |
| `clock` | Coarse match time string, such as `27'`. |
| `ball_control_state` | Compact state label for the local play stage. |
| `nearby_opponent_count` | Number of nearby opponents around the subject. |
| `nearby_teammate_count` | Number of nearby teammates around the subject. |
| `surrounding_players` | Ordered list of local players around the subject. |

Each `surrounding_players` item uses:

| Field | Meaning |
| --- | --- |
| `name` | Player name used in target commentary. |
| `side` | Role relative to the subject: `self`, `opponent`, or `teammate`. |
| `relative_position` | Relative location such as `center`, `outside-left`, `inside-right`, `front-center`. |
| `movement_direction` | Movement direction such as `hold`, `forward-left`, `side-right`, `backward`. |

The model does not currently depend on older design fields such as `ball_owner` or `touch_event`. They can exist in historical data, but they are not part of the active linearization path.

### Current Curated States

The current sample dataset focuses on two similar but important football movements:

- `overlap`: a teammate runs around the outside.
- `underlap`: a teammate runs through the inside channel or underneath.

The active `ball_control_state` values are:

```text
overlap_isolate_defender
overlap_wait_runner
overlap_release_pass
overlap_carry_lane
underlap_isolate_defender
underlap_wait_runner
underlap_release_pass
underlap_carry_inside
```

The data is intentionally small and controlled. It is designed to test whether the model can:

- preserve player-name mapping
- distinguish teammate from opponent
- distinguish outside overlap from inside underlap
- generate stage-specific commentary
- avoid adding actions not present in the input

## How to Modify the Dataset

For most experiments, edit `scripts/build_curated_dataset.py` and regenerate `data/sample/train.jsonl` and `data/sample/valid.jsonl`.

```bash
python scripts/build_curated_dataset.py
```

The generator controls:

- player-name pools: `HOLDERS`, `RUNNERS`, `DEFENDERS`
- scenario balance: currently 50 overlap and 50 underlap samples
- left/right symmetry
- stage labels
- target commentary templates
- train/validation split

Recommended editing rules:

1. Keep `side=self`, `side=opponent`, and `side=teammate` correct. Most factual errors come from wrong role mapping.
2. Keep overlap and underlap spatial logic distinct. Overlap runners should use `outside-left/right`; underlap runners should use `inside-left/right`.
3. Use left/right symmetry deliberately. Do not hard-code every sample as outside-left or inside-left.
4. Keep target commentary simple when testing a new schema. First verify factual mapping, then add expression diversity.
5. Avoid mixing unrelated actions in a small dataset. For example, adding 1v1 dribbles to an overlap/underlap dataset can make the model hallucinate dribble actions.
6. Keep train and validation distributions similar enough for a small-scale proof of concept.

After changing the dataset, inspect the generated files:

```bash
python scripts/build_curated_dataset.py
python -m pytest
```

## Linearization

`src/sfc_commentary/data.py` converts `structured_input` to text.

Example output:

```text
Generate vivid English football commentary for this structured play:
subject=Musiala;
ball_status=ground;
clock=27';
ball_control_state=overlap_isolate_defender;
nearby_opponent_count=1;
nearby_teammate_count=1;
player_1: name=Musiala, side=self, relative_position=center, movement_direction=forward-right;
player_2: name=Martinez, side=opponent, relative_position=inside-left, movement_direction=side-right;
player_3: name=Olise, side=teammate, relative_position=outside-right, movement_direction=forward-right
```

If you change the schema, update:

- `scripts/build_curated_dataset.py`
- `src/sfc_commentary/data.py`
- `tests/test_data.py`
- `data/sample/scenes/demo_scenes.json`, if the demo should use the new fields

## Training

Basic training command:

```bash
python -m sfc_commentary.train \
  --train-file data/sample/train.jsonl \
  --valid-file data/sample/valid.jsonl \
  --output-dir outputs/bart-commentary-overlap-underlap-staged-50ep \
  --num-train-epochs 50
```

The script saves:

- LoRA adapter and trainer files under `--output-dir`
- merged inference model under `--output-dir/merged`
- validation metrics under `--output-dir/eval_metrics.json`
- run configuration under `--output-dir/run_config.json`

Model artifacts are not tracked by Git. See `.gitignore`.

Useful training flags:

```text
--model-name facebook/bart-base
--num-train-epochs 50
--learning-rate 2e-4
--per-device-train-batch-size 4
--gradient-accumulation-steps 2
--max-source-length 256
--max-target-length 96
--seed 42
```

## Inference

Generate from the first record in a JSONL file:

```bash
python -m sfc_commentary.infer \
  --model-path outputs/bart-commentary-overlap-underlap-staged-50ep/merged \
  --input-json data/sample/valid.jsonl
```

Generate from an inline JSON payload:

```bash
python -m sfc_commentary.infer \
  --model-path outputs/bart-commentary-overlap-underlap-staged-50ep/merged \
  --inline-json '{"structured_input":{"subject":"Messi","ball_status":"ground","clock":"12'\''","ball_control_state":"overlap_wait_runner","nearby_opponent_count":1,"nearby_teammate_count":1,"surrounding_players":[{"name":"Messi","side":"self","relative_position":"center","movement_direction":"hold"},{"name":"Van Dijk","side":"opponent","relative_position":"front-left","movement_direction":"side-left"},{"name":"Dani Alves","side":"teammate","relative_position":"outside-left","movement_direction":"forward-left"}]}}'
```

## Demo

Run the Gradio tactical-board demo with a trained model:

```bash
python -m sfc_commentary.demo \
  --scenes-file data/sample/scenes/demo_scenes.json \
  --model-path outputs/bart-commentary-overlap-underlap-staged-50ep/merged
```

Run without a model, using fallback commentary from the scene file:

```bash
python -m sfc_commentary.demo \
  --scenes-file data/sample/scenes/demo_scenes.json
```

The demo scene file can contain fields that are not used for training, especially `visualization`, because the tactical board needs coordinates and display metadata. Training data only needs `structured_input` and `target_commentary`.

## Experiment 3.1: Input Representation Contrast

The project includes one main contrast experiment under `exp/input_representation_3_1`.

It compares four input representations:

| Group | Input representation |
| --- | --- |
| A | Named stable structured text |
| B | Stable value-only sequence without field names |
| C | Named fields with deterministic shuffled order |
| D | Compact raw-feature style encoding |

Prepare experiment datasets:

```bash
python scripts/input_representation_experiment.py prepare
```

After training the four model groups, evaluate them:

```bash
python scripts/input_representation_experiment.py evaluate --case-count 5
```

Saved result files:

```text
exp/input_representation_3_1/results/metrics_summary.csv
exp/input_representation_3_1/results/valid_predictions.csv
exp/input_representation_3_1/results/case_comparison_5.csv
exp/input_representation_3_1/results/case_comparison_5.md
```

Current summary:

| Group | eval_loss | BLEU | ROUGE-L | Exact match |
| --- | ---: | ---: | ---: | ---: |
| A | 0.00326 | 1.000 | 1.000 | 1.000 |
| B | 0.00772 | 1.000 | 1.000 | 1.000 |
| C | 0.04614 | 0.927 | 0.959 | 0.750 |
| D | 0.00453 | 1.000 | 1.000 | 1.000 |

The main interpretation is that A has the most stable convergence. C shows that disrupting field order damages factual mapping. B and D can fit the small template dataset, but their higher loss suggests weaker training stability than A.

## What Is Tracked in Git

Tracked:

- source code under `src/`
- scripts under `scripts/`
- tests under `tests/`
- curated sample data under `data/sample/`
- experiment result tables and Markdown summaries under `exp/**/results/`
- paper and planning notes such as `Experiment_Plan_CN.md` and `exp/paper_draft_cn.md`
- lightweight plots and CSVs under `outputs/loss_curves/`

Ignored:

- virtual environments
- Python caches
- local logs and temporary files
- Hugging Face model checkpoints
- merged model weights
- LoRA adapter weights
- optimizer/scheduler states
- training output directories except selected lightweight result artifacts

This keeps the repository reproducible without pushing large model files to GitHub.

## Tests

```bash
python -m pytest
```

The current tests focus on data normalization and linearization behavior.

## Notes on Scope

This repository is a proof of concept. It demonstrates that a carefully designed structured input can make a lightweight probability-based NLP generation model viable for football commentary. It does not claim to solve full broadcast commentary, long-horizon tactical understanding, or robust perception from raw video.

Future work can add:

- larger and less templated datasets
- field coverage and factual consistency metrics
- longer temporal windows
- model-size comparisons
- real tracking-data feature extraction
- text-to-speech integration for game presentation
