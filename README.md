# pragma-banking

A small, working implementation of a **PRAGMA-style foundation model for banking event
sequences** (after Revolut's *PRAGMA: Revolut Foundation Model*, arXiv:2604.08649).

The pipeline reads raw tables from **S3**, preprocesses them, pre-trains the model with
masked modelling, fine-tunes it on a labelled task, and saves **every artifact**: transformed
data, tokeniser, model checkpoints, loss histories, plots, predictions and metrics. All of
these go to a local run folder, a `.tar.gz` archive, and (optionally) back to S3.

```
S3 raw tables ──► preprocess ──► pre-train (masked modelling) ──► fine-tune / evaluate ──► artifacts
 events/            tokeniser       Profile, Event and History         linear probe            local folder
 profiles/          encoded arrays  encoders                           LoRA                    .tar.gz
 labels/            splits                                             from scratch            S3
                                                                       hand-crafted baseline
```

> This is a reference implementation, not Revolut's code. On the bundled dummy
> data, PRAGMA does **not** beat the simple hand-crafted baseline. Treat it as a working
> skeleton to scale up and tune on real data.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt        # or: pip install -e ".[dev]"

# 1. make some dummy raw data (local folder or s3://)
python scripts/make_dummy_data.py --out data/raw --users 3000 --labelled 1500

# 2. run everything (about 1 min on a laptop CPU with the quick config)
python -m pragma.pipeline --config configs/quick.yaml
```

### With S3

```bash
export AWS_PROFILE=...                     # or AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, or an IAM role
python scripts/make_dummy_data.py --out s3://YOUR-BUCKET/pragma/raw    # only if you want dummy data there

python -m pragma.pipeline \
  --set data.source=s3://YOUR-BUCKET/pragma/raw \
  --set artifacts.s3_uri=s3://YOUR-BUCKET/pragma/artifacts
```

`AWS_ENDPOINT_URL` works too, for MinIO or LocalStack. Any config value can be overridden
with `--set key.sub=value`, and you can stack config files: `--config a.yaml --config b.yaml`.

### Running stages separately

```bash
python -m pragma.pipeline --stages preprocess --run-id exp1
python -m pragma.pipeline --stages pretrain   --run-id exp1
python -m pragma.pipeline --stages finetune   --run-id exp1
```

---

## Raw data format

Put one or more `.parquet` or `.csv` files under each prefix of `data.source`:

| table | columns |
|---|---|
| `events/` | `user_id`, `event_time` (unix seconds or datetime), `event_type`, and **either** `attributes` (a JSON object of key–value pairs) **or** any other columns (nulls are skipped) |
| `profiles/` *(optional)* | `user_id`, `evaluation_time` (optional; later events are dropped to avoid leakage), any attributes (`plan`, `region`, `balance` …), and `lifelong_<name>` timestamps of first occurrences |
| `labels/` *(optional)* | `user_id`, `label` (0/1); needed for fine-tuning |

Numbers become percentile buckets, low-cardinality strings become one token each, and
high-cardinality strings (more than `preprocess.text_card_threshold` unique values) are split
into sub-word pieces.

Users **without** a label are used for pre-training only. Labelled users are split into
train, validation and test. Pre-training never sees the validation or test users.

---

## Artifacts

Every run writes `artifacts/<run_id>/`:

```
config.yaml                       resolved config of this run
manifest.json                     every file with its size
logs/pipeline.log
data/
  tokenizer.json                  vocabulary, numeric bucket boundaries, field kinds
  encoded.npz                     transformed model inputs (token ids, positions, times) + user_ids
  users.jsonl.gz                  cleaned per-user records (profile + time-sorted events)
  splits.json                     pretrain / task train / val / test indices
  stats.json                      dataset statistics
  embeddings.npz                  frozen PRAGMA embedding for every user
models/
  pretrained.pt                   pre-trained backbone (state_dict + vocab size + model config)
  checkpoints/pretrain_epochNNN.pt
  lora_classifier.pt              backbone + LoRA + head, ready for inference
  lora_adapters.pt                only the LoRA matrices + head (small; apply on pretrained.pt)
  scratch_classifier.pt           same architecture trained from scratch
  probe_logreg.joblib             scaler + logistic regression on embeddings
  baseline_logreg.joblib          hand-crafted feature baseline
metrics/
  pretrain_steps.csv              loss / accuracy / lr per step
  pretrain_epochs.csv             train + validation MLM loss & accuracy per epoch
  finetune_lora_epochs.csv
  finetune_scratch_epochs.csv
  results.json                    test ROC-AUC / PR-AUC, absolute and relative to the baseline
plots/
  pretrain_loss.png  finetune_loss.png  roc_pr_test.png
predictions/
  test_predictions.csv            per-user test predictions of every method
```

The run is also packed into `artifacts/<run_id>.tar.gz`. If `artifacts.s3_uri` is set, the folder
and the archive are uploaded to `s3://…/<run_id>/`.

### Loading saved objects

```python
from pragma.model import load_pretrained
from pragma.tokenizer import Tokeniser
model = load_pretrained("artifacts/<run_id>/models/pretrained.pt")
tok = Tokeniser.load("artifacts/<run_id>/data/tokenizer.json")
```

---

## Training on a GPU VM

```bash
# on the VM
git clone https://github.com/wellington-daniel-7/FM-Training.git && cd FM-Training
bash scripts/setup_gpu_vm.sh          # git-lfs, venv, CUDA PyTorch, checks GPU / AWS / GitHub
gh auth login                         # or an SSH key: needed to push artifacts

tmux new -s train                     # keeps running if SSH drops
RAW=s3://YOUR-BUCKET/pragma/raw \
ARTIFACTS_S3=s3://YOUR-BUCKET/pragma/artifacts \
bash scripts/train_on_vm.sh           # extra overrides go at the end, e.g. --set pretrain.epochs=30
```

`configs/gpu.yaml` uses the paper's PRAGMA-S sizes (d=192, 5 event layers, ~10M params),
bf16 mixed precision, and dynamic batching with a fixed event budget (`events_per_batch`).
If you run out of GPU memory, lower `events_per_batch` or `preprocess.max_events`.

The VM needs S3 read access to `RAW` (an IAM role on the VM is the easiest way) and write access
to `ARTIFACTS_S3` if you set it.

## Artifacts repo

At the end of each run the pipeline pushes the run folder to
**[ujjwalps/FM-Training-Team3-Wellington](https://github.com/ujjwalps/FM-Training-Team3-Wellington)**
(`publish.github_repo`):

```
README.md                  results table of all runs (regenerated on every push)
runs/<run_id>/             config, manifest, logs, models, metrics, plots, predictions,
                           data/{tokenizer,splits,stats}.json
```

* Models, `.npz`, `.joblib` and plots go through **Git LFS**. GitHub's free LFS quota is 1 GB
  of storage and bandwidth, so keep an eye on checkpoint sizes, or set
  `artifacts.keep_epoch_checkpoints: false`.
* Row-level transformed data (`encoded.npz`, `users.jsonl.gz`, `embeddings.npz`) is **not pushed
  by default**. It can be large and contains per-customer records, so it stays on the VM and in
  S3. Add it with `--set publish.include_data=true` if your data policy allows it.
* To publish an existing run by hand: `python -m pragma.publish artifacts/<run_id> --repo <url>`.
* Authentication uses the VM's git credentials (`gh auth login`, an SSH URL, or `GITHUB_TOKEN`).

The code repo itself stays small: `artifacts/` and `data/` are git-ignored, and `ci.yml` runs
the tests (dummy data → mocked S3 → full pipeline → artifacts in S3, plus publishing to a
local LFS repo) on every push.

## Code layout

```
pragma/
  storage.py    local / S3 reading, writing and uploading
  data.py       raw tables -> per-user records
  tokenizer.py  key / value / time tokeniser (save/load JSON)
  dataset.py    encoding to arrays, length-bucketed batching
  model.py      Profile State, Event, History encoders; RoPE over time; LoRA; checkpoints
  train.py      masking (token / event / key + [UNK]), pre-training, fine-tuning
  baseline.py   generic hand-crafted baseline and linear probe
  plots.py      loss curves, ROC / PR plots
  pipeline.py   the CLI tying it all together
  publish.py    push a run to the GitHub artifacts repo (Git LFS)
scripts/make_dummy_data.py   synthetic raw tables (local or S3)
scripts/setup_gpu_vm.sh      one-time VM setup
scripts/train_on_vm.sh       S3 -> train -> S3 + artifacts repo
scripts/release_notes.py     Markdown results table for a run
tests/test_pipeline.py       end-to-end tests (moto-mocked S3, publishing to a local LFS repo)
```

## Differences from the paper

* `default.yaml` is a tiny CPU-sized model (d=64). `gpu.yaml` matches PRAGMA-S (~10M); the paper also has M (100M) and L (1B).
* Padded, length-bucketed batches instead of varlen / flash-attention packing. The Event
  Encoder still skips padded events.
* Simple word / 3-character sub-word tokeniser instead of a trained BPE.
* AdamW instead of Muon + AdamW.
* `data.build_users` runs in pandas on one machine. For tens of millions of users, do this
  step in Spark or Athena and write the same per-user layout, sharded.
