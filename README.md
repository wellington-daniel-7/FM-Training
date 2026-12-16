# FM-Training: PRAGMA-style foundation model for banking event sequences

An implementation of the approach in *PRAGMA: Revolut Foundation Model* (arXiv:2604.08649), set
up for the multi-table **10k bank dataset** in S3. The pipeline reads the tables, builds
leakage-free customer records, pre-trains the model with masked modelling, fine-tunes it
with LoRA, and saves every artifact: transformed data, tokeniser, models, loss curves, metrics
and predictions. Each finished run is pushed to the artifacts repo.

```
S3 / local tables ─► preprocess ─────────► pre-train ─────────────► fine-tune / evaluate ─► artifacts
 customer_profile     records per           masked modelling         linear probe           artifacts/<run_id>/
 txn_event            customer x date       Profile, Event and       LoRA                   .tar.gz, S3
 interaction_event    key/value/time        History encoders         from scratch           GitHub artifacts repo
 session, ...         tokens, BPE           Muon + AdamW, bf16       hand-crafted baseline
```

This is a reference implementation, not Revolut's code.

---

## Train on the Windows GPU VM

```powershell
git clone https://github.com/wellington-daniel-7/FM-Training.git
cd FM-Training
powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_vm.ps1     # CUDA PyTorch, deps, checks

# AWS session credentials (PowerShell syntax), unless the VM has an IAM role
$env:AWS_ACCESS_KEY_ID = "..."; $env:AWS_SECRET_ACCESS_KEY = "..."; $env:AWS_SESSION_TOKEN = "..."

powershell -ExecutionPolicy Bypass -File scripts\train_on_vm.ps1
```

* The data path defaults to
  `s3://ld-paypalb1-data-448049797912/Learning and Development/Batches/batch3_data_10k`. To train
  from a downloaded copy, add `-Source "$HOME\Desktop\batch3_data_10k"`.
* Override any setting with `-Extra`, e.g. `-Extra "--set","bank10k.task=fraud"`.
* If the GPU runs out of memory, lower `pretrain.events_per_batch` / `finetune.events_per_batch`.
* `setup_gpu_vm.ps1 -CudaTag cu126` (or another tag) picks a different CUDA build of PyTorch.
* Linux VMs: `bash scripts/setup_gpu_vm.sh`, then `RAW=... bash scripts/train_on_vm.sh`.

**`configs/gpu.yaml` is the training config.** Every value can be overridden with
`--set key.sub=value`.

---

## How the 10k dataset becomes training records (`pragma/sources/bank10k.py`)

* **Records.** Each customer is scored at every date in `bank10k.eval_dates`. Each
  (customer, date) pair is one record, `CIN...@2027-01-01`.
* **Inputs: only what was known before the date.**
  * **Events** come from `txn_event`, `interaction_event`, `session`, `product_event`,
    `product_snapshot`, `customer_snapshot`, the collections tables and the fraud tables.
    Only rows dated before the evaluation date are used; transactions must also have
    `record_available_timestamp` before it. Per source, the most recent `source_caps[...]`
    rows are kept, then the most recent `preprocess.max_events` overall.
  * **Event tokens.** Each event becomes `[EVT]`, then a `type` token naming the source, then
    one key-value token per non-null column. Ids, hashes and masked account numbers are
    dropped. Merchants get their MCC from `merchant/merchants.parquet`. Other dates inside a
    row become "days relative to the event".
  * **Profile** = `customer_profile` plus the latest `customer_snapshot` before the date.
    `relationship_open_date`, `acc_cre_ts` and `kyc_last_review_date` are life-long events
    whose time since is encoded with RoPE.
  * **Fields that are only known later are never used as inputs.** This covers a
    collections case's promise and arrangement fields, a fraud alert's case outcome, and
    `customer_is_active`. The dated snapshot tables carry that information as it becomes known.
* **Label** (`bank10k.task`): the outcome within `horizon_days` after the date.
  * `collections`: a collections case is opened.
  * `fraud`: an alert is escalated to a fraud case.
  * `delinquency30`: any product reaches 30+ days past due.
* **Eligibility.** The relationship must be open at the date. For `collections` and
  `delinquency30`, customers already 30+ days past due are left out.
* **Splits.** Train, validation and test are split by a hash of `customer_id`, so all records
  of one customer are in the same split.
* **Speed and memory.** Tables are processed shard by shard (`c0120000`, ...). Encoding is
  vectorised, and the per-record event windows are cached as Parquet.

`tests/test_bank10k.py` runs this on fake tables with the exact same columns and types
(`scripts/make_fake_bank10k.py`). It checks that no input is dated on or after the evaluation
date, that transaction availability is respected, that labels match an independent
recomputation from the raw tables, and that customers don't cross splits.

## Paper components

| Paper | Here |
|---|---|
| Key / value / time tokenisation; numbers -> percentile buckets + zero bucket | `tokenizer.py` |
| Trained BPE for free-text fields | HuggingFace `tokenizers` BPE trained on the training data's text values; columns with more than `text_card_threshold` distinct strings are treated as text |
| Profile State, Event and History encoders; `[USR]` / `[EVT]` tokens; RoPE over time; calendar features | `model.py` |
| Sequence packing with varlen attention | All three encoders run on packed, padding-free token buffers. Attention uses the `flash-attn` varlen kernel when installed (CUDA + bf16), else an exact PyTorch fallback with identical results (`tests/test_model.py`) |
| Dynamic batching with a fixed budget | `events_per_batch`, with histories grouped by length |
| MLM: token 15 %, event 10 %, key 10 %, `[UNK]` input dropout, head on [token, EVT, USR] | `train.py` |
| Muon + AdamW, bf16 mixed precision | `optim.py`: Muon on the Transformer blocks' weight matrices (`torch.optim.Muon`, or a reference implementation on older PyTorch), AdamW on the rest; warm-up + cosine schedule |
| PRAGMA-S sizes (10M) | `configs/gpu.yaml` (M and L are config changes: `model.*`) |
| Linear probe on `[USR]` + last `[EVT]`; LoRA (rank 8, alpha 8) on QKV/MLP; from-scratch comparison | `pipeline.py` |

Two things differ from the paper:
* `max_events` is 256 (the paper uses 6,500 on much longer histories). Raise it if memory allows.
* `flash-attn` has no official Windows wheels. Without it, packing still removes all padding
  compute outside attention, but attention runs through the exact fallback. The run log says
  which backend was used.

---

## Artifacts

Every run writes `artifacts/<run_id>/` and packs it into `artifacts/<run_id>.tar.gz`:

```
config.yaml  manifest.json  logs/pipeline.log
data/      tokenizer.json (vocab, buckets, BPE model), encoded.npz, splits.json, stats.json,
           records.csv (record id, customer, date, split, label), baseline_features.npz,
           embeddings.npz, events/ and profile/ (per-record windows as Parquet)
models/    pretrained.pt, checkpoints/pretrain_epochNNN.pt, lora_classifier.pt, lora_adapters.pt,
           scratch_classifier.pt, probe_logreg.joblib, baseline_logreg.joblib
metrics/   pretrain_steps.csv, pretrain_epochs.csv, finetune_*_epochs.csv, results.json
plots/     pretrain_loss.png, finetune_loss.png, roc_pr_test.png
predictions/test_predictions.csv
```

With `artifacts.s3_uri` set, the folder and archive are also uploaded to S3.

## Artifacts repo

At the end of each run the pipeline pushes the run to
[ujjwalps/FM-Training-Team3-Wellington](https://github.com/ujjwalps/FM-Training-Team3-Wellington)
(`publish.github_repo`). Each run goes under `runs/<run_id>/`, and the README there gets a
table of all runs' results. Models, `.npz` files and plots go through Git LFS.

Row-level data (`data/*.npz`, `data/events/`, `data/profile/`, `records.csv`) is **not pushed**
unless `publish.include_data: true`. It holds per-customer records.

To publish a run by hand: `python -m pragma.publish artifacts/<run_id> --repo <url>`. Pushing
uses the VM's git credentials (Git Credential Manager, `gh auth login`, or `GITHUB_TOKEN`).

---

## Other data: the generic format

`data.format: generic` reads `events/` (user_id, event_time, event_type, attributes JSON),
`profiles/` and `labels/`. See `pragma/data.py`. To try it on dummy data:
`python scripts/make_dummy_data.py --out data/raw` and then
`python -m pragma.pipeline --config configs/quick.yaml`.

## Tests

`pip install -r requirements-dev.txt` and then `pytest`. The tests cover the generic pipeline
against mocked S3, publishing to a local Git LFS remote, bank10k leakage, labels and splits,
packed attention, BPE and Muon. CI runs them on every push.

## Code layout

```
pragma/
  sources/bank10k.py  10k dataset -> records (windows, labels, eligibility, vectorised encoding)
  data.py             generic raw tables -> per-user records
  tokenizer.py        key / value / time tokeniser with trained BPE
  dataset.py          arrays, budgeted length-bucketed batching
  model.py            packed varlen encoders, RoPE over time, LoRA, checkpoints
  optim.py            Muon + AdamW, schedule
  train.py            masking, pre-training, fine-tuning
  baseline.py, plots.py, storage.py (local / S3), publish.py (artifacts repo), pipeline.py (CLI)
configs/gpu.yaml      training config (10k dataset, PRAGMA-S, paper settings)
scripts/              setup_gpu_vm.ps1 / train_on_vm.ps1 (Windows), .sh (Linux),
                      make_fake_bank10k.py, make_dummy_data.py, release_notes.py
```
