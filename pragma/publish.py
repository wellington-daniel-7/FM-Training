"""Publish a run's artifacts to a GitHub repository (Git LFS for large files).

    python -m pragma.publish artifacts/<run_id> \
        --repo https://github.com/ujjwalps/FM-Training-Team3-Wellington.git

Layout in the artifacts repo:
    README.md                 table of all runs with their test metrics (regenerated)
    runs/<run_id>/            config, manifest, logs, models, metrics, plots, predictions,
                              data/{tokenizer,splits,stats}.json
                              (+ the rest of data/ only with --include-data)

Authentication uses the machine's own git credentials (SSH key, `gh auth login`, or a
credential helper). With an https URL, GITHUB_TOKEN in the environment is used if set.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

LFS_PATTERNS = ["*.pt", "*.joblib", "*.npz", "*.gz", "*.png", "*.parquet"]
# Row-level transformed data: kept out of GitHub unless asked for (size and privacy).
DATA_KEEP = {"data/tokenizer.json", "data/splits.json", "data/stats.json"}
GITHUB_FILE_LIMIT = 100 * 1024 * 1024  # GitHub rejects plain files over 100 MB


def _git(args, cwd, quiet=False):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).replace(os.environ.get("GITHUB_TOKEN", "\0"), "***")
        raise RuntimeError(f"git {args[0]} failed: {msg.strip()}")
    return r.stdout.strip()


def _auth_url(url):
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://github.com/"):
        return url.replace("https://", f"https://x-access-token:{token}@", 1)
    return url


def _results_table(repo_dir):
    rows = []
    for res in sorted((repo_dir / "runs").glob("*/metrics/results.json")):
        run = res.parent.parent.name
        r = json.loads(res.read_text())
        for method, s in r["test"].items():
            rows.append(f"| {run} | {method} | {s['roc_auc']:.3f} | {s['pr_auc']:.3f} | "
                        f"{s['rel_roc_auc']:+.1%} | {s['rel_pr_auc']:+.1%} |")
    head = ("| run | method | ROC-AUC | PR-AUC | rel ROC | rel PR |\n"
            "|---|---|---|---|---|---|\n")
    return head + "\n".join(rows) if rows else "_No runs with results yet._"


def _write_readme(repo_dir):
    runs = sorted(p.name for p in (repo_dir / "runs").iterdir() if p.is_dir())
    text = f"""# FM training artifacts

Artifacts of PRAGMA-style foundation-model training runs, one folder per run under `runs/`.
Large files (`.pt`, `.joblib`, `.npz`, `.gz`, `.png`) are stored with **Git LFS**: run
`git lfs install` before cloning to get the real files.

Each run folder holds `config.yaml`, `manifest.json`, `logs/`, `models/` (pre-trained backbone,
epoch checkpoints, LoRA classifier and adapters, scratch classifier, probes), `metrics/`
(loss histories and `results.json`), `plots/` (loss curves, ROC/PR) and `predictions/`.

Load a model:

```python
from pragma.model import load_pretrained          # from the training code repo
model = load_pretrained("runs/<run_id>/models/pretrained.pt")
```

## Test results (relative = x / hand-crafted baseline - 1)

{_results_table(repo_dir)}

## Runs

""" + "\n".join(f"- [`{r}`](runs/{r}/)" for r in runs) + "\n"
    (repo_dir / "README.md").write_text(text)


def publish(run_dir, repo, branch="main", include_data=False, workdir=None, use_lfs=True, log=print):
    run_dir = Path(run_dir).resolve()
    if not (run_dir / "manifest.json").exists():
        raise FileNotFoundError(f"{run_dir} is not a finished run (no manifest.json)")
    if use_lfs:
        try:
            subprocess.run(["git", "lfs", "version"], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError("git-lfs is not installed (e.g. `sudo apt-get install git-lfs`)")
    tmp = None
    if workdir is None:
        tmp = tempfile.mkdtemp(prefix="fm-artifacts-")
        workdir = tmp
    repo_dir = Path(workdir) / "repo"
    try:
        env_url = _auth_url(repo)
        if (repo_dir / ".git").exists():
            _git(["fetch", "origin"], repo_dir)
        else:
            log(f"Cloning {repo}")
            subprocess.run(["git", "clone", env_url, str(repo_dir)], check=True, capture_output=True,
                           env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
        has_commits = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir,
                                     capture_output=True).returncode == 0
        remote_has_branch = bool(_git(["ls-remote", "--heads", "origin", branch], repo_dir))
        if remote_has_branch:
            _git(["checkout", "-B", branch, f"origin/{branch}"], repo_dir)
        elif not has_commits:
            _git(["checkout", "--orphan", branch], repo_dir)
        else:
            _git(["checkout", "-B", branch], repo_dir)
        if use_lfs:
            _git(["lfs", "install", "--local"], repo_dir)
            for pat in LFS_PATTERNS:
                _git(["lfs", "track", pat], repo_dir)

        dest = repo_dir / "runs" / run_dir.name
        if dest.exists():
            shutil.rmtree(dest)
        copied, skipped, total = 0, [], 0
        for f in sorted(run_dir.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(run_dir).as_posix()
            if rel.startswith("data/") and rel not in DATA_KEEP and not include_data:
                skipped.append(rel)
                continue
            if not use_lfs and f.stat().st_size > GITHUB_FILE_LIMIT:
                raise RuntimeError(f"{rel} is over 100 MB: GitHub needs Git LFS for it")
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest / rel)
            copied += 1
            total += f.stat().st_size
        _write_readme(repo_dir)

        _git(["add", "-A"], repo_dir)
        if not _git(["status", "--porcelain"], repo_dir):
            log("Nothing changed in the artifacts repo.")
            return None
        has_identity = subprocess.run(["git", "config", "--get", "user.name"], cwd=repo_dir,
                                      capture_output=True).returncode == 0
        if not has_identity:
            _git(["config", "user.name", "fm-training-bot"], repo_dir)
            _git(["config", "user.email", "fm-training-bot@users.noreply.github.com"], repo_dir)
        _git(["commit", "-m", f"Add artifacts for run {run_dir.name}"], repo_dir)
        sha = _git(["rev-parse", "--short", "HEAD"], repo_dir)
        log(f"Pushing {copied} files ({total / 1e6:.1f} MB) as {sha} to {repo} [{branch}]")
        _git(["push", "-u", env_url, f"HEAD:{branch}"], repo_dir)
        if skipped:
            log(f"Not pushed (row-level data, {len(skipped)} files; use --include-data to add)")
        return sha
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--repo", required=True, help="artifacts repo URL (https or ssh)")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--include-data", action="store_true",
                    help="also push encoded.npz, users.jsonl.gz and embeddings.npz")
    ap.add_argument("--no-lfs", action="store_true", help="plain git (only for small files)")
    ap.add_argument("--workdir", default=None, help="keep the artifacts clone here between runs")
    a = ap.parse_args(argv)
    publish(a.run_dir, a.repo, a.branch, a.include_data, a.workdir, not a.no_lfs)


if __name__ == "__main__":
    main()
