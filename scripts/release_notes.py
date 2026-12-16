"""Print a short Markdown summary of a run's test results (used for GitHub Release notes).

    python scripts/release_notes.py artifacts/<run_id>
"""

import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
res = json.loads((run_dir / "metrics" / "results.json").read_text())
print(f"Run `{run_dir.name}`, test set n={res['n_test']} (positive rate {res['test_positive_rate']:.1%})\n")
print("| method | ROC-AUC | PR-AUC | rel ROC | rel PR |\n|---|---|---|---|---|")
for name, s in res["test"].items():
    print(f"| {name} | {s['roc_auc']:.3f} | {s['pr_auc']:.3f} | {s['rel_roc_auc']:+.1%} | {s['rel_pr_auc']:+.1%} |")
