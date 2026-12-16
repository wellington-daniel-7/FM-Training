"""Loss curves and evaluation plots, saved as PNG."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402


def _smooth(x, w=25):
    x = np.asarray(x, float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def plot_pretrain(step_hist, epoch_hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    steps = [r["step"] for r in step_hist]
    loss = [r["loss"] for r in step_hist]
    ax[0].plot(steps, loss, color="#bbb", lw=0.6, label="train (per step)")
    s = _smooth(loss)
    ax[0].plot(steps[len(steps) - len(s):], s, color="#1f6feb", lw=1.8, label="train (smoothed)")
    steps_per_epoch = max(1, len(step_hist) // max(1, len(epoch_hist)))
    ep_x = [r["epoch"] * steps_per_epoch for r in epoch_hist]
    ax[0].plot(ep_x, [r["val_loss"] for r in epoch_hist], "o-", color="#d1242f", label="validation")
    ax[0].set(title="Masked-modelling loss", xlabel="step", ylabel="cross-entropy")
    ax[0].legend(frameon=False)
    ax[1].plot([r["epoch"] for r in epoch_hist], [r["train_acc"] for r in epoch_hist], "o-",
               color="#1f6feb", label="train")
    ax[1].plot([r["epoch"] for r in epoch_hist], [r["val_acc"] for r in epoch_hist], "o-",
               color="#d1242f", label="validation")
    ax[1].set(title="Masked-token accuracy", xlabel="epoch", ylabel="accuracy")
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_finetune(histories, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    colors = ["#1f6feb", "#8250df", "#1a7f37", "#bf8700"]
    for (name, h), c in zip(histories.items(), colors):
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [r["train_loss"] for r in h], "-", color=c, label=f"{name} train")
        ax[0].plot(ep, [r["val_loss"] for r in h], "--", color=c, label=f"{name} val")
        ax[1].plot(ep, [r["val_roc_auc"] for r in h], "o-", color=c, label=name)
    ax[0].set(title="Fine-tuning loss", xlabel="epoch", ylabel="binary cross-entropy")
    ax[1].set(title="Validation ROC-AUC", xlabel="epoch", ylabel="ROC-AUC")
    for a in ax:
        a.legend(frameon=False)
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc_pr(y, preds, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, label=name)
        ax[1].plot(rec, prec, label=name)
    ax[0].plot([0, 1], [0, 1], ":", color="#999")
    ax[1].axhline(np.mean(y), ls=":", color="#999")
    ax[0].set(title="ROC curve (test)", xlabel="false positive rate", ylabel="true positive rate")
    ax[1].set(title="Precision-recall curve (test)", xlabel="recall", ylabel="precision")
    for a in ax:
        a.legend(frameon=False, fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
