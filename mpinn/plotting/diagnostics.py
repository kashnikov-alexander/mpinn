"""Графики диагностики обучения (динамика общей функции потерь и её составляющих)."""

from __future__ import annotations
import os
import matplotlib.pyplot as plt
import numpy as np


_LOSS_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2")


def plot_loss_history(
    history,
    labels: dict[str, int] | None = None,
    title: str = "Динамика функции потерь",
    save_path: str | None = None,
    figsize: tuple[float, float] = (10, 5),
):
    """Отрисовка истории обучения (поддерживает словарь `history` из `fit` и 2D-массив `loss_components`)."""
    import matplotlib.pyplot as plt
    import numpy as np

    default_labels = {
        "loss_pde": 0,
        "loss_bc": 1,
        "loss_dir": 2,
        "loss_neu": 3,
        "loss_rob": 4,
        "loss_if_T": 5,
        "loss_if_flux": 6,
    }
    comp_labels = labels if labels is not None else default_labels

    fig, ax = plt.subplots(figsize=figsize)

    if isinstance(history, dict):
        steps = np.asarray(history.get("steps", np.arange(len(history["total_loss"]))))
        total = np.asarray(history["total_loss"])
        ax.semilogy(steps, np.maximum(total, 1e-16), label="Total Loss", linewidth=2.0, color="black")
        comps = history.get("loss_components")
        if comps is not None:
            comps_np = np.asarray(comps)
            for name, idx in comp_labels.items():
                if idx < comps_np.shape[1] and np.any(comps_np[:, idx] > 0):
                    ax.semilogy(steps, np.maximum(comps_np[:, idx], 1e-16), label=name, alpha=0.85)
    else:
        arr = np.asarray(history)
        steps = np.arange(1, len(arr) + 1)
        if arr.ndim == 1:
            ax.semilogy(steps, np.maximum(arr, 1e-16), label="Total Loss", linewidth=2.0)
        else:
            for name, idx in comp_labels.items():
                if idx < arr.shape[1] and np.any(arr[:, idx] > 0):
                    ax.semilogy(steps, np.maximum(arr[:, idx], 1e-16), label=name, alpha=0.85)

    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Значение функции потерь")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return fig, ax


def plot_caml_offsets(
    model,
    domain_names: tuple[str, ...] | list[str] | None = None,
    title: str = "Динамика константных сдвигов C_m (CAML)",
    save_path: str | None = None,
    figsize: tuple[float, float] = (9, 4.2),
):
    """Отрисовка траектории константных сдвигов C_0, ..., C_{M-1} из CAMLWrapper."""
    import matplotlib.pyplot as plt

    steps, vals = model.offsets_history
    if len(steps) == 0:
        raise ValueError("История сдвигов C пуста: сначала обучите модель через fit(...).")

    names = domain_names or tuple(f"Домен {i} (C_{i})" for i in range(vals.shape[1]))
    fig, ax = plt.subplots(figsize=figsize)
    for i in range(vals.shape[1]):
        ax.plot(steps, vals[:, i], marker="o", markersize=3, linewidth=2.0, label=names[i])

    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Сдвиг C_m, К")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return fig, ax

