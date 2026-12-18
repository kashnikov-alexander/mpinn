"""Графики диагностики обучения (динамика общей функции потерь и её составляющих)."""

from __future__ import annotations
import os
import matplotlib.pyplot as plt
import numpy as np
from collections.abc import Sequence
from typing import NamedTuple

_LOSS_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2")

class LossIndices(NamedTuple):
    """Неизменяемая карта стандартных индексов слагаемых функции потерь."""
    PDE: int = 0
    BC1: int = 1
    BC2: int = 2
    BC3: int = 3
    if_T: int = 4
    if_flux: int = 5


DEFAULT_LOSS_LABELS = LossIndices()


def plot_loss_history(
    history,
    labels: LossIndices | dict[str, int] | Sequence[str] | None = None,
    title: str = "Динамика функции потерь",
    save_path: str | None = None,
    figsize: tuple[float, float] = (10, 5),
    show: bool = True,
):
    """Отрисовка истории обучения (поддерживает словарь `history` из `fit` и 2D-массив `loss_components`)."""
    raw_labels = DEFAULT_LOSS_LABELS if labels is None else labels
    if hasattr(raw_labels, "_asdict"):
        comp_items = list(raw_labels._asdict().items())
    elif isinstance(raw_labels, dict):
        comp_items = list(raw_labels.items())
    else:
        comp_items = [(name, idx) for idx, name in enumerate(raw_labels)]

    fig, ax = plt.subplots(figsize=figsize)

    if isinstance(history, dict):
        steps = np.asarray(history.get("steps", np.arange(len(history["total_loss"]))))
        total = np.asarray(history["total_loss"])
        ax.semilogy(steps, np.maximum(total, 1e-16), label="Total Loss", linewidth=2.0, color="black")
        comps = history.get("loss_components")
        if comps is not None:
            comps_np = np.asarray(comps)
            for name, idx in comp_items:
                if idx < comps_np.shape[1] and np.any(comps_np[:, idx] > 0):
                    ax.semilogy(steps, np.maximum(comps_np[:, idx], 1e-16), label=name, alpha=0.85)
    else:
        arr = np.asarray(history)
        steps = np.arange(1, len(arr) + 1)
        if arr.ndim == 1:
            ax.semilogy(steps, np.maximum(arr, 1e-16), label="Total Loss", linewidth=2.0)
        else:
            for name, idx in comp_items:
                if idx < arr.shape[1] and np.any(arr[:, idx] > 0):
                    ax.semilogy(steps, np.maximum(arr[:, idx], 1e-16), label=name, alpha=0.85)

    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Значение функции потерь")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax


def plot_caml_offsets(
    model,
    domain_names: tuple[str, ...] | list[str] | None = None,
    title: str = "Динамика константных сдвигов C_m (CAML)",
    save_path: str | None = None,
    figsize: tuple[float, float] = (9, 4.2),
    show: bool = True,
):
    """Отрисовка траектории константных сдвигов C_0, ..., C_{M-1} из CAMLWrapper."""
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
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax