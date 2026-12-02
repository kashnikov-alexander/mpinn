"""Утилиты ввода-вывода: безопасный экспорт в CSV и сериализация моделей Equinox (.eqx)."""

from __future__ import annotations
import csv
from pathlib import Path
import equinox as eqx
import jax
import numpy as np

from ..core.data import MultiDomainData, TrainConfig


def _to_scalar(val):
    """Приводит JAX/NumPy массивы к стандартным типам Python для записи в CSV."""
    if isinstance(val, (jax.Array, np.ndarray)):
        arr = np.asarray(val)
        return float(arr.item()) if arr.size == 1 else str(arr.tolist())
    return val


def save_results_to_csv(
    results: dict,
    csv_path: str | Path = "results.csv",
    append: bool = True,
) -> None:
    """Сохраняет словарь результатов в CSV с автоматическим выравниванием колонок по заголовку файла."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = {k: _to_scalar(v) for k, v in results.items()}

    file_exists = path.exists() and path.stat().st_size > 0
    mode = "a" if (append and file_exists) else "w"

    if mode == "a":
        with path.open("r", newline="", encoding="utf-8") as f:
            fieldnames = next(csv.reader(f), list(cleaned.keys()))
    else:
        fieldnames = list(cleaned.keys())

    with path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
        writer.writerow({k: cleaned.get(k, "") for k in fieldnames})


def save_experiment(
    model,
    data: MultiDomainData,
    cfg: TrainConfig,
    metrics: dict[str, float],
    training_time_sec: float,
    csv_path: str | Path,
    model_path: str | Path | None = None,
) -> None:
    """Автоматически собирает паспорт эксперимента из TrainConfig, MultiDomainData и метрик в CSV."""
    row = {
        "experiment_name": cfg.experiment_name,
        "geometry_type": cfg.geometry_type,
        "bc_type": cfg.bc_type,
        "n_epochs": cfg.n_epochs,
        "batch_size": cfg.batch_size if cfg.batch_size is not None else "full",
        "training_time_sec": round(float(training_time_sec), 3),
        "arch": cfg.arch,
        "activation": cfg.activation,
        "optimizer": cfg.optimizer,
        "lr_info": cfg.lr_info,
        "colloc_points": sum(len(x) for x in data.colloc),
        "if_points": sum(len(iface.points) for iface in data.interfaces),
        "bc_points": sum(len(bc.points) for bcs in data.bcs for bc in bcs),
        "rl2": metrics.get("rl2", ""),
        "max_error": metrics.get("max_error", ""),
        "mae": metrics.get("mae", ""),
        "rmse": metrics.get("rmse", ""),
        "mse": metrics.get("mse", ""),
        "mape": metrics.get("mape", ""),
        "weights": tuple(round(float(w), 5) for w in model.weights),
    }
    save_results_to_csv(row, csv_path=csv_path, append=True)
    if model_path is not None:
        save_model(model_path, model)


def save_model(path: str | Path, model: eqx.Module) -> None:
    """Сохраняет веса модели Equinox в .eqx файл (с авто-созданием директорий)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(str(out_path), model)


def load_model(path: str | Path, template: eqx.Module) -> eqx.Module:
    """Загружает веса модели из .eqx файла по шаблону архитектуры."""
    return eqx.tree_deserialise_leaves(str(path), template)
