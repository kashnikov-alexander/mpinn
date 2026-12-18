"""Утилиты ввода-вывода: безопасный экспорт в CSV и сериализация моделей Equinox (.eqx)."""

from __future__ import annotations
import csv
from pathlib import Path
import equinox as eqx
import jax
import numpy as np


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
    if not (append and file_exists):
        fieldnames = list(cleaned.keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(cleaned)
        return

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        old_fields = list(reader.fieldnames or [])
        old_rows = list(reader)

    new_keys = [k for k in cleaned if k not in old_fields]
    if not new_keys:
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=old_fields)
            writer.writerow({k: cleaned.get(k, "") for k in old_fields})
        return

    merged_fields = old_fields + new_keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=merged_fields)
        writer.writeheader()
        for row in old_rows:
            writer.writerow({k: row.get(k, "") for k in merged_fields})
        writer.writerow({k: cleaned.get(k, "") for k in merged_fields})


def save_model(path: str | Path, model: eqx.Module) -> None:
    """Сохраняет веса модели Equinox в .eqx файл (с авто-созданием директорий)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(str(out_path), model)


def load_model(path: str | Path, template: eqx.Module) -> eqx.Module:
    """Загружает веса модели из .eqx файла по шаблону архитектуры."""
    return eqx.tree_deserialise_leaves(str(path), template)
