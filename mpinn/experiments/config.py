"""Декларативные конфигурации экспериментов и ленивый генератор сетки гиперпараметров."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
import itertools
from typing import Any

import equinox as eqx
import jax
import optax

from ..models.nn import MLP
from ..phys.losses import Loss, StandardLoss
from ..plotting.diagnostics import LossIndices


@dataclass(frozen=True)
class PlotConfig:
    """Настройки автоматической визуализации результатов эксперимента."""
    history: bool = True
    slice_1d: bool = False
    slices_3d: bool = False
    surfaces_3d: bool = False
    error_3d: bool = False
    show: bool = True

    # Заголовки графиков на русском языке
    title_history: str = "Динамика функции потерь"
    title_slice_1d: str = "Радиальный срез поля температуры"
    title_slices_3d: str = "3D ортогональные срезы температуры"
    title_surfaces_3d: str = "3D распределение температуры"
    title_error_3d: str = "3D распределение абсолютной ошибки"

    # Параметры 1D-разреза
    slice_intervals: tuple[tuple[float, float], ...] = ()
    slice_axis: int = 0
    slice_fixed_coords: tuple[float, ...] = (0.0,)
    slice_xlabel: str = "x, м"
    domain_names: tuple[str, ...] | None = None

    # Параметры 3D-визуализации
    cutaway: str | Callable | None = "quarter"
    surface_resolution: int = 100
    slice_coords_3d: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ExperimentConfig:
    """Неизменяемая декларативная спецификация вычислительного эксперимента."""
    # Параметры эксперимента
    geometry_type: str
    bc: str
    lams: tuple
    chunk_size: int
    log_every_chunks: int

    # Гиперпараметры метода
    archs: tuple[tuple[int, int], ...]
    activation: Callable
    weights: tuple[float, ...]
    loss_fn: Loss
    epochs: int
    lbfgs_steps: int
    lr_init: float
    lr_end: float
    grad_clip_norm: float

    # Дополнительные настройки модели и фабрик
    exact_fn: Callable | None = None
    net_cls: type[eqx.Module] = MLP
    loss_labels: LossIndices | Mapping[str, int] | Sequence[str] | None = None
    seed: int = 43
    model_factory: Callable[[Any, "ExperimentConfig"], eqx.Module] | None = None
    optimizer_factory: Callable[["ExperimentConfig"], optax.GradientTransformation] | None = None

    # Параметры экспорта и расширения
    save_csv: bool = False
    save_plots: bool = False
    csv_dir: str = "csv_results"
    images_dir: str = "images"
    plots: PlotConfig = field(default_factory=PlotConfig)
    extra: tuple[tuple[str, Any], ...] = ()

    @property
    def extra_dict(self) -> dict[str, Any]:
        """Возвращает дополнительные параметры `extra` в виде словаря."""
        return dict(self.extra)

    def with_updates(self, **kwargs: Any) -> "ExperimentConfig":
        """Возвращает обновлённую копию конфига (неизвестные поля сохраняются в `extra`)."""
        known = {f.name for f in fields(self)}
        direct: dict[str, Any] = {}
        extra_map = dict(self.extra)
        for k, v in kwargs.items():
            if k in known:
                direct[k] = v
            else:
                extra_map[k] = v
        direct["extra"] = tuple(extra_map.items())
        return replace(self, **direct)


def iter_grid(
    base_cfg: ExperimentConfig,
    param_grid: Mapping[str, Sequence[Any]],
) -> Iterator[ExperimentConfig]:
    """Ленивый генератор конфигураций для Grid Search (без предварительной материализации списка)."""
    keys = tuple(param_grid.keys())
    values_lists = tuple(param_grid[k] for k in keys)

    for idx, combo in enumerate(itertools.product(*values_lists)):
        updates = dict(zip(keys, combo))
        if "seed" not in updates:
            updates["seed"] = base_cfg.seed + idx
        yield base_cfg.with_updates(**updates)

