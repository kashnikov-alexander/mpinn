"""Вычислительное ядро одиночных экспериментов и ленивого Grid Search."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
import time
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from ..core.callbacks import PrintLogger
from ..core.data import MultiDomainData
from ..core.train import evaluate, fit, fit_lbfgs
from ..models.pinn import MPINN
from ..phys.pde import laplace
from .config import ExperimentConfig, iter_grid


@dataclass(frozen=True)
class RunResult:
    """Неизменяемый контейнер результатов одного вычислительного эксперимента."""
    config: ExperimentConfig
    model: eqx.Module | None
    data: MultiDomainData
    history: dict[str, jax.Array] | None
    metrics: dict[str, float]
    elapsed_sec: float
    status: Literal["ok", "diverged", "error"] = "ok"
    error_msg: str = ""
    run_id: int = 0


def _build_model(data: MultiDomainData, cfg: ExperimentConfig) -> eqx.Module:
    if cfg.model_factory is not None:
        return cfg.model_factory(data, cfg)
    return MPINN.from_data(
        data,
        archs=cfg.archs,
        pde_fn=cfg.extra_dict.get("pde_fn", laplace),
        lams=cfg.lams,
        net_cls=cfg.net_cls,
        activation=cfg.activation,
        weights=cfg.weights,
        loss_fn=cfg.loss_fn,
        key=jax.random.PRNGKey(cfg.seed),
    )


def _build_tx(cfg: ExperimentConfig) -> optax.GradientTransformation:
    if cfg.optimizer_factory is not None:
        return cfg.optimizer_factory(cfg)
    sched = optax.cosine_decay_schedule(
        cfg.lr_init, max(int(cfg.epochs), 1), alpha=float(cfg.lr_end) / max(float(cfg.lr_init), 1e-12)
    )
    return optax.chain(optax.clip_by_global_norm(cfg.grad_clip_norm), optax.adam(sched))


def run_experiment(data: MultiDomainData, cfg: ExperimentConfig, run_id: int = 0) -> RunResult:
    """Выполняет сборку, обучение (Adam + L-BFGS) и оценку метрик одного эксперимента."""
    t0 = time.perf_counter()
    try:
        model = _build_model(data, cfg)
        cbs = [PrintLogger(lambda m, d: evaluate(m, d)[0]["rl2"], "RL2", cfg.log_every_chunks)] if cfg.log_every_chunks > 0 else []
        history = None

        if cfg.epochs > 0:
            model, _, history = fit(model, data, _build_tx(cfg), cfg.epochs, chunk_size=cfg.chunk_size, callbacks=cbs)

        if cfg.lbfgs_steps > 0:
            start = int(history["steps"][-1]) if history is not None else 0
            model, _, h_lbfgs = fit_lbfgs(model, data, n_steps=cfg.lbfgs_steps, start_step=start)
            history = {k: jnp.concatenate([history[k], h_lbfgs[k]]) for k in history} if history is not None else h_lbfgs

        if history is not None:
            jax.block_until_ready(history["total_loss"])

        dt = round(time.perf_counter() - t0, 4)
        metrics, _, _ = evaluate(model, data)
        status: Literal["ok", "diverged", "error"] = "ok" if math.isfinite(metrics.get("rl2", float("nan"))) else "diverged"
        return RunResult(cfg, model, data, history, metrics, dt, status=status, run_id=run_id)
    except Exception as exc:
        dt = round(time.perf_counter() - t0, 4)
        return RunResult(cfg, None, data, None, {}, dt, status="error", error_msg=f"{type(exc).__name__}: {exc}", run_id=run_id)


def iter_grid_runs(
    data_or_factory: MultiDomainData | Callable[[ExperimentConfig], MultiDomainData],
    base_cfg: ExperimentConfig,
    param_grid: Mapping[str, Sequence[Any]],
) -> Iterator[RunResult]:
    """Ленивый генератор запусков по сетке параметров с кэшированием данных и очисткой XLA-кэша."""
    data_fn = data_or_factory if callable(data_or_factory) else (lambda _: data_or_factory)
    cached_data: MultiDomainData | None = None
    last_extra: tuple[tuple[str, Any], ...] | None = None
    last_sig: tuple | None = None

    for idx, cfg in enumerate(iter_grid(base_cfg, param_grid)):
        if cached_data is None or cfg.extra != last_extra:
            cached_data, last_extra = data_fn(cfg), cfg.extra
        data = cached_data

        sig = (cfg.archs, tuple(c.shape for c in data.colloc))
        if last_sig is not None and sig != last_sig:
            jax.clear_caches()
        last_sig = sig

        yield run_experiment(data, cfg, run_id=idx)

