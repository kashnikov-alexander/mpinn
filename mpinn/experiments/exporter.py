"""Внешняя интроспекция результатов эксперимента, запись в CSV и визуализация по флагам."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import jax.numpy as jnp

from ..core.train import predict
from ..plotting.diagnostics import plot_loss_history
from ..plotting.fields import plot_1d_slice, plot_3d_slices, plot_3d_surfaces
from ..utils.io import save_results_to_csv
from .runner import RunResult


def _extract_model_meta(result: RunResult) -> dict:
    """Извлекает метаданные архитектуры и весов из модели и конфигурации без побочных эффектов."""
    cfg = result.config
    model = result.model
    weights = getattr(model, "loss_weights", cfg.weights)
    w_names = ("w_pde", "w_dir", "w_neu", "w_rob", "w_if_T", "w_if_flux")
    w_dict = {name: float(weights[i]) if i < len(weights) else 0.0 for i, name in enumerate(w_names)}

    if model is not None and hasattr(model, "submodels"):
        first_net = getattr(model.submodels[0].net, "base", model.submodels[0].net)
        net_type = type(first_net).__name__
        act_obj = getattr(first_net, "activation", getattr(first_net, "fn", cfg.activation))
        act_name = getattr(act_obj, "__name__", type(act_obj).__name__)
        lams_val = tuple(p.lam if not callable(p.lam) else "fn" for p in model.submodels)
    else:
        net_type = cfg.net_cls.__name__
        act_name = getattr(cfg.activation, "__name__", type(cfg.activation).__name__)
        lams_val = tuple(cfg.lams)


    return {
        **w_dict,
        "net_type": net_type,
        "activation": act_name,
        "layers": tuple(l for l, _ in cfg.archs),
        "neurons": tuple(w for _, w in cfg.archs),
        "lams": lams_val,
    }


def _extract_data_meta(result: RunResult) -> dict:
    """Подсчитывает число точек коллокации, граничных и интерфейсных точек."""
    data = result.data
    n_colloc = tuple(len(c) for c in data.colloc)
    n_bc = tuple(sum(len(bc.points) for bc in dom_bcs) for dom_bcs in data.bcs)
    n_if = tuple(len(iface.points) for iface in data.interfaces) if data.interfaces else ()
    return {"points": f"pde:{n_colloc}|bc:{n_bc}|if:{n_if}"}


def _to_row(result: RunResult) -> dict:
    """Формирует плоский словарь для записи в CSV."""
    cfg = result.config
    epochs_str = f"{cfg.epochs}+lbfgs:{cfg.lbfgs_steps}" if cfg.lbfgs_steps > 0 else str(cfg.epochs)
    extra_scalars = {
        k: v for k, v in cfg.extra_dict.items()
        if not callable(v) and not isinstance(v, (list, dict))
    }
    row = {
        "geometry_type": cfg.geometry_type,
        "bc": cfg.bc,
        "status": result.status,
        "run_id": result.run_id,
        "seed": cfg.seed,
        **_extract_model_meta(result),
        **_extract_data_meta(result),
        **result.metrics,
        "epochs": epochs_str,
        "lr": f"{cfg.lr_init}->{cfg.lr_end}",
        "training_time_sec": result.elapsed_sec,
        **extra_scalars,
    }
    if result.error_msg:
        row["error_msg"] = result.error_msg
    return row


def export_csv(result: RunResult) -> None:
    """Дописывает строку одного запуска в CSV-файл."""
    cfg = result.config
    if cfg.save_csv:
        csv_path = Path(cfg.csv_dir) / f"{cfg.geometry_type}.csv"
        save_results_to_csv(_to_row(result), csv_path=csv_path, append=True)


def export_plots(result: RunResult) -> None:
    """Строит включённые в `PlotConfig` графики для успешного запуска."""
    if result.status != "ok" or result.model is None:
        return

    cfg = result.config
    p = cfg.plots
    tag = f"{cfg.geometry_type}_{cfg.bc}"
    img_dir = Path(cfg.images_dir)
    out = lambda fname: str(img_dir / fname) if cfg.save_plots else None
    pred_fn = lambda pts: predict(result.model, result.data, pts)
    exact_fn = cfg.exact_fn

    if p.history and result.history is not None:
        plot_loss_history(
            result.history,
            labels=cfg.loss_labels,
            title=p.title_history,
            save_path=out(f"history_{tag}.png"),
            show=p.show,
        )

    if p.slice_1d and p.slice_intervals:
        sub_fns = tuple(result.model.submodels) if hasattr(result.model, "submodels") else pred_fn
        plot_1d_slice(
            sub_fns,
            intervals=p.slice_intervals,
            exact_fn=exact_fn,
            axis=p.slice_axis,
            fixed_coords=p.slice_fixed_coords,
            domain_labels=p.domain_names,
            title=p.title_slice_1d,
            xlabel=p.slice_xlabel,
            save_path=out(f"{tag}_1d.png"),
            show=p.show,
        )

    if p.slices_3d:
        plot_3d_slices(
            pred_fn,
            result.data,
            slice_coords=p.slice_coords_3d,
            title=p.title_slices_3d,
            save_path=out(f"{tag}_slices.png"),
            show=p.show,
        )

    if p.surfaces_3d:
        plot_3d_surfaces(
            pred_fn,
            result.data,
            cutaway=p.cutaway,
            resolution=p.surface_resolution,
            title=p.title_surfaces_3d,
            save_path=out(f"{tag}_3d_pred.html"),
            show=p.show,
        )

    if p.error_3d and exact_fn is not None:
        err_fn = lambda pts: jnp.abs(predict(result.model, result.data, pts).ravel() - exact_fn(pts).ravel())
        plot_3d_surfaces(
            err_fn,
            result.data,
            cutaway=p.cutaway,
            resolution=p.surface_resolution,
            title=p.title_error_3d,
            colorbar_title="T, К",
            save_path=out(f"{tag}_3d_diff.html"),
            show=p.show,
        )


def export_result(result: RunResult, verbose: bool = True) -> RunResult:
    """Сохраняет CSV, строит графики и выводит итоговую сводку для одиночного запуска."""
    export_csv(result)
    export_plots(result)

    if verbose:
        cfg = result.config
        m = result.metrics
        loss_info = ""
        if result.history is not None and len(result.history["total_loss"]) > 0:
            totals = result.history["total_loss"]
            if cfg.epochs > 0 and cfg.lbfgs_steps > 0 and len(totals) > cfg.epochs:
                adam_l = float(totals[cfg.epochs - 1])
                lbfgs_l = float(totals[-1])
                loss_info = f" | loss_adam={adam_l:.4e} -> loss_lbfgs={lbfgs_l:.4e}"
            else:
                loss_info = f" | loss={float(totals[-1]):.4e}"

        if result.status == "ok":
            print(
                f"[{cfg.geometry_type} | {cfg.bc}] {result.elapsed_sec:.1f} с{loss_info} -> "
                f"RL2={m.get('rl2', float('nan')):.4e}, "
                f"max_error={m.get('max_error', float('nan')):.4e} К, "
                f"MAE={m.get('mae', float('nan')):.4e} К"
            )
        else:
            print(f"[{cfg.geometry_type} | {cfg.bc}] status={result.status} ({result.elapsed_sec:.1f} с): {result.error_msg}")

    return result


def grid_search(
    results: Iterator[RunResult],
    metric: str = "rl2",
    verbose: bool = True,
) -> RunResult | None:
    """Потоково обрабатывает генератор Grid Search в O(1) памяти и строит графики для лучшей модели."""
    best_result: RunResult | None = None
    best_score = float("inf")

    for res in results:
        export_csv(res)
        score = res.metrics.get(metric, float("inf")) if res.status == "ok" else float("inf")
        if verbose:
            max_err = res.metrics.get("max_error", float("nan"))
            print(
                f"[run {res.run_id}] status={res.status} | {metric}={score:.4e} | "
                f"max_err={max_err:.4e} К | t={res.elapsed_sec:.1f} с | weights={res.config.weights}"
            )
        if res.status == "ok" and score < best_score:
            best_score = score
            best_result = res

    if best_result is not None:
        export_plots(best_result)
    return best_result

