"""Визуализация физических полей температуры и ошибок (1D-разрезы, 2D-контуры, 2D-сравнение и 3D-срезы)."""

from __future__ import annotations
import os
from collections.abc import Callable
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ..core.data import MultiDomainData
from ..core.train import predict


_DOMAIN_PALETTE = ("#d62728", "#2ca02c", "#9467bd", "#1f77b4", "#ff7f0e", "#8c564b")


def _finalize_figure(fig, save_path: str | None = None, dpi: int = 150) -> None:
    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_1d_slice(
    mpinn,
    intervals: list[tuple[float, float]],
    exact_fn: Callable | None = None,
    axis: int = 0,
    fixed_coords: tuple[float, ...] = (0.0,),
    n_points: int = 200,
    domain_labels: list[str] | None = None,
    title: str = "1D разрез поля температуры по доменам",
    xlabel: str = "x, м",
    save_path: str | None = None,
) -> None:
    """Строит 1D профиль решения MPINN по каждому слою (толстый цветной пунктир)
    и накладывает аналитическое решение (сплошная синяя линия).
    """
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    dim = 1 + len(fixed_coords)

    # 1. Аналитическое решение сплошной синей линией (первое в легенде)
    if exact_fn is not None:
        (a_start, _), *_ = intervals
        _, b_end = intervals[-1]
        s_full = jnp.linspace(a_start + 1e-6, b_end - 1e-6, n_points * len(intervals))
        cols_full = []
        fixed_iter = iter(fixed_coords)
        for d in range(dim):
            cols_full.append(s_full if d == axis else jnp.full_like(s_full, next(fixed_iter)))
        pts_full = jnp.column_stack(cols_full) if dim > 1 else s_full.reshape(-1, 1)
        ax.plot(
            np.asarray(s_full),
            np.asarray(exact_fn(pts_full)).ravel(),
            linestyle="-",
            linewidth=2.0,
            color="blue",
            label="Аналитическое решение",
            zorder=3,
        )

    # 2. Предсказания MPINN по каждому домену крупным цветным пунктиром
    for i, (a, b) in enumerate(intervals):
        eps = 1e-6 * max(abs(b - a), 1.0)
        s = jnp.linspace(a + eps, b - eps, n_points)

        cols = []
        fixed_iter = iter(fixed_coords)
        for d in range(dim):
            cols.append(s if d == axis else jnp.full_like(s, next(fixed_iter)))
        pts = jnp.column_stack(cols) if dim > 1 else s.reshape(-1, 1)

        t_pred = np.asarray(mpinn.pinns[i](pts)).ravel()
        color = _DOMAIN_PALETTE[i % len(_DOMAIN_PALETTE)]

        if domain_labels and i < len(domain_labels):
            lbl = domain_labels[i]
        else:
            lam_val = mpinn.pinns[i].lam
            lbl = f"lam={lam_val}" if not callable(lam_val) else f"Домен {i}"

        ax.plot(
            np.asarray(s),
            t_pred,
            linestyle=":",
            linewidth=5.0,
            color=color,
            label=lbl,
            zorder=4,
        )

    # 3. Вертикальные серые штриховые линии интерфейсов
    for idx, (_, x_if) in enumerate(intervals[:-1]):
        ax.axvline(
            x_if,
            color="gray",
            linestyle="--",
            linewidth=1.3,
            label="Интерфейс" if idx == 0 else None,
            zorder=2,
        )

    ax.set_title(title, fontsize=13)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("T, К", fontsize=11)
    ax.grid(True, linestyle="-", alpha=0.25)
    ax.legend(frameon=True, loc="upper left", fontsize=10.5)
    fig.tight_layout()
    _finalize_figure(fig, save_path)


def plot_2d_field(
    X: np.ndarray,
    Y: np.ndarray,
    T: np.ndarray,
    boundaries: tuple[float, ...] | list[float] = (),
    interfaces: tuple[float, ...] | list[float] = (),
    title: str = "2D распределение температуры",
    cbar_label: str = "T, К",
    cmap: str = "jet",
    levels: int = 60,
    save_path: str | None = None,
) -> None:
    """Одиночный 2D контурный график поля температуры или ошибки с нанесением границ."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    contour = ax.contourf(X, Y, T, levels=levels, cmap=cmap)
    plt.colorbar(contour, ax=ax).set_label(cbar_label)

    for rk in boundaries:
        ax.add_patch(plt.Circle((0, 0), rk, fill=False, color="black", linestyle="-", linewidth=1.2))
    for rk in interfaces:
        ax.add_patch(plt.Circle((0, 0), rk, fill=False, color="black", linestyle="--", linewidth=1.1, alpha=0.85))

    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    fig.tight_layout()
    _finalize_figure(fig, save_path)


def plot_2d_comparison(
    model,
    data,
    exact_fn=None,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    resolution: int = 250,
    boundaries: tuple[float, ...] = (),
    interfaces: tuple[float, ...] = (),
    title_prefix: str = "2D МФИНС",
    titles: tuple[str, str, str] = ("Аналитическое решение", "Решение ФИНС", "Абсолютная ошибка"),
    save_path: str | None = None,
):
    """Отрисовка 2D-полей (Аналитическое решение, Решение ФИНС, Абсолютная ошибка) в эталонном стиле."""
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import numpy as np

    if x_bounds is None or y_bounds is None:
        all_lo = np.min([np.asarray(g.bounds[0]) for g in data.geometries], axis=0)
        all_hi = np.max([np.asarray(g.bounds[1]) for g in data.geometries], axis=0)
        x_bounds = x_bounds or (float(all_lo[0]), float(all_hi[0]))
        y_bounds = y_bounds or (float(all_lo[1]), float(all_hi[1]))

    xs = np.linspace(x_bounds[0], x_bounds[1], resolution)
    ys = np.linspace(y_bounds[0], y_bounds[1], resolution)
    X, Y = np.meshgrid(xs, ys)
    grid_pts = jnp.asarray(np.column_stack([X.ravel(), Y.ravel()]))

    # Предсказание по доменам (точки вне области автоматически получают NaN и остаются белыми)
    T_pred = np.asarray(model.predict_domain(data.geometries, grid_pts)).reshape(resolution, resolution)
    inside_mask = ~np.isnan(T_pred)

    if exact_fn is not None:
        T_exact = np.asarray(exact_fn(grid_pts)).reshape(resolution, resolution)
        T_exact = np.where(inside_mask, T_exact, np.nan)
        T_err = np.abs(T_pred - T_exact)
        panels = [
            (T_exact, titles[0], None),
            (T_pred, titles[1], None),
            (T_err, titles[2], 0.0),
        ]
    else:
        panels = [(T_pred, titles[1], None)]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.8))
    if len(panels) == 1:
        axes = [axes]

    theta = np.linspace(0, 2 * np.pi, 300)

    for ax, (field, subtitle, vmin) in zip(axes, panels):
        im = ax.pcolormesh(X, Y, field, cmap="jet", shading="auto", vmin=vmin)
        for r_if in interfaces:
            ax.plot(r_if * np.cos(theta), r_if * np.sin(theta), "--", color="white", linewidth=0.8, alpha=0.75)
        ax.set_aspect("equal")
        ax.set_xlim(x_bounds)
        ax.set_ylim(y_bounds)
        ax.set_xlabel("X, м")
        ax.set_ylabel("Y, м")
        ax.set_title(subtitle)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="T, К")

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=13, y=1.02)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return fig, axes


def plot_3d_slices(
    mpinn,
    data_or_geoms: MultiDomainData | tuple | list,
    bounds: tuple | None = None,
    slice_coords: tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_grid: int = 80,
    title: str = "3D ортогональные срезы температуры",
    cmap: str = "jet",
    save_path: str | None = None,
) -> None:
    """Строит три ортогональных сечения (XY при z=z0, XZ при y=y0, YZ при x=x0)."""
    geometries = data_or_geoms.geometries if isinstance(data_or_geoms, MultiDomainData) else data_or_geoms

    if bounds is None:
        los, his = [], []
        for g in geometries:
            lo_g, hi_g = g.bounds
            los.append(np.asarray(lo_g))
            his.append(np.asarray(hi_g))
        lo_x, lo_y, lo_z = np.min(np.stack(los, axis=0), axis=0)
        hi_x, hi_y, hi_z = np.max(np.stack(his, axis=0), axis=0)
    else:
        (lo_x, lo_y, lo_z), (hi_x, hi_y, hi_z) = bounds

    x0, y0, z0 = slice_coords
    xs = np.linspace(lo_x, hi_x, n_grid)
    ys = np.linspace(lo_y, hi_y, n_grid)
    zs = np.linspace(lo_z, hi_z, n_grid)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # 1. Срез XY (z = z0)
    X1, Y1 = np.meshgrid(xs, ys, indexing="ij")
    pts1 = jnp.asarray(np.column_stack([X1.ravel(), Y1.ravel(), np.full(X1.size, z0)]))
    T1 = np.asarray(predict(mpinn, geometries, pts1)).reshape(X1.shape)
    c1 = ax1.contourf(X1, Y1, T1, levels=50, cmap=cmap)
    plt.colorbar(c1, ax=ax1, fraction=0.046, pad=0.04).set_label("T, К")
    ax1.set_title(f"Срез XY (z = {z0:.2f} м)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("x, м")
    ax1.set_ylabel("y, м")
    ax1.set_aspect("equal")

    # 2. Срез XZ (y = y0)
    X2, Z2 = np.meshgrid(xs, zs, indexing="ij")
    pts2 = jnp.asarray(np.column_stack([X2.ravel(), np.full(X2.size, y0), Z2.ravel()]))
    T2 = np.asarray(predict(mpinn, geometries, pts2)).reshape(X2.shape)
    c2 = ax2.contourf(X2, Z2, T2, levels=50, cmap=cmap)
    plt.colorbar(c2, ax=ax2, fraction=0.046, pad=0.04).set_label("T, К")
    ax2.set_title(f"Срез XZ (y = {y0:.2f} м)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("x, м")
    ax2.set_ylabel("z, м")
    ax2.set_aspect("equal")

    # 3. Срез YZ (x = x0)
    Y3, Z3 = np.meshgrid(ys, zs, indexing="ij")
    pts3 = jnp.asarray(np.column_stack([np.full(Y3.size, x0), Y3.ravel(), Z3.ravel()]))
    T3 = np.asarray(predict(mpinn, geometries, pts3)).reshape(Y3.shape)
    c3 = ax3.contourf(Y3, Z3, T3, levels=50, cmap=cmap)
    plt.colorbar(c3, ax=ax3, fraction=0.046, pad=0.04).set_label("T, К")
    ax3.set_title(f"Срез YZ (x = {x0:.2f} м)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("y, м")
    ax3.set_ylabel("z, м")
    ax3.set_aspect("equal")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    _finalize_figure(fig, save_path)
