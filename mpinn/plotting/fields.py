"""Визуализация физических полей температуры и ошибок (1D-разрезы, 2D-контуры, 2D-сравнение и 3D-срезы)."""

from __future__ import annotations

from typing import Callable, Sequence
import os

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from ..core.data import MultiDomainData
from ..core.train import predict

try:
    from skimage.measure import marching_cubes
except ImportError:
    marching_cubes = None


_DOMAIN_PALETTE = ("#d62728", "#2ca02c", "#9467bd", "#1f77b4", "#ff7f0e", "#8c564b")


def _point_in_geom(geom, pts: jax.Array) -> np.ndarray:
    """Возвращает булеву маску точек внутри геометрии независимо от имени метода."""
    if hasattr(geom, "contains"):
        return np.asarray(geom.contains(pts), dtype=bool)
    if hasattr(geom, "is_inside"):
        return np.asarray(geom.is_inside(pts), dtype=bool)
    if hasattr(geom, "sdf"):
        return np.asarray(geom.sdf(pts)) <= 0.0
    raise AttributeError(f"У геометрии {type(geom).__name__} не найден метод проверки точек.")


def _domain_interface_masks(data, grid_pts: jax.Array, resolution: int) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Строит маски доменов на сетке для отрисовки междоменных интерфейсов и внешней границы."""
    geoms = getattr(data, "geometries", ())
    if not geoms:
        return [], None

    domain_id = np.full(len(grid_pts), -1, dtype=int)
    for idx, g in enumerate(geoms):
        inside = _point_in_geom(g, grid_pts)
        domain_id = np.where((domain_id == -1) & inside, idx, domain_id)

    dom_grid = domain_id.reshape(resolution, resolution)
    union_mask = (dom_grid >= 0).astype(float)

    # Для каждого домена (кроме последнего) строим границу внутри объединения доменов
    interface_fields: list[np.ndarray] = []
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            pair_mask = (dom_grid == i) | (dom_grid == j)
            if np.any(dom_grid == i) and np.any(dom_grid == j):
                field = np.where(pair_mask, (dom_grid == i).astype(float), np.nan)
                interface_fields.append(field)

    return interface_fields, union_mask


def plot_2d_comparison(
    model,
    data,
    exact_fn: Callable | None = None,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    resolution: int = 250,
    show_boundary: bool = False,
    title_prefix: str = "2D МФИНС",
    titles: Sequence[str] = ("Аналитическое решение", "Решение МФИНС", "Абсолютная ошибка"),
    save_path: str | None = None,
):
    """Отрисовка 2D-полей (аналитика, предсказание, ошибка) с автопостроением интерфейсов."""
    if x_bounds is None or y_bounds is None:
        all_lo = np.min([np.asarray(g.bounds[0]) for g in data.geometries], axis=0)
        all_hi = np.max([np.asarray(g.bounds[1]) for g in data.geometries], axis=0)
        x_bounds = x_bounds or (float(all_lo[0]), float(all_hi[0]))
        y_bounds = y_bounds or (float(all_lo[1]), float(all_hi[1]))

    xs = np.linspace(x_bounds[0], x_bounds[1], resolution)
    ys = np.linspace(y_bounds[0], y_bounds[1], resolution)
    X, Y = np.meshgrid(xs, ys)
    grid_pts = jnp.asarray(np.column_stack([X.ravel(), Y.ravel()]))

    T_pred = np.asarray(model.predict_domain(data.geometries, grid_pts)).reshape(resolution, resolution)

    if exact_fn is not None:
        T_exact = np.where(~np.isnan(T_pred), np.asarray(exact_fn(grid_pts)).reshape(resolution, resolution), np.nan)
        panels = [
            (T_exact, titles[0], None),
            (T_pred, titles[1], None),
            (np.abs(T_pred - T_exact), titles[2], 0.0),
        ]
    else:
        panels = [(T_pred, titles[1], None)]

    interface_fields, union_mask = _domain_interface_masks(data, grid_pts, resolution)

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.8))
    if len(panels) == 1:
        axes = [axes]

    for ax, (field, subtitle, vmin) in zip(axes, panels):
        im = ax.pcolormesh(X, Y, field, cmap="jet", shading="auto", vmin=vmin)
        if show_boundary and union_mask is not None:
            ax.contour(X, Y, union_mask, levels=[0.5], colors="black", linewidths=1.0)
        for iface_field in interface_fields:
            ax.contour(X, Y, iface_field, levels=[0.5], colors="white", linestyles="--", linewidths=1.0)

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


def _finalize_figure(fig, save_path: str | None = None, dpi: int = 150) -> None:
    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_1d_slice(
    model,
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
    """Строит 1D профиль решения PINN / MPINN по каждому слою (толстый цветной пунктир)
    и накладывает аналитическое решение (сплошная синяя линия).
    """
    submodels = model.submodels if hasattr(model, "submodels") else (model,)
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

    # 2. Предсказания модели по каждому домену крупным цветным пунктиром
    for i, (a, b) in enumerate(intervals):
        eps = 1e-6 * max(abs(b - a), 1.0)
        s = jnp.linspace(a + eps, b - eps, n_points)

        cols = []
        fixed_iter = iter(fixed_coords)
        for d in range(dim):
            cols.append(s if d == axis else jnp.full_like(s, next(fixed_iter)))
        pts = jnp.column_stack(cols) if dim > 1 else s.reshape(-1, 1)

        t_pred = np.asarray(submodels[i](pts)).ravel()
        color = _DOMAIN_PALETTE[i % len(_DOMAIN_PALETTE)]

        if domain_labels and i < len(domain_labels):
            lbl = domain_labels[i]
        else:
            lam_val = submodels[i].lam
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


def _extract_isosurface(phi_grid: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Извлекает замкнутую триангулированную поверхность уровня `phi == 0`."""
    if marching_cubes is not None:
        spacing = (hi - lo) / (np.asarray(phi_grid.shape) - 1)
        verts, faces, _, _ = marching_cubes(phi_grid, level=0.0, spacing=tuple(spacing))
        return verts + lo, faces

    inside = phi_grid <= 0.0
    nx, ny, nz = inside.shape
    dx = (hi - lo) / np.array([nx, ny, nz], dtype=float)
    verts_list, faces_list = [], []
    v_offset = 0

    shifts = [
        (0, -1, np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]])),
        (0, +1, np.array([[1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]])),
        (1, -1, np.array([[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]])),
        (1, +1, np.array([[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]])),
        (2, -1, np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])),
        (2, +1, np.array([[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1]])),
    ]
    for axis, direction, quad in shifts:
        padded = np.pad(inside, 1, constant_values=False)
        sl_curr = [slice(1, -1)] * 3
        sl_nbr = [slice(1, -1)] * 3
        end_idx = (nx if axis == 0 else (ny if axis == 1 else nz)) + 1 + direction
        sl_nbr[axis] = slice(1 + direction, end_idx)
        exposed = padded[tuple(sl_curr)] & (~padded[tuple(sl_nbr)])
        idx = np.argwhere(exposed)
        if len(idx) == 0:
            continue
        corners = idx[:, None, :] + quad[None, :, :]
        v = lo + corners.reshape(-1, 3) * dx
        n_q = len(idx)
        b = v_offset + np.arange(n_q) * 4
        f1 = np.column_stack([b, b + 1, b + 2])
        f2 = np.column_stack([b, b + 2, b + 3])
        verts_list.append(v)
        faces_list.extend([f1, f2])
        v_offset += 4 * n_q

    if not verts_list:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    return np.vstack(verts_list), np.vstack(faces_list)


def plot_3d_surfaces(
    model,
    data_or_geoms,
    cutaway: str | Callable | None = "quarter",
    resolution: int = 75,
    title: str = "3D Распределение температуры",
    colorscale: str = "Jet",
    save_path: str | None = None,
) -> None:
    """Универсальная 3D-визуализация одиночных и многорегиональных геометрий с разрезом."""
    geoms = data_or_geoms.geometries if hasattr(data_or_geoms, "geometries") else tuple(data_or_geoms)
    submodels = model.submodels if hasattr(model, "submodels") else (model,)

    all_lo = np.min([np.asarray(g.bounds[0]) for g in geoms], axis=0)
    all_hi = np.max([np.asarray(g.bounds[1]) for g in geoms], axis=0)
    center = 0.5 * (all_lo + all_hi)
    pad = 0.04 * np.maximum(all_hi - all_lo, 1e-6)
    lo = all_lo - pad
    hi = all_hi + pad

    xs = np.linspace(lo[0], hi[0], resolution)
    ys = np.linspace(lo[1], hi[1], resolution)
    zs = np.linspace(lo[2], hi[2], resolution)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = jnp.asarray(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]))

    if cutaway == "quarter":
        clip_phi = np.maximum(-(np.asarray(grid_pts[:, 0]) - center[0]), -(np.asarray(grid_pts[:, 1]) - center[1]))
    elif cutaway == "half":
        clip_phi = -(np.asarray(grid_pts[:, 1]) - center[1])
    elif cutaway == "octant":
        clip_phi = np.minimum.reduce([
            np.asarray(grid_pts[:, 0]) - center[0],
            np.asarray(grid_pts[:, 1]) - center[1],
            np.asarray(grid_pts[:, 2]) - center[2],
        ])
    elif callable(cutaway):
        clip_phi = np.asarray(cutaway(grid_pts)).ravel()
    else:
        clip_phi = np.full((len(grid_pts),), -1.0)

    meshes = []
    t_min, t_max = np.inf, -np.inf

    for m_idx, (geom, pinn_m) in enumerate(zip(geoms, submodels)):
        sdf_eval = getattr(geom, "sdf_fn", getattr(geom, "sdf", None))
        geom_phi = np.asarray(sdf_eval(grid_pts)).ravel()
        vis_phi = np.maximum(geom_phi, clip_phi).reshape(resolution, resolution, resolution)
        verts, faces = _extract_isosurface(vis_phi, lo, hi)
        if len(verts) == 0:
            continue
        T_vals = np.asarray(pinn_m(jnp.asarray(verts))).ravel()
        t_min = min(t_min, float(np.nanmin(T_vals)))
        t_max = max(t_max, float(np.nanmax(T_vals)))
        meshes.append((m_idx, verts, faces, T_vals))

    fig = go.Figure()
    for idx, (m_idx, verts, faces, T_vals) in enumerate(meshes):
        fig.add_trace(
            go.Mesh3d(
                x=verts[:, 0],
                y=verts[:, 1],
                z=verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                intensity=T_vals,
                colorscale=colorscale,
                cmin=t_min,
                cmax=t_max,
                showscale=(idx == 0),
                colorbar=dict(title="T, К") if idx == 0 else None,
                flatshading=False,
                name=f"Домен {m_idx}",
            )
        )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X, м",
            yaxis_title="Y, м",
            zaxis_title="Z, м",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    if save_path:
        fig.write_html(save_path)
    fig.show()

