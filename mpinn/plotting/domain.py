"""Визуализация расчётных областей, точек выборки (PDE, BC, интерфейсы) и нормалей (2D Matplotlib / 3D Plotly)."""

from __future__ import annotations
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import numpy as np

from ..core.data import MultiDomainData

_PALETTE = ("#1f77b4", "#2ca02c", "#9467bd", "#17becf", "#8c564b", "#e377c2")


def _to_2d(arr) -> np.ndarray:
    pts = np.asarray(arr, dtype=float)
    return pts.reshape(1, -1) if pts.ndim == 1 else pts


def _collect_points(data_or_geom, interior_points, boundary_points, interface_points, normals, domain_names):
    """Извлекает списки точек и нормалей из MultiDomainData или отдельных массивов."""
    subdomains: list[tuple[str, np.ndarray]] = []
    bc_list, if_list, orig_list, vec_list = [], [], [], []

    def _add_subdomains(seq):
        for idx, pts in enumerate(seq):
            arr = _to_2d(pts)
            if len(arr) > 0:
                base_name = domain_names[idx] if domain_names and idx < len(domain_names) else f"Домен {idx}"
                subdomains.append((f"{base_name }PDE ({len(arr)})", arr))

    if isinstance(data_or_geom, MultiDomainData):
        if interior_points is None:
            _add_subdomains(data_or_geom.colloc)
        for dom_bcs in data_or_geom.bcs:
            for bc in dom_bcs:
                pts = _to_2d(bc.points)
                bc_list.append(pts)
                if getattr(bc, "normals", None) is not None:
                    orig_list.append(pts)
                    vec_list.append(_to_2d(bc.normals))
        for iface in data_or_geom.interfaces:
            pts = _to_2d(iface.points)
            if_list.append(pts)
            orig_list.append(pts)
            vec_list.append(_to_2d(iface.normals))

    if interior_points is not None:
        _add_subdomains(interior_points if isinstance(interior_points, (list, tuple)) else [interior_points])
    if boundary_points is not None:
        bc_list.append(_to_2d(boundary_points))
    if interface_points is not None:
        if_list.append(_to_2d(interface_points))

    bc_all = np.vstack(bc_list) if bc_list else None
    if_all = np.vstack(if_list) if if_list else None

    if normals is not None:
        nrm_all = _to_2d(normals)
        orig_all = bc_all if (bc_all is not None and len(bc_all) == len(nrm_all)) else if_all
    elif orig_list:
        orig_all, nrm_all = np.vstack(orig_list), np.vstack(vec_list)
    else:
        orig_all, nrm_all = None, None

    sub_arrays = [pts for _, pts in subdomains]
    sample = next((a for a in (*sub_arrays, bc_all, if_all) if a is not None and len(a) > 0), None)
    dim = int(sample.shape[-1]) if sample is not None else int(getattr(data_or_geom, "dim", 2))
    return dim, subdomains, bc_all, if_all, orig_all, nrm_all


def plot_domain(
    data_or_geom: Any = None,
    interior_points=None,
    boundary_points=None,
    interface_points=None,
    normals=None,
    *,
    domain_names: Sequence[str] | None = None,
    show_normals: bool = True,
    normal_scale: float = 0.12,
    title: str = "Расчётная область и точки выборки",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """Отрисовывает 1D/2D (Matplotlib) или интерактивный 3D (Plotly) домен с точками PDE, BC, интерфейсов и нормалями."""
    dim, subdomains, bc_pts, if_pts, orig_pts, nrm_vecs = _collect_points(
        data_or_geom, interior_points, boundary_points, interface_points, normals, domain_names
    )

    if dim == 3:
        import plotly.graph_objects as go

        fig = go.Figure()
        for idx, (label, pts) in enumerate(subdomains):
            x, y, z = pts.T
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="markers", marker=dict(size=2.8, color=_PALETTE[idx % len(_PALETTE)], opacity=0.5), name=label))
        if bc_pts is not None:
            x, y, z = bc_pts.T
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="markers", marker=dict(size=3.8, color="#d62728", opacity=0.85), name=f"BC ({len(x)})"))
        if if_pts is not None:
            x, y, z = if_pts.T
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="markers", marker=dict(size=4.2, symbol="diamond", color="#ff7f0e", opacity=0.95), name=f"Интерфейсы ({len(x)})"))
        if show_normals and orig_pts is not None and nrm_vecs is not None:
            ox, oy, oz = orig_pts.T
            nx, ny, nz = nrm_vecs.T
            fig.add_trace(go.Cone(x=ox, y=oy, z=oz, u=nx, v=ny, w=nz, sizemode="absolute", sizeref=normal_scale, anchor="tail", colorscale=[[0, "#111"], [1, "#111"]], showscale=False, name="Нормали"))

        fig.update_layout(
            title=dict(text=title, x=0.5),
            scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
            margin=dict(l=0, r=0, b=0, t=45),
            legend=dict(x=1.02, y=1.0, xanchor="left", yanchor="top"),
        )
        if save_path is not None:
            out = Path(save_path).with_suffix(".html")
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(out))
        if show:
            fig.show()
            return None
        return fig

    import matplotlib.pyplot as plt

    if dim == 1:
        fig, ax = plt.subplots(figsize=(10.5, 2.2))
        all_x = []
        for idx, (label, pts) in enumerate(subdomains):
            x = pts[:, 0]
            all_x.append(x)
            ax.scatter(x, np.zeros_like(x), s=22, alpha=0.55, color=_PALETTE[idx % len(_PALETTE)], label=label, zorder=2)
        if bc_pts is not None and len(bc_pts) > 0:
            x_bc = bc_pts[:, 0]
            all_x.append(x_bc)
            ax.scatter(x_bc, np.zeros_like(x_bc), s=55, color="#d62728", zorder=4, label=f"BC ({len(x_bc)})")
        if if_pts is not None and len(if_pts) > 0:
            x_if = if_pts[:, 0]
            all_x.append(x_if)
            ax.scatter(x_if, np.zeros_like(x_if), s=55, marker="D", color="#ff7f0e", zorder=5, label=f"Интерфейсы ({len(x_if)})")
        if show_normals and orig_pts is not None and nrm_vecs is not None:
            ox = orig_pts[:, 0]
            nx = nrm_vecs[:, 0]
            x_cat = np.concatenate(all_x) if all_x else ox
            x_span = max(float(np.max(x_cat) - np.min(x_cat)), 1.0)
            ax.quiver(
                ox,
                np.zeros_like(ox),
                nx,
                np.zeros_like(nx),
                angles="xy",
                scale_units="xy",
                scale=1.0 / max(normal_scale * x_span, 1e-8),
                width=0.0035,
                color="#111",
                alpha=0.85,
                zorder=6,
                label="Нормали",
            )

        ax.set_yticks([])
        ax.set_ylim(-0.4, 0.4)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("x")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(frameon=True, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
            plt.close(fig)
            return None
        return fig

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for idx, (label, pts) in enumerate(subdomains):
        x, y = pts.T
        ax.scatter(x, y, s=10, alpha=0.55, color=_PALETTE[idx % len(_PALETTE)], label=label)
    if bc_pts is not None:
        x, y = bc_pts.T
        ax.scatter(x, y, s=20, color="#d62728", zorder=3, label=f"BC ({len(x)})")
    if if_pts is not None:
        x, y = if_pts.T
        ax.scatter(x, y, s=22, marker="D", color="#ff7f0e", zorder=4, label=f"Интерфейсы ({len(x)})")
    if show_normals and orig_pts is not None and nrm_vecs is not None:
        ox, oy = orig_pts.T
        nx, ny = nrm_vecs.T
        ax.quiver(ox, oy, nx, ny, angles="xy", scale_units="xy", scale=1.0 / max(normal_scale, 1e-8), width=0.003, color="#111", alpha=0.8, zorder=5, label="Нормали")

    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=True, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig
