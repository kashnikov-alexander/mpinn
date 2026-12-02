"""Автоматическое изотропное обезразмеривание координат, температуры и невязок."""

from __future__ import annotations
import math
import equinox as eqx
import jax
import jax.numpy as jnp

from .bc import DirichletBC, NeumannBC, RobinBC, RadiationBC



class ScaleInfo(eqx.Module):
    """Единый источник физических и безразмерных масштабов задачи."""
    x_center: jax.Array
    L_ref: float
    T_ref: float
    T_scale: float
    lam_refs: tuple[float, ...] = eqx.field(static=True)

    @property
    def x_min_iso(self) -> jax.Array:
        return self.x_center - self.L_ref

    @property
    def x_max_iso(self) -> jax.Array:
        return self.x_center + self.L_ref

    @property
    def lam_ref(self) -> float:
        if not self.lam_refs:
            return 1.0
        return math.sqrt(max(min(self.lam_refs) * max(self.lam_refs), 1e-24))

    @property
    def flux_scale(self) -> float:
        return max(self.lam_ref * self.T_scale / max(self.L_ref, 1e-12), 1e-12)

    @property
    def pde_scale(self) -> float:
        return max(self.lam_ref * self.T_scale / (max(self.L_ref, 1e-12) ** 2), 1e-12)


def _extract_values(val, pts: jax.Array) -> jax.Array:
    arr = jnp.asarray(val(pts) if callable(val) else val).ravel()
    return arr if arr.size > 0 else jnp.zeros((1,))


def _infer_lam_ref(lam, T_est: float) -> float:
    val = jnp.asarray(lam(jnp.array([T_est])) if callable(lam) else lam).reshape(-1)
    return max(float(jnp.abs(val).item()), 1e-8)


def infer_scales(
    geometries: tuple | list,
    bcs: tuple[tuple, ...],
    lams: tuple | list,
    sources: tuple | list = (),
    colloc: tuple[jax.Array, ...] = (),
) -> ScaleInfo:
    """Вычисляет изотропные масштабы L_ref, T_ref, T_scale и lam_refs по геометрии и ГУ."""
    bounds_pairs = [g.bounds for g in geometries]
    los = jnp.stack([jnp.asarray(lo) for lo, _ in bounds_pairs], axis=0)
    his = jnp.stack([jnp.asarray(hi) for _, hi in bounds_pairs], axis=0)
    g_min, g_max = jnp.min(los, axis=0), jnp.max(his, axis=0)
    x_center = 0.5 * (g_min + g_max)
    L_ref = max(float(0.5 * jnp.max(g_max - g_min)), 1e-8)

    all_bcs = [bc for dom_bcs in bcs for bc in dom_bcs]
    dir_vals = [_extract_values(bc.T, bc.points) for bc in all_bcs if isinstance(bc, DirichletBC)]
    rob_vals = [
        _extract_values(bc.T_inf if isinstance(bc, RobinBC) else bc.T_amb, bc.points)
        for bc in all_bcs
        if isinstance(bc, (RobinBC, RadiationBC))
    ]
    neu_vals = [jnp.abs(_extract_values(bc.q, bc.points)) for bc in all_bcs if isinstance(bc, NeumannBC)]

    known_temps: list[float] = []
    if dir_vals:
        d_all = jnp.concatenate(dir_vals)
        d_min, d_max = float(jnp.min(d_all)), float(jnp.max(d_all))
        T_ref = 0.5 * (d_min + d_max)
        known_temps.extend([d_min, d_max])
    elif rob_vals:
        r_all = jnp.concatenate(rob_vals)
        r_min, r_max = float(jnp.min(r_all)), float(jnp.max(r_all))
        T_ref = 0.5 * (r_min + r_max)
        known_temps.extend([r_min, r_max])
    else:
        T_ref = 0.0

    if rob_vals and dir_vals:
        r_all = jnp.concatenate(rob_vals)
        known_temps.extend([float(jnp.min(r_all)), float(jnp.max(r_all))])

    dt_known = (max(known_temps) - min(known_temps)) if len(known_temps) >= 2 else 0.0
    lam_refs = tuple(_infer_lam_ref(lam, T_ref or 300.0) for lam in lams)
    lam_min = min(lam_refs, default=1.0)

    dt_flux = float(jnp.max(jnp.concatenate(neu_vals))) * L_ref / lam_min if neu_vals else 0.0

    dt_source = 0.0
    for i, src in enumerate(sources):
        if callable(src) and i < len(colloc):
            s_max = float(jnp.max(jnp.abs(jnp.asarray(src(colloc[i])).ravel())))
        elif not callable(src):
            s_max = abs(float(src))
        else:
            s_max = 0.0
        dt_source = max(dt_source, s_max * (L_ref ** 2) / lam_min)

    return ScaleInfo(
        x_center=x_center,
        L_ref=L_ref,
        T_ref=T_ref,
        T_scale=max(dt_known, dt_flux, dt_source, 1.0),
        lam_refs=lam_refs,
    )
