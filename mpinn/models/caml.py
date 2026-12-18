"""Универсальная обёртка CAMLWrapper (Constraint-Aligned Multi-Domain Learning, Luo et al., ICML 2026)."""

from __future__ import annotations
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..phys.bc import DirichletBC, RobinBC, _eval_bc_value, _normal_derivative, _lambda_vals
from ..phys.losses import Loss, StandardLoss, mse
from .pinn import PINN


def solve_caml_offsets(model, data, reg: float = 1e-8) -> jax.Array:
    """Аналитически находит приращение константных сдвигов `dC = (dC_0, ..., dC_{M-1})` методом МНК."""
    submodels = model.submodels
    n_doms = len(submodels)
    scales = data.scales
    t_scale = scales.T_scale if scales is not None else 1.0
    flux_scale = scales.flux_scale if scales is not None else 1.0

    rows_A = []
    rows_b = []

    for i, (p_i, bcs_i) in enumerate(zip(submodels, data.bcs)):
        for bc in bcs_i:
            if isinstance(bc, DirichletBC):
                n_pts = len(bc.points)
                A = jnp.zeros((n_pts, n_doms), dtype=bc.points.dtype)
                A = A.at[:, i].set(1.0 / t_scale)
                t_target = _eval_bc_value(bc.T, bc.points)
                b = (t_target - p_i.net(bc.points).ravel()) / t_scale
                rows_A.append(A)
                rows_b.append(b)
            elif isinstance(bc, RobinBC):
                n_pts = len(bc.points)
                h_v = _eval_bc_value(bc.h, bc.points)
                t_inf_v = _eval_bc_value(bc.T_inf, bc.points)
                lam_v = _lambda_vals(p_i.net, bc.points, p_i.lam)
                dT_dn = _normal_derivative(p_i.net, bc.points, bc.normals)
                A = jnp.zeros((n_pts, n_doms), dtype=bc.points.dtype)
                A = A.at[:, i].set(h_v / flux_scale)
                b = (h_v * (t_inf_v - p_i.net(bc.points).ravel()) - lam_v * dT_dn) / flux_scale
                rows_A.append(A)
                rows_b.append(b)

    for iface in data.interfaces:
        idx_a, idx_b = iface.pair_idx
        p_a, p_b = submodels[idx_a], submodels[idx_b]
        n_pts = len(iface.points)
        A = jnp.zeros((n_pts, n_doms), dtype=iface.points.dtype)
        A = A.at[:, idx_a].set(1.0 / t_scale)
        A = A.at[:, idx_b].set(-1.0 / t_scale)
        lam_a = _lambda_vals(p_a.net, iface.points, p_a.lam)
        flux_a = -lam_a * _normal_derivative(p_a.net, iface.points, iface.normals)
        r_contact = getattr(iface, "R_contact", 0.0)
        b = (p_b.net(iface.points).ravel() - p_a.net(iface.points).ravel() + r_contact * flux_a) / t_scale
        rows_A.append(A)
        rows_b.append(b)

    if not rows_A:
        return jnp.zeros((n_doms,), dtype=jnp.result_type(float))

    A_full = jnp.concatenate(rows_A, axis=0)
    b_full = jnp.concatenate(rows_b, axis=0)
    dtype = A_full.dtype

    if reg > 0.0:
        A_aug = jnp.vstack([A_full, jnp.sqrt(jnp.asarray(reg, dtype=dtype)) * jnp.eye(n_doms, dtype=dtype)])
        b_aug = jnp.concatenate([b_full, jnp.zeros((n_doms,), dtype=dtype)])
    else:
        A_aug, b_aug = A_full, b_full

    dc, _, _, _ = jnp.linalg.lstsq(A_aug, b_aug, rcond=None)
    return dc


class _ShiftedNet(eqx.Module):
    """Реализует аддитивный сдвиг выхода подсети: T_hat_m(x) = u_m(x) + C_m."""
    base: eqx.Module
    offset: jax.Array

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.base(x) + self.offset


class _CAMLLoss(StandardLoss):
    """Внутренний лосс CAMLWrapper: обновляет C_m на этапе Adam и замораживает его при L-BFGS."""
    td: int = eqx.field(static=True, default=1000)
    tr: int = eqx.field(static=True, default=2000)
    freeze_offsets: bool = eqx.field(static=True, default=False)

    def gate(self, step: int | jax.Array) -> jax.Array:
        dtype = jnp.result_type(float)
        return jnp.clip((jnp.asarray(step, dtype=dtype) - self.td) / jnp.maximum(self.tr, 1), 0.0, 1.0)

    def __call__(self, wrapper: "CAMLWrapper", data, step: int | jax.Array = 0):
        target = wrapper if self.freeze_offsets else wrapper.apply_caml_offsets(data)
        _, aux = super().__call__(target, data, step)
        return self._assemble(target.loss_weights, aux, pde_gate=self.gate(step))


class CAMLWrapper(eqx.Module):
    """Композиционная обёртка CAML над любой моделью (PINN, MPINN, SharedTrunkMPINN, AdaIPINN).

    - На этапе `fit` (Adam) аналитически вычисляет сдвиги `offsets = (C_0, ..., C_{M-1})` на каждой
      эпохе (`stop_gradient`) и записывает траекторию `c_history` на границах чанков.
    - Перед `fit_lbfgs` сдвиги автоматически замораживаются (`with_frozen_offsets(True)`).
    """
    model: eqx.Module
    offsets: jax.Array
    loss_fn: Loss
    c_history: tuple[tuple[int, tuple[float, ...]], ...] = eqx.field(static=True, default=())

    def __init__(
        self,
        model: eqx.Module,
        td: int = 1000,
        tr: int = 2000,
        criterion: Callable = mse,
    ):
        self.model = model
        self.offsets = jnp.zeros((model.n_domains,), dtype=jnp.result_type(float))
        self.loss_fn = _CAMLLoss(criterion=criterion, td=int(td), tr=int(tr), freeze_offsets=False)
        self.c_history = ()

    @property
    def n_domains(self) -> int:
        return self.model.n_domains

    @property
    def submodels(self) -> tuple[PINN, ...]:
        return tuple(
            PINN(
                net=_ShiftedNet(base=p.net, offset=self.offsets[i]),
                pde_fn=p.pde_fn,
                lam=p.lam,
            )
            for i, p in enumerate(self.model.submodels)
        )

    @property
    def trainable(self):
        return self.model.trainable

    @property
    def loss_weights(self) -> tuple[float, float, float, float, float, float]:
        return self.model.loss_weights

    @property
    def weights(self):
        return self.model.weights

    def with_trainable(self, new_trainable) -> "CAMLWrapper":
        return eqx.tree_at(lambda w: w.model, self, self.model.with_trainable(new_trainable))

    def with_frozen_offsets(self, frozen: bool = True) -> "CAMLWrapper":
        if isinstance(self.loss_fn, _CAMLLoss):
            new_loss = eqx.tree_at(lambda l: l.freeze_offsets, self.loss_fn, bool(frozen))
            return eqx.tree_at(lambda w: w.loss_fn, self, new_loss)
        return self

    def apply_caml_offsets(self, data) -> "CAMLWrapper":
        dc = jax.lax.stop_gradient(solve_caml_offsets(self, data))
        return eqx.tree_at(lambda w: w.offsets, self, self.offsets + dc)

    def record_offset(self, step: int, data) -> "CAMLWrapper":
        """Вычисляет текущие сдвиги C_m и сохраняет снимок `(step, C)` в `c_history` (вне JIT)."""
        aligned = self.apply_caml_offsets(data)
        vals = tuple(float(v) for v in np.asarray(aligned.offsets))
        new_hist = (*self.c_history, (int(step), vals))
        return eqx.tree_at(lambda w: w.c_history, aligned, new_hist)

    @property
    def offsets_history(self) -> tuple[np.ndarray, np.ndarray]:
        """Возвращает `(steps, C_values)` формы `(N_records,)` и `(N_records, n_domains)`."""
        if not self.c_history:
            return np.array([], dtype=int), np.empty((0, self.n_domains), dtype=float)
        steps = np.array([s for s, _ in self.c_history], dtype=int)
        vals = np.array([v for _, v in self.c_history], dtype=float)
        return steps, vals

    def predict_domain(self, geometries: tuple | list, x: jax.Array) -> jax.Array:
        t_pred = jnp.full((len(x),), jnp.nan, dtype=x.dtype)
        for pinn, geom in zip(self.submodels, geometries):
            mask = geom.is_inside(x) & jnp.isnan(t_pred)
            t_pred = jnp.where(mask, pinn(x).ravel(), t_pred)
        return t_pred.reshape(-1, 1)

    def __call__(self, x: jax.Array, domain_idx: int = 0) -> jax.Array:
        return self.submodels[domain_idx](x)
