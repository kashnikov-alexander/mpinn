"""Прямой конструктор ParametricWrapper и декоратор `@parametric` для параметрических суррогатов без данных."""

from __future__ import annotations
import functools
import equinox as eqx
import jax
import jax.numpy as jnp

from ..phys.losses import Loss, StandardLoss
from .nn import ScaledNet
from .pinn import PINN, MPINN, SharedTrunkMPINN


class _ParametricInput(eqx.Module):
    """Проецирует `[x_norm, eta(current_lams)]` (d + M) -> `d` с сохранением пространственной размерности сети."""
    base: eqx.Module
    proj: eqx.nn.Linear
    log_lam_min: jax.Array
    log_lam_max: jax.Array
    current_lams: jax.Array

    @classmethod
    def create(
        cls,
        base: eqx.Module,
        dim: int,
        log_min: jax.Array,
        log_max: jax.Array,
        mid_lams: jax.Array,
        key: jax.Array,
    ) -> "_ParametricInput":
        n_params = len(mid_lams)
        proj = eqx.nn.Linear(dim + n_params, dim, use_bias=False, key=key)
        w_eta = jax.nn.initializers.glorot_normal()(key, (dim, n_params)) * 0.1
        w_init = jnp.concatenate([jnp.eye(dim, dtype=w_eta.dtype), w_eta], axis=1)
        proj = eqx.tree_at(lambda l: l.weight, proj, w_init)
        return cls(
            base=base,
            proj=proj,
            log_lam_min=log_min,
            log_lam_max=log_max,
            current_lams=mid_lams,
        )

    def __call__(self, x_norm: jax.Array) -> jax.Array:
        eta = (
            2.0 * (jnp.log(self.current_lams) - self.log_lam_min)
            / jnp.maximum(self.log_lam_max - self.log_lam_min, 1e-12)
            - 1.0
        )
        eta_tiled = jnp.broadcast_to(eta, (len(x_norm), len(eta)))
        z = jax.vmap(self.proj)(jnp.concatenate([x_norm, eta_tiled], axis=-1))
        return self.base(z)


class _ParametricLoss(Loss):
    """На каждом шаге `step` сэмплирует случайные `lams` из `lam_bounds` и вызывает базовый лосс."""
    base_loss: Loss = StandardLoss()

    def __call__(self, wrapper: "ParametricWrapper", data, step: int | jax.Array = 0):
        key = jax.random.fold_in(jax.random.PRNGKey(wrapper.seed), step)
        dtype = jnp.result_type(float)
        bounds = jnp.asarray(wrapper.lam_bounds, dtype=dtype)
        u = jax.random.uniform(key, shape=(len(bounds),), dtype=dtype)
        lams = jnp.exp(jnp.log(bounds[:, 0]) + u * (jnp.log(bounds[:, 1]) - jnp.log(bounds[:, 0])))
        sampled = wrapper.with_lams(lams)
        return self.base_loss(sampled.model, data, step)


class ParametricWrapper(eqx.Module):
    """Параметрический суррогат без данных (physics-only) по диапазону теплопроводностей `lam_bounds`.

    Пример сборки:
        >>> model = (
        ...     MPINN.from_data(data, archs=ARCHS, pde_fn=laplace, lams=LAMS, net_cls=PirateNet, key=k1)
        ...     .with_rwf(k2)
        ...     .as_parametric(LAM_BOUNDS, key=k3)
        ... )
    """
    model: eqx.Module
    lam_bounds: tuple[tuple[float, float], ...] = eqx.field(static=True)
    seed: int = eqx.field(static=True, default=0)
    loss_fn: Loss = _ParametricLoss()

    def __init__(
        self,
        model: eqx.Module,
        lam_bounds: tuple[tuple[float, float], ...] | list[tuple[float, float]],
        key: jax.Array | None = None,
        seed: int = 0,
    ):
        bounds_t = tuple((float(lo), float(hi)) for lo, hi in lam_bounds)
        dtype = jnp.result_type(float)
        log_min = jnp.log(jnp.array([lo for lo, _ in bounds_t], dtype=dtype))
        log_max = jnp.log(jnp.array([hi for _, hi in bounds_t], dtype=dtype))
        mid_lams = jnp.exp(0.5 * (log_min + log_max))
        rng = key if key is not None else jax.random.PRNGKey(seed)

        if isinstance(model, SharedTrunkMPINN):
            dim = int(jnp.asarray(model.x_min).shape[-1])
            p_trunk = _ParametricInput.create(model.trunk, dim, log_min, log_max, mid_lams, rng)
            wrapped_model = eqx.tree_at(lambda m: m.trunk, model, p_trunk)
        else:
            is_pinn = lambda leaf: isinstance(leaf, PINN)
            pinns = jax.tree.leaves(model, is_leaf=is_pinn)
            keys = jax.random.split(rng, max(len(pinns), 1))

            def _inject(net, k):
                if isinstance(net, ScaledNet):
                    dim = int(jnp.asarray(net.x_min).shape[-1])
                    p_in = _ParametricInput.create(net.base, dim, log_min, log_max, mid_lams, k)
                    return eqx.tree_at(lambda s: s.base, net, p_in)
                raise ValueError("ParametricWrapper ожидает подсети в ScaledNet (через from_data).")

            wrapped_model = eqx.tree_at(
                lambda m: [p.net for p in jax.tree.leaves(m, is_leaf=is_pinn)],
                model,
                [_inject(p.net, k) for p, k in zip(pinns, keys)],
            )

        self.model = wrapped_model
        self.lam_bounds = bounds_t
        self.seed = int(seed)
        self.loss_fn = _ParametricLoss(base_loss=getattr(model, "loss_fn", StandardLoss()))

    def with_lams(self, lams: jax.Array) -> "ParametricWrapper":
        lams_arr = jnp.asarray(lams).reshape(-1)
        is_pin = lambda leaf: isinstance(leaf, _ParametricInput)
        new_model = eqx.tree_at(
            lambda m: jax.tree.leaves(m, is_leaf=is_pin),
            self.model,
            [eqx.tree_at(lambda x: x.current_lams, p, lams_arr) for p in jax.tree.leaves(self.model, is_leaf=is_pin)],
        )
        if isinstance(new_model, MPINN):
            new_pinns = tuple(eqx.tree_at(lambda p: p.lam, p, lams_arr[i]) for i, p in enumerate(new_model.pinns))
            new_model = eqx.tree_at(lambda m: m.pinns, new_model, new_pinns)
        elif isinstance(new_model, PINN):
            new_model = eqx.tree_at(lambda p: p.lam, new_model, lams_arr[0])
        elif isinstance(new_model, SharedTrunkMPINN):
            new_model = eqx.tree_at(lambda m: m.lams, new_model, lams_arr)
        return eqx.tree_at(lambda w: w.model, self, new_model)

    @property
    def n_domains(self) -> int:
        return self.model.n_domains

    @property
    def trainable(self):
        projs = [p.proj for p in jax.tree.leaves(self.model, is_leaf=lambda x: isinstance(x, _ParametricInput))]
        return (self.model.trainable, projs)

    def with_trainable(self, new_pair) -> "ParametricWrapper":
        m_train, new_projs = new_pair
        m_upd = self.model.with_trainable(m_train)
        is_pin = lambda leaf: isinstance(leaf, _ParametricInput)
        m_upd = eqx.tree_at(
            lambda m: [p.proj for p in jax.tree.leaves(m, is_leaf=is_pin)],
            m_upd,
            new_projs,
        )
        return eqx.tree_at(lambda w: w.model, self, m_upd)

    def predict_domain(self, geometries: tuple | list, x: jax.Array) -> jax.Array:
        return self.model.predict_domain(geometries, x)

    def predict_for_lams(self, geometries: tuple | list, x: jax.Array, lams: tuple | list) -> jax.Array:
        return self.with_lams(jnp.asarray(lams)).predict_domain(geometries, x)


def parametric(
    lam_bounds: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    seed: int = 0,
):
    """Декоратор `@parametric(lam_bounds=..., seed=0)` для функций-фабрик и моделей."""
    def decorator(target):
        if isinstance(target, eqx.Module):
            return ParametricWrapper(target, lam_bounds=lam_bounds, seed=seed)

        @functools.wraps(target)
        def wrapped(*args, **kwargs):
            return ParametricWrapper(target(*args, **kwargs), lam_bounds=lam_bounds, seed=seed)

        return wrapped

    return decorator
