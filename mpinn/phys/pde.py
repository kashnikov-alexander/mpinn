"""Дифференциальные операторы стационарной теплопроводности (1D/2D/3D)."""

from __future__ import annotations
from collections.abc import Callable
from functools import wraps
import jax
import jax.numpy as jnp


def _pde_operator(fn: Callable) -> Callable:
    """Позволяет вызывать оператор и напрямую `pde_fn=laplace`, и как фабрику `pde_fn=laplace(source_fn=...)`."""
    @wraps(fn)
    def wrapper(model=None, x: jax.Array | None = None, lam=None, **kwargs):
        if model is None:
            return lambda m, pts, l_val: fn(m, pts, l_val, **kwargs)
        return fn(model, x, lam, **kwargs)

    return wrapper


def _lambda_and_derivative(T_pred: jax.Array, lam):
    if callable(lam):
        lambda_vals = jnp.asarray(lam(T_pred)).ravel()
        dlambda_dT = jax.vmap(jax.grad(lambda t: jnp.asarray(lam(t)).squeeze()))(T_pred)
    else:
        lambda_vals = jnp.full_like(T_pred, lam)
        dlambda_dT = jnp.zeros_like(T_pred)
    return lambda_vals, dlambda_dT


def _source(x: jax.Array, source_fn) -> jax.Array:
    if callable(source_fn):
        return jnp.asarray(source_fn(x)).ravel()
    return jnp.full((len(x),), source_fn)


@_pde_operator
def laplace(
    model,
    x: jax.Array,
    lam,
    source_fn=0.0,
    normalize_by_lambda: bool = False,
) -> jax.Array:
    """lam(T) * Laplacian(T) + lam'(T) * |grad T|^2 + f(x) = 0."""
    def predict_one(pt: jax.Array) -> jax.Array:
        return model(pt[None]).squeeze()

    def laplacian_and_grad_sq(pt: jax.Array):
        grad_fn = jax.grad(predict_one)
        g = grad_fn(pt)
        dim = len(pt)

        def diag_entry(i):
            e_i = jnp.zeros_like(pt).at[i].set(1.0)
            _, tangent = jax.jvp(grad_fn, (pt,), (e_i,))
            return tangent[i]

        lap = jnp.sum(jax.vmap(diag_entry)(jnp.arange(dim)))
        return lap, jnp.sum(g ** 2)

    laplacian, grad_sq = jax.vmap(laplacian_and_grad_sq)(x)
    T_pred = model(x).ravel()
    lambda_vals, dlambda_dT = _lambda_and_derivative(T_pred, lam)
    residual = lambda_vals * laplacian + dlambda_dT * grad_sq + _source(x, source_fn)

    if normalize_by_lambda:
        residual = residual / jnp.maximum(jnp.abs(lambda_vals), 1e-8)
    return residual


def _radial_1d(
    model,
    r: jax.Array,
    lam,
    curvature_dim: int,
    source_fn=0.0,
    normalize_by_lambda: bool = False,
) -> jax.Array:
    """Единый 1D-оператор для плоской стенки (curvature_dim=0), цилиндра (1) и сферы (2)."""
    def predict_one(r_pt):
        return model(r_pt.reshape(1, 1)).squeeze()

    r_flat = r.ravel()
    dT_dr = jax.vmap(jax.grad(predict_one))(r_flat)
    d2T_dr2 = jax.vmap(jax.grad(jax.grad(predict_one)))(r_flat)

    T_pred = model(r).ravel()
    lambda_vals, dlambda_dT = _lambda_and_derivative(T_pred, lam)
    geom_term = 0.0 if curvature_dim == 0 else curvature_dim * dT_dr / r_flat
    residual = (
        lambda_vals * (d2T_dr2 + geom_term)
        + dlambda_dT * (dT_dr ** 2)
        + _source(r, source_fn)
    )

    if normalize_by_lambda:
        residual = residual / jnp.maximum(jnp.abs(lambda_vals), 1e-8)
    return residual


@_pde_operator
def line_1d(model, x: jax.Array, lam, source_fn=0.0, normalize_by_lambda: bool = False) -> jax.Array:
    """1D декартова геометрия: d/dx(lam * dT/dx) + f(x) = 0."""
    return _radial_1d(model, x, lam, curvature_dim=0, source_fn=source_fn, normalize_by_lambda=normalize_by_lambda)


@_pde_operator
def cylinder_1d(model, r: jax.Array, lam, source_fn=0.0, normalize_by_lambda: bool = False) -> jax.Array:
    """1D радиальный цилиндр: (1/r) * d/dr(r * lam * dT/dr) + f(r) = 0."""
    return _radial_1d(model, r, lam, curvature_dim=1, source_fn=source_fn, normalize_by_lambda=normalize_by_lambda)


@_pde_operator
def sphere_1d(model, r: jax.Array, lam, source_fn=0.0, normalize_by_lambda: bool = False) -> jax.Array:
    """1D радиальная сфера: (1/r^2) * d/dr(r^2 * lam * dT/dr) + f(r) = 0."""
    return _radial_1d(model, r, lam, curvature_dim=2, source_fn=source_fn, normalize_by_lambda=normalize_by_lambda)
