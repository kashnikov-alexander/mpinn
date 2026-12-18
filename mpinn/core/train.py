"""Лаконичное ядро обучения (единый train_step, блочный scan, callbacks, L-BFGS) и оценки точности."""

from __future__ import annotations
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from ..models.pinn import PINN, MPINN
from .data import MultiDomainData


def normalize_tx(tx, n_domains: int) -> optax.GradientTransformation:
    """Приводит один tx или кортеж (tx_0, tx_1, ...) к единому GradientTransformation."""
    if isinstance(tx, (tuple, list)) and not isinstance(tx, optax.GradientTransformation):
        if n_domains == 1 and len(tx) == 1:
            (single_tx,) = tx
            return single_tx
        if len(tx) != n_domains:
            raise ValueError(f"Ожидалось {n_domains} оптимизаторов, получено {len(tx)}")
        transforms = {f"dom_{i}": tx[i] for i in range(n_domains)}
        label_fn = lambda params: tuple(jax.tree.map(lambda _: f"dom_{i}", params[i]) for i in range(n_domains))
        return optax.multi_transform(transforms, label_fn)
    return tx


def _trainable_spec(model: PINN | MPINN):
    """Фиксирует маску обучаемых массивов вне JIT, чтобы Python-скаляры (T_ref, T_scale) не попадали в grads."""
    return jax.tree.map(eqx.is_inexact_array, model.trainable)


def init_opt_state(model: PINN | MPINN, tx):
    """Инициализирует состояние оптимизатора для любой модели (PINN или MPINN)."""
    tx_unified = normalize_tx(tx, model.n_domains)
    params, _ = eqx.partition(model.trainable, _trainable_spec(model))
    return tx_unified.init(params)


@eqx.filter_jit
def train_step(
    model: PINN | MPINN,
    opt_state,
    data: MultiDomainData,
    tx: optax.GradientTransformation,
    step: int | jax.Array = 0,
    filter_spec=None,
):
    """Единый шаг обучения (единственный источник градиентного обновления в библиотеке)."""
    spec = _trainable_spec(model) if filter_spec is None else filter_spec
    params, static = eqx.partition(model.trainable, spec)

    def loss_fn(p):
        m = model.with_trainable(eqx.combine(p, static))
        return m.loss_fn(m, data, step)

    (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(params)
    updates, new_opt_state = tx.update(grads, opt_state, params)
    new_model = model.with_trainable(eqx.apply_updates(eqx.combine(params, static), updates))
    return new_model, new_opt_state, loss, aux


@eqx.filter_jit
def _scan_chunk(
    model: PINN | MPINN,
    opt_state,
    data: MultiDomainData,
    tx: optax.GradientTransformation,
    steps: jax.Array,
    filter_spec,
):
    """Прогоняет блок эпох `steps` на GPU через jax.lax.scan поверх train_step."""
    def body_fn(carry, step_idx):
        m, st = carry
        new_m, new_st, loss, aux = train_step(m, st, data, tx, step_idx, filter_spec)
        return (new_m, new_st), (loss, jnp.stack(aux))

    (final_m, final_st), (losses, aux_all) = jax.lax.scan(body_fn, (model, opt_state), steps)
    return final_m, final_st, losses, aux_all


def fit(
    model: PINN | MPINN,
    data: MultiDomainData,
    tx,
    n_epochs: int,
    opt_state=None,
    chunk_size: int | None = None,
    callbacks: tuple | list = (),
    start_step: int = 0,
):
    """Блочное обучение через jax.lax.scan с поддержкой callbacks и единым API для PINN и MPINN."""
    n_epochs = int(n_epochs)
    tx_unified = normalize_tx(tx, model.n_domains)
    spec = _trainable_spec(model)
    opt_state = init_opt_state(model, tx_unified) if opt_state is None else opt_state
    chunk = max(1, min(int(chunk_size or (250 if callbacks else n_epochs)), n_epochs))

    losses_list, aux_list = [], []
    curr_model, curr_state, curr_data = model, opt_state, data

    for s in range(0, n_epochs, chunk):
        e = min(s + chunk, n_epochs)
        steps_vec = jnp.arange(start_step + s, start_step + e)
        curr_model, curr_state, l_chunk, a_chunk = _scan_chunk(
            curr_model, curr_state, curr_data, tx_unified, steps_vec, spec
        )
        losses_list.append(l_chunk)
        aux_list.append(a_chunk)

        stop = False
        for cb in callbacks:
            curr_model, curr_data, cb_stop = cb.on_chunk_end(
                start_step + e, curr_model, curr_data, l_chunk, a_chunk
            )
            stop = stop or bool(cb_stop)
        if stop:
            break

    for cb in callbacks:
        curr_model = cb.on_train_end(curr_model)

    all_losses = jnp.concatenate(losses_list, axis=0)
    history = {
        "steps": jnp.arange(start_step + 1, start_step + len(all_losses) + 1),
        "total_loss": all_losses,
        "loss_components": jnp.concatenate(aux_list, axis=0),
    }
    return curr_model, curr_state, history


def fit_lbfgs(
    model: PINN | MPINN,
    data: MultiDomainData,
    n_steps: int = 500,
    memory_size: int = 50,
    max_linesearch_steps: int = 20,
    frozen_step: int = 10_000_000,
    start_step: int = 0,
):
    """Квазиньютоновский дожим второго порядка через optax.lbfgs после Adam."""
    import warnings

    params, static = eqx.partition(model.trainable, _trainable_spec(model))
    leaves = jax.tree.leaves(params)
    if any(getattr(lf, "dtype", None) == jnp.float32 for lf in leaves):
        warnings.warn(
            "fit_lbfgs запущен с параметрами float32: линейный поиск может остановиться досрочно. "
            "Рекомендуется включить jax.config.update('jax_enable_x64', True).",
            RuntimeWarning,
            stacklevel=2,
        )

    tx = optax.lbfgs(memory_size=memory_size, linesearch=optax.scale_by_zoom_linesearch(max_linesearch_steps))
    opt_state = tx.init(params)

    def value_and_grad_fn(p):
        m = model.with_trainable(eqx.combine(p, static))
        return m.loss_fn(m, data, frozen_step)

    @eqx.filter_jit
    def _lbfgs_scan(p0, st0):
        def step_fn(carry, _):
            p, st = carry
            (loss, aux), grads = eqx.filter_value_and_grad(value_and_grad_fn, has_aux=True)(p)
            updates, new_st = tx.update(
                grads, st, p, value=loss, grad=grads, value_fn=lambda x: value_and_grad_fn(x)[0]
            )
            return (eqx.apply_updates(p, updates), new_st), (loss, jnp.stack(aux))

        return jax.lax.scan(step_fn, (p0, st0), None, length=int(n_steps))

    (final_p, final_st), (losses, aux_all) = _lbfgs_scan(params, opt_state)
    history = {
        "steps": jnp.arange(int(start_step) + 1, int(start_step) + int(n_steps) + 1),
        "total_loss": losses,
        "loss_components": aux_all,
    }
    return model.with_trainable(eqx.combine(final_p, static)), final_st, history


def predict(model: PINN | MPINN, data_or_geoms: MultiDomainData | tuple | list, x: jax.Array) -> jax.Array:
    """Возвращает T_pred формы (N, 1)."""
    geometries = data_or_geoms.geometries if isinstance(data_or_geoms, MultiDomainData) else data_or_geoms
    return model.predict_domain(geometries, x)


def evaluate(
    model: PINN | MPINN,
    data: MultiDomainData,
    x_test: jax.Array | None = None,
    exact_fn: Callable | None = None,
) -> tuple[dict[str, float], jax.Array, jax.Array]:
    """Считает метрики точности (RL2, max_error, MAE, MSE, RMSE, MAPE) после обучения."""
    pts = x_test if x_test is not None else data.x_test
    if pts is None:
        raise ValueError("Не переданы тестовые точки.")

    if exact_fn is not None:
        y_true = exact_fn(pts).ravel()
    elif data.y_exact is not None:
        y_true = data.y_exact.ravel()
    else:
        raise ValueError("Не передано эталонное решение.")

    t_pred = predict(model, data.geometries, pts).ravel()
    if int(jnp.sum(jnp.isnan(t_pred))) > 0:
        raise ValueError("Часть тестовых точек лежит вне доменов geometries.")

    diff = t_pred - y_true
    mse = float(jnp.mean(diff ** 2))
    metrics = {
        "rl2": float(jnp.linalg.norm(diff) / (jnp.linalg.norm(y_true) + 1e-12)),
        "max_error": float(jnp.max(jnp.abs(diff))),
        "mae": float(jnp.mean(jnp.abs(diff))),
        "mse": mse,
        "rmse": float(jnp.sqrt(mse)),
        "mape": float(jnp.mean(jnp.abs(diff / (jnp.abs(y_true) + 1e-8)))),
    }
    return metrics, t_pred, y_true
