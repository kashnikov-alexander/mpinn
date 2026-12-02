import os
import sys
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.6"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"

import jax
jax.config.update("jax_compilation_cache_dir", "./.jax_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import time
import jax.numpy as jnp
import optax

from mpinn.geom import Annulus2D
from mpinn.phys import DirichletBC, NeumannBC, InterfaceBC, laplace, multilayer_cylinder_exact
from mpinn.models import MLP, MPINN
from mpinn.core import MultiDomainData, fit, evaluate


# ===================== 1. Параметры задачи =====================
R = (2.0, 4.0, 6.0, 8.0)
LAMS = (1.0, 32.0, 1.0)
T_IN = 300.0
Q_PHYS = -20.0

ARCHS = ((4, 64), (4, 32), (4, 64))
ARCH_STR = "_".join(f"{l}x{w}" for l, w in ARCHS)
METHOD = "latin_hypercube"

EPOCHS = 16_000
DECAY_START = 8800
LR_OUTER_INIT, LR_OUTER_END = 1e-3, 5e-5
LR_MID_INIT = 5e-4
LR_ALPHA = LR_OUTER_END / LR_OUTER_INIT


def main():
    # ===================== 2. Декларативная сборка данных и модели =====================
    geom_0, geom_1, geom_2 = tuple(Annulus2D(R_outer=R[i + 1], R_inner=R[i]) for i in range(3))
    geoms = (geom_0, geom_1, geom_2)
    k_d, k_in, k_out, k_01, k_12, k_net = jax.random.split(jax.random.PRNGKey(0), 6)

    data = MultiDomainData(
        geometries=geoms,
        n_colloc=(1500, 800, 1500),
        method=METHOD,
        bcs=(
            [DirichletBC.from_face(geom_0, "outer_1", T=T_IN, n_points=300, rng=k_in, method="uniform")],
            [],
            [NeumannBC.from_face(geom_2, "outer", q=Q_PHYS, n_points=400, rng=k_out, method="uniform")],
        ),
        interfaces=(
            InterfaceBC.from_domains(geoms, pair=(0, 1), sides=("outer", "outer_1"), n_points=400, rng=k_01, method="uniform"),
            InterfaceBC.from_domains(geoms, pair=(1, 2), sides=("outer", "outer_1"), n_points=400, rng=k_12, method="uniform"),
        ),
        lams=LAMS,
        normalize_residuals=True,
        test_resolution=35,
        exact_fn=multilayer_cylinder_exact(radii=R, lams=LAMS, T0=T_IN, outer_bc="neumann", q=Q_PHYS),
        key=k_d,
    )

    mpinn = MPINN.from_data(
        data,
        archs=ARCHS,
        pde_fn=laplace,
        lams=LAMS,
        net_cls=MLP,
        weights=(2.0, 5.0, 5.0, 0.0, 5.0, 5.0),
        key=k_net,
    )

    # ===================== 3. Оптимизаторы и обучение =====================
    sched_outer = optax.join_schedules(
        schedules=[
            optax.constant_schedule(LR_OUTER_INIT),
            optax.cosine_decay_schedule(LR_OUTER_INIT, decay_steps=EPOCHS - DECAY_START, alpha=LR_ALPHA),
        ],
        boundaries=(DECAY_START,),
    )
    sched_mid = optax.join_schedules(
        schedules=[
            optax.constant_schedule(LR_MID_INIT),
            optax.cosine_decay_schedule(LR_MID_INIT, decay_steps=EPOCHS - DECAY_START, alpha=LR_ALPHA),
        ],
        boundaries=(DECAY_START,),
    )
    txs = (optax.adam(sched_outer), optax.adam(sched_mid), optax.adam(sched_outer))

    t0 = time.perf_counter()
    mpinn_trained, _, losses = fit(mpinn, data, txs, n_epochs=EPOCHS)
    jax.block_until_ready(losses)
    dt_train = time.perf_counter() - t0

    # ===================== 4. Оценка и вывод метрик =====================
    metrics, t_pred, y_true = evaluate(mpinn_trained, data)
    _, aux_final = mpinn_trained.loss_fn(mpinn_trained, data)
    L_pde, L_bc, L_dir, L_neu, L_rob, L_if_T, L_if_flux = [float(v) for v in aux_final]

    n_params = sum(
        x.size for x in jax.tree_util.tree_leaves(mpinn_trained.pinns)
        if hasattr(x, "size") and jnp.issubdtype(x.dtype, jnp.inexact)
    )
    first_pinn, *_ = mpinn_trained.pinns
    first_dev, *_ = jax.devices()
    net_type = type(first_pinn.net.base).__name__

    print("=" * 68)
    print(f"BENCHMARK: 2D Multilayer Cylinder | {ARCH_STR} | {net_type} | {METHOD}")
    print("=" * 68)
    print(f"Устройство JAX     : {first_dev}")
    print(f"Параметры модели   : {n_params:,} весов | Веса loss={mpinn_trained.weights}")
    print(f"Расписание LR      : outer={LR_OUTER_INIT:g}->{LR_OUTER_END:g}, mid={LR_MID_INIT:g} (decay@{DECAY_START})")
    print(f"Масштабы ScaleInfo : L_ref={data.scales.L_ref:.2f} м, T_ref={data.scales.T_ref:.1f} К, T_scale={data.scales.T_scale:.1f} К")
    print(f"Точки выборки      : PDE={sum(len(c) for c in data.colloc)}, BC={sum(len(b.points) for bs in data.bcs for b in bs)}, IF={sum(len(i.points) for i in data.interfaces)}, Test={len(data.x_test)}")
    print("-" * 68)
    print(f"Время обучения     : {dt_train:.2f} с ({EPOCHS} эпох | {EPOCHS / dt_train:.0f} эпох/с)")
    print(f"Финальный Loss     : {float(losses[-1]):.4e}")
    print(
        f"Компоненты Loss    : PDE={L_pde:.3e} | Dir={L_dir:.3e} | Neu={L_neu:.3e} | "
        f"IF_T={L_if_T:.3e} | IF_flux={L_if_flux:.3e}"
    )
    print("-" * 68)
    print("Метрики точности (общие по всей области):")
    for k, v in metrics.items():
        unit = " К" if k in ("max_error", "mae", "rmse") else (" К²" if k == "mse" else "")
        print(f"  {k:<12}: {v:.6e}{unit}")

    print("-" * 68)
    print("Точность по отдельным слоям:")
    r_test = jnp.linalg.norm(data.x_test, axis=1)
    for i, name in enumerate(("inner (λ=1)", "mid (λ=32)", "outer (λ=1)")):
        mask = (r_test >= R[i]) & (r_test <= R[i + 1])
        diff_i = t_pred[mask] - y_true[mask]
        rl2_i = float(jnp.linalg.norm(diff_i) / (jnp.linalg.norm(y_true[mask]) + 1e-12))
        max_i = float(jnp.max(jnp.abs(diff_i)))
        mae_i = float(jnp.mean(jnp.abs(diff_i)))
        print(f"  Слой {i} [{name:<13}]: RL2={rl2_i:.4e} | max_err={max_i:.4e} К | MAE={mae_i:.4e} К")
    print("=" * 68)


if __name__ == "__main__":
    main()
