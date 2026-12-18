import os
import jax
import jax.numpy as jnp
import optax

from mpinn.geom import Box2D, Interval
from mpinn.phys import line_1d, DirichletBC, InterfaceBC, infer_scales
from mpinn.models import MLP, ScaledNet, PINN, MPINN
from mpinn.core import MultiDomainData, fit, evaluate
from mpinn.utils import save_model, load_model, save_results_to_csv


def test_multidomain_slice_preserves_pytree_structure(rng_key):
    doms = {"left": Box2D(0.0, 1.0, 0.0, 1.0), "right": Box2D(1.0, 2.0, 0.0, 1.0)}
    bd_l = doms["left"].sample_boundary_by_name({"left": 40}, rng=rng_key)
    iface = InterfaceBC.from_domains(doms, pair=("left", "right"), n_points=40, rng=rng_key)

    data = MultiDomainData(
        geometries=(doms["left"], doms["right"]),
        n_colloc=[100, 100],
        bcs=([DirichletBC(points=bd_l["left"][0], T=300.0)], []),
        interfaces=[iface],
        lams=(1.0, 10.0),
        key=rng_key,
    )

    k1, k2 = jax.random.split(rng_key)
    b1 = data.slice(k1, batch_size=16)
    b2 = data.slice(k2, batch_size=16)

    assert jax.tree.structure(b1) == jax.tree.structure(b2)
    assert b1.colloc[0].shape == (16, 2)
    assert b1.interfaces[0].points.shape == (16, 2)


def test_1d_two_layer_wall_convergence_and_io(tmp_path, rng_key):
    # 1D двухслойная стенка: x in [0, 1] (lam=1), x in [1, 2] (lam=10)
    # T(0) = 300, T(2) = 410 => поток q = 100 => T(1) = 400
    g0 = Interval(0.0, 1.0)
    g1 = Interval(1.0, 2.0)

    x0 = jnp.linspace(0.0, 1.0, 50).reshape(-1, 1)
    x1 = jnp.linspace(1.0, 2.0, 50).reshape(-1, 1)

    bc_l = [DirichletBC.from_face(g0, "left", T=300.0, n_points=1, rng=rng_key)]
    bc_r = [DirichletBC.from_face(g1, "right", T=410.0, n_points=1, rng=rng_key)]
    iface = InterfaceBC.from_domains({"left": g0, "right": g1}, pair=("left", "right"), n_points=1, rng=rng_key)

    def exact_1d(x):
        xv = x.ravel()
        return jnp.where(xv <= 1.0, 300.0 + 100.0 * xv, 400.0 + 10.0 * (xv - 1.0)).reshape(-1, 1)

    x_test = jnp.linspace(0.0, 2.0, 100).reshape(-1, 1)
    scales = infer_scales((g0, g1), (tuple(bc_l), tuple(bc_r)), lams=(1.0, 10.0))

    data = MultiDomainData(
        geometries=(g0, g1),
        colloc=(x0, x1),
        bcs=(tuple(bc_l), tuple(bc_r)),
        interfaces=(iface,),
        scales=scales,
        x_test=x_test,
        y_exact=exact_1d(x_test).ravel(),
    )

    k1, k2 = jax.random.split(rng_key)
    net0 = ScaledNet(MLP(1, 32, 1, 3, key=k1), jnp.array([0.0]), jnp.array([2.0]), scales.T_ref, scales.T_scale)
    net1 = ScaledNet(MLP(1, 32, 1, 3, key=k2), jnp.array([0.0]), jnp.array([2.0]), scales.T_ref, scales.T_scale)

    mpinn = MPINN(
        pinns=(
            PINN(net0, line_1d, lam=1.0),
            PINN(net1, line_1d, lam=10.0),
        ),
        weights=(1.0, 1.0, 1.0, 0.0, 1.0, 1.0),
    )

    tx = optax.adam(2e-3)
    trained, opt_state, history = fit(mpinn, data, tx, n_epochs=600)
    assert history["total_loss"].shape == (600,)
    assert history["loss_components"].shape == (600, 6)

    metrics, preds_before, _ = evaluate(trained, data)
    assert metrics["rl2"] < 0.02

    # Проверка сохранения/загрузки .eqx и CSV
    model_file = str(tmp_path / "test_model.eqx")
    csv_file = str(tmp_path / "results.csv")

    save_model(model_file, trained)
    save_results_to_csv({"rl2": metrics["rl2"], "max_error": metrics["max_error"]}, csv_path=csv_file)

    assert os.path.exists(model_file)
    assert os.path.exists(csv_file)

    restored = load_model(model_file, mpinn)
    _, preds_after, _ = evaluate(restored, data)
    assert jnp.allclose(preds_before, preds_after, atol=1e-6)
