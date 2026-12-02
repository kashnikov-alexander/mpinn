import os
import jax
import jax.numpy as jnp
import optax

from mpinn.geom import Box2D
from mpinn.phys import line_1d, DirichletBC, InterfaceBC
from mpinn.models import MLP, ScaledNet, PINN, MPINN
from mpinn.core import MultiDomainData, TrainConfig, fit, evaluate
from mpinn.utils import save_model, load_model, save_experiment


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
    g0 = Box2D(0.0, 1.0, -0.5, 0.5)
    g1 = Box2D(1.0, 2.0, -0.5, 0.5)

    x0 = jnp.linspace(0.0, 1.0, 50).reshape(-1, 1)
    x1 = jnp.linspace(1.0, 2.0, 50).reshape(-1, 1)

    bc_l = [DirichletBC(points=jnp.array([[0.0]]), T=300.0)]
    bc_r = [DirichletBC(points=jnp.array([[2.0]]), T=410.0)]
    iface = InterfaceBC(
        points=jnp.array([[1.0]]),
        normals=jnp.array([[1.0]]),
        pair_idx=(0, 1),
        pair_names=("left", "right"),
    )

    def exact_1d(x):
        xv = x.ravel()
        return jnp.where(xv <= 1.0, 300.0 + 100.0 * xv, 400.0 + 10.0 * (xv - 1.0)).reshape(-1, 1)

    x_test = jnp.linspace(0.0, 2.0, 100).reshape(-1, 1)
    from mpinn.phys import infer_scales
    scales = infer_scales((g0, g1), (tuple(bc_l), tuple(bc_r)), lams=(1.0, 10.0))

    # Используем 1D-совместимые обёртки геометрии для predict
    class Interval1D:
        def __init__(self, a, b):
            self.a, self.b = a, b
        def is_inside(self, x):
            xv = x.ravel()
            return (xv >= self.a) & (xv <= self.b)

    data = MultiDomainData(
        geometries=(Interval1D(0.0, 1.0), Interval1D(1.0, 2.0)),
        colloc=(x0, x1),
        bcs=(tuple(bc_l), tuple(bc_r)),
        interfaces=(iface,),
        sources=(0.0, 0.0),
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
    assert history["loss_components"].shape == (600, 7)

    metrics, preds_before, _ = evaluate(trained, data)
    assert metrics["rl2"] < 0.02

    # Проверка сохранения/загрузки .eqx и CSV
    model_file = str(tmp_path / "test_model.eqx")
    csv_file = str(tmp_path / "results.csv")
    cfg = TrainConfig(n_epochs=600, experiment_name="test_1d_wall", arch="3x32")

    save_experiment(trained, data, cfg, metrics, training_time_sec=0.5, csv_path=csv_file, model_path=model_file)
    assert os.path.exists(model_file)
    assert os.path.exists(csv_file)

    restored = load_model(model_file, mpinn)
    _, preds_after, _ = evaluate(restored, data)
    assert jnp.allclose(preds_before, preds_after, atol=1e-6)
