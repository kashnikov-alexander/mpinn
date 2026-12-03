import jax
import jax.numpy as jnp

from mpinn.models import (
    MLP,
    ModifiedMLP,
    FourierFeatures,
    ScaledNet,
    HardBCWrapper,
)


def test_networks_forward_shapes(rng_key):
    x = jax.random.uniform(rng_key, (16, 2))
    k1, k2, k3 = jax.random.split(rng_key, 3)

    fc = MLP(din=2, dmid=32, dout=1, num_layers=3, key=k1)
    mod = ModifiedMLP(din=2, dmid=32, dout=1, num_layers=3, key=k2)
    rff = FourierFeatures(
        din=2,
        num_frequencies=16,
        base_net=MLP(din=32, dmid=32, dout=1, num_layers=3, key=k3),
        key=k3,
    )

    for net in (fc, mod, rff):
        out = net(x)
        assert out.shape == (16, 1)
        assert bool(jnp.all(jnp.isfinite(out)))


def test_hard_bc_wrapper_exact_on_boundary(rng_key):
    # Граница Дирихле: окружность r = 2.0, T = 300.0
    base = MLP(din=2, dmid=32, dout=1, num_layers=3, key=rng_key)
    dist_fn = lambda xy: jnp.linalg.norm(xy, axis=1) - 2.0
    hard_net = HardBCWrapper(net=base, distance_fn=dist_fn, boundary_val=300.0)

    theta = jnp.linspace(0.0, 2.0 * jnp.pi, 50)
    bd_pts = jnp.column_stack([2.0 * jnp.cos(theta), 2.0 * jnp.sin(theta)])
    preds = hard_net(bd_pts).ravel()
    assert jnp.allclose(preds, 300.0, atol=1e-5)
