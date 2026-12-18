import jax
import jax.numpy as jnp

from mpinn.geom import Box2D, Annulus2D
from mpinn.phys import (
    laplace,
    line_1d,
    cylinder_1d,
    sphere_1d,
    DirichletBC,
    NeumannBC,
    RobinBC,
    AdiabaticBC,
    InterfaceBC,
    infer_scales,
)


def test_laplace_mms_constant_and_nonlinear():
    # T(x, y) = x^2 + 2*y^2 + x*y => grad T = (2x + y, 4y + x), Laplacian(T) = 6
    def analytical_model(xy):
        x, y = xy[:, 0], xy[:, 1]
        return (x ** 2 + 2.0 * y ** 2 + x * y).reshape(-1, 1)

    pts = jnp.array([[1.0, 2.0], [-0.5, 1.5], [0.0, -1.0]])

    # 1. Постоянная lam = 3.0
    res_const = laplace(analytical_model, pts, lam=3.0, source_fn=0.0)
    assert jnp.allclose(res_const, 18.0, atol=1e-4)

    # 2. Нелинейная lam(T) = 1.0 + 0.5 * T => lam'(T) = 0.5
    lam_fn = lambda T: 1.0 + 0.5 * T
    res_nonlin = laplace(analytical_model, pts, lam=lam_fn, source_fn=0.0)

    T_v = analytical_model(pts).ravel()
    gx = 2.0 * pts[:, 0] + pts[:, 1]
    gy = 4.0 * pts[:, 1] + pts[:, 0]
    expected = (1.0 + 0.5 * T_v) * 6.0 + 0.5 * (gx ** 2 + gy ** 2)
    assert jnp.allclose(res_nonlin, expected, atol=1e-3)


def test_1d_radial_operators_harmonic_solutions():
    r = jnp.linspace(1.5, 4.0, 30).reshape(-1, 1)

    # Цилиндр: T(r) = ln(r) является точным решением (1/r) d/dr (r dT/dr) = 0
    cyl_model = lambda x: jnp.log(x)
    assert jnp.allclose(cylinder_1d(cyl_model, r, lam=5.0), 0.0, atol=1e-4)

    # Сфера: T(r) = 1 / r является точным решением (1/r^2) d/dr (r^2 dT/dr) = 0
    sph_model = lambda x: 1.0 / x
    assert jnp.allclose(sphere_1d(sph_model, r, lam=5.0), 0.0, atol=1e-4)


def test_bc_and_interface_contact_resistance():
    # T_A(x) = 300 - 10 * x, lam_A = 2.0 => поток q_x = -lam_A * dT_A/dx = +20
    # На стыке x = 1 при R_contact = 0.25 скачок температуры T_A - T_B = 0.25 * 20 = 5.0
    # T_A(1) = 290 => T_B(1) = 285. При lam_B = 4.0 наклон dT_B/dx = -5 => T_B(x) = 290 - 5 * x
    class DummyPINN:
        def __init__(self, fn, lam):
            self.net = fn
            self.lam = lam

    pinn_a = DummyPINN(lambda xy: (300.0 - 10.0 * xy[:, 0]).reshape(-1, 1), lam=2.0)
    pinn_b = DummyPINN(lambda xy: (290.0 - 5.0 * xy[:, 0]).reshape(-1, 1), lam=4.0)

    pts = jnp.array([[1.0, 0.0], [1.0, 1.0]])
    norms = jnp.array([[1.0, 0.0], [1.0, 0.0]])

    iface = InterfaceBC(
        points=pts,
        normals=norms,
        pair_idx=(0, 1),
        pair_names=("A", "B"),
        R_contact=0.25,
    )
    res_T, res_flux = iface.residuals(pinn_a, pinn_b)
    assert jnp.allclose(res_T, 0.0, atol=1e-5)
    assert jnp.allclose(res_flux, 0.0, atol=1e-5)

    # Проверка RobinBC: -lam_A * dT_A/dn = h * (T_A - T_inf) => 20 = 2.0 * (290 - 280)
    rob = RobinBC(points=pts, normals=norms, h=2.0, T_inf=280.0)
    assert jnp.allclose(rob.residual(pinn_a.net, pinn_a.lam), 0.0, atol=1e-5)


def test_infer_scales_isotropic_and_bc_hierarchy():
    # Сильно вытянутый домен 100 x 1: L_ref должен быть изотропным (50.0)
    g0 = Box2D(0.0, 50.0, 0.0, 1.0)
    g1 = Box2D(50.0, 100.0, 0.0, 1.0)

    pts = jnp.array([[0.0, 0.5]])
    norms = jnp.array([[1.0, 0.0]])
    bcs = (
        (DirichletBC(points=pts, T=300.0),),
        (NeumannBC(points=pts, normals=norms, q=-20.0),),
    )

    scales = infer_scales(geometries=(g0, g1), bcs=bcs, lams=(1.0, 32.0))
    assert jnp.isclose(scales.L_ref, 50.0)
    assert jnp.isclose(scales.T_ref, 300.0)
    # T_scale = q_max * L_ref / lam_min = 20 * 50 / 1 = 1000.0
    assert jnp.isclose(scales.T_scale, 1000.0)
    # Изотропный бокс имеет одинаковую ширину по X и по Y (100 x 100)
    span = scales.x_max_iso - scales.x_min_iso
    assert jnp.allclose(span, jnp.array([100.0, 100.0]))
