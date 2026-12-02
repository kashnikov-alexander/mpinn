import jax
import jax.numpy as jnp
import pytest

from mpinn.geom import (
    Box2D,
    Circle,
    Annulus2D,
    Box3D,
    Sphere3D,
    Cylinder3D,
    HollowCylinder3D,
)


def test_annulus_interior_exact_count(rng_key):
    geom = Annulus2D(center=(0.0, 0.0), R_outer=2.05, R_inner=2.0)
    pts = geom.sample_interior(250, rng=rng_key)
    assert pts.shape == (250, 2)
    assert bool(jnp.all(geom.is_inside(pts)))


def test_hollow_cylinder_3d_interior(rng_key):
    geom = HollowCylinder3D(center_xy=(1.0, -1.0), R_outer=3.0, R_inner=1.5, z0=0.0, z1=5.0)
    pts = geom.sample_interior(300, rng=rng_key)
    assert pts.shape == (300, 3)
    assert bool(jnp.all(geom.is_inside(pts)))


def test_sobol_sampler_shape(rng_key):
    geom = Box2D(-1.0, 1.0, -2.0, 2.0)
    pts = geom.sample_interior(128, rng=rng_key, method="sobol")
    assert pts.shape == (128, 2)
    assert bool(jnp.all(geom.is_inside(pts)))


def test_csg_annulus_normals_direction(rng_key):
    ring = Circle(0.0, 0.0, 4.0) - Circle(0.0, 0.0, 2.0)
    faces = ring.sample_boundary_by_name({"outer": 100, "outer_1": 100}, rng=rng_key, method="uniform")

    pts_out, norms_out = faces["outer"]
    pts_in, norms_in = faces["outer_1"]

    assert jnp.allclose(jnp.linalg.norm(norms_out, axis=1), 1.0, atol=1e-5)
    assert jnp.allclose(jnp.linalg.norm(norms_in, axis=1), 1.0, atol=1e-5)

    # На внешней границе нормаль сонаправлена с радиус-вектором, на внутренней — к центру
    assert float(jnp.mean(jnp.sum(pts_out * norms_out, axis=1))) > 0.0
    assert float(jnp.mean(jnp.sum(pts_in * norms_in, axis=1))) < 0.0


def test_find_interface_between_adjacent_boxes(rng_key):
    left_dom = Box2D(0.0, 1.0, 0.0, 2.0)
    right_dom = Box2D(1.0, 2.0, 0.0, 2.0)

    pts, norms = left_dom.find_interface(right_dom, n_points=80, rng=rng_key, method="uniform")
    assert pts.shape == (80, 2)
    assert jnp.allclose(pts[:, 0], 1.0, atol=1e-4)
    assert jnp.allclose(norms[:, 0], 1.0, atol=1e-4)
    assert jnp.allclose(norms[:, 1], 0.0, atol=1e-4)
