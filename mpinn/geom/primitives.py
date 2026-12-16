"""Фабрики 2D/3D примитивов (Box2D, Circle, Annulus2D, Box3D, Sphere3D, Cylinder3D, HollowCylinder3D)."""

from __future__ import annotations
import jax
import jax.numpy as jnp
from .sdf import SDFGeometry


def _sdf_box(x: jax.Array, lo: jax.Array, hi: jax.Array) -> jax.Array:
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    q = jnp.abs(x - center) - half
    return jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1) + jnp.minimum(
        jnp.max(q, axis=-1), 0.0
    )


def _sdf_sphere(x: jax.Array, center: jax.Array, r: float) -> jax.Array:
    return jnp.linalg.norm(x - center, axis=-1) - r


def _sdf_cylinder_z(x: jax.Array, center_xy: jax.Array, r: float, z0: float, z1: float) -> jax.Array:
    d_r = jnp.linalg.norm(x[..., :2] - center_xy, axis=-1) - r
    z_mid = 0.5 * (z0 + z1)
    z_half = 0.5 * (z1 - z0)
    d_z = jnp.abs(x[..., 2] - z_mid) - z_half
    q = jnp.stack([d_r, d_z], axis=-1)
    return jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1) + jnp.minimum(
        jnp.max(q, axis=-1), 0.0
    )


def Interval(x0: float = 0.0, x1: float = 1.0) -> SDFGeometry:
    """1D отрезок [x0, x1] в формате SDFGeometry с гранями 'left' и 'right'."""
    if float(x1) <= float(x0):
        raise ValueError(f"Некорректные границы интервала: x0={x0}, x1={x1}")
    lo = jnp.array([x0])
    hi = jnp.array([x1])
    return SDFGeometry(
        sdf_fn=lambda x: _sdf_box(x, lo, hi),
        bounds=(lo, hi),
        primitive_name="interval",
        primitive_data={"lo": (float(x0),), "hi": (float(x1),)},
    )



def Box2D(x0: float, x1: float, y0: float, y1: float) -> SDFGeometry:
    lo = jnp.array([x0, y0])
    hi = jnp.array([x1, y1])
    return SDFGeometry(
        sdf_fn=lambda x: _sdf_box(x, lo, hi),
        bounds=(lo, hi),
        primitive_name="box2d",
        primitive_data={"lo": (float(x0), float(y0)), "hi": (float(x1), float(y1))},
    )


def Circle(cx: float, cy: float, r: float) -> SDFGeometry:
    c = jnp.array([cx, cy])
    return SDFGeometry(
        sdf_fn=lambda x: _sdf_sphere(x, c, r),
        bounds=(c - r, c + r),
        primitive_name="circle",
        primitive_data={"c": (float(cx), float(cy)), "r": float(r)},
    )


def Annulus2D(
    center: tuple[float, float] = (0.0, 0.0),
    R_outer: float = 1.0,
    R_inner: float = 0.0,
) -> SDFGeometry:
    """2D кольцо (или сплошной диск при R_inner == 0) через CSG."""
    if R_outer <= 0 or R_inner < 0 or R_inner >= R_outer:
        raise ValueError(f"Некорректные радиусы кольца: R_inner={R_inner}, R_outer={R_outer}")
    outer = Circle(center[0], center[1], R_outer)
    if R_inner == 0.0:
        return outer
    return outer - Circle(center[0], center[1], R_inner)


def Box3D(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> SDFGeometry:
    lo = jnp.array([x0, y0, z0])
    hi = jnp.array([x1, y1, z1])
    return SDFGeometry(
        sdf_fn=lambda x: _sdf_box(x, lo, hi),
        bounds=(lo, hi),
        primitive_name="box3d",
        primitive_data={
            "lo": (float(x0), float(y0), float(z0)),
            "hi": (float(x1), float(y1), float(z1)),
        },
    )


def Sphere3D(cx: float, cy: float, cz: float, r: float) -> SDFGeometry:
    c = jnp.array([cx, cy, cz])
    return SDFGeometry(
        sdf_fn=lambda x: _sdf_sphere(x, c, r),
        bounds=(c - r, c + r),
        primitive_name="sphere",
        primitive_data={"c": (float(cx), float(cy), float(cz)), "r": float(r)},
    )


def HollowSphere3D(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    R_outer: float = 1.0,
    R_inner: float = 0.0,
) -> SDFGeometry:
    """3D полая сфера (шаровой слой) через CSG."""
    if R_outer <= 0 or R_inner < 0 or R_inner >= R_outer:
        raise ValueError(f"Некорректные радиусы сферы: R_inner={R_inner}, R_outer={R_outer}")
    outer = Sphere3D(center[0], center[1], center[2], R_outer)
    if R_inner == 0.0:
        return outer
    return outer - Sphere3D(center[0], center[1], center[2], R_inner)


def Cylinder3D(cx: float, cy: float, r: float, z0: float, z1: float) -> SDFGeometry:
    c_xy = jnp.array([cx, cy])
    lo = jnp.array([cx - r, cy - r, z0])
    hi = jnp.array([cx + r, cy + r, z1])
    return SDFGeometry(
        sdf_fn=lambda x: _sdf_cylinder_z(x, c_xy, r, z0, z1),
        bounds=(lo, hi),
        primitive_name="cylinder3d",
        primitive_data={
            "c_xy": (float(cx), float(cy)),
            "r": float(r),
            "z0": float(z0),
            "z1": float(z1),
        },
    )


def HollowCylinder3D(
    center_xy: tuple[float, float] = (0.0, 0.0),
    R_outer: float = 1.0,
    R_inner: float = 0.0,
    z0: float = 0.0,
    z1: float = 1.0,
) -> SDFGeometry:
    """3D полый цилиндр вдоль оси Z через CSG."""
    outer = Cylinder3D(center_xy[0], center_xy[1], R_outer, z0, z1)
    if R_inner <= 0.0:
        return outer
    inner = Cylinder3D(center_xy[0], center_xy[1], R_inner, z0 - 1e-2, z1 + 1e-2)
    return outer - inner


def primitive_faces(
    geom: SDFGeometry, n: int, rng: jax.Array, method: str = "random"
) -> dict[str, tuple[jax.Array, jax.Array]]:
    """Аналитическая генерация точек и нормалей на гранях базовых примитивов."""
    name = geom.primitive_name
    data = geom.primitive_data

    def _sample_1d(k, a, b, count):
        if method == "uniform":
            return jnp.linspace(a, b, count).reshape(-1, 1)
        return jax.random.uniform(k, (count, 1), minval=a, maxval=b)

    if name == "interval":
        x0 = data["lo"][0]
        x1 = data["hi"][0]
        return {
            "left": (jnp.full((n, 1), x0), jnp.full((n, 1), -1.0)),
            "right": (jnp.full((n, 1), x1), jnp.full((n, 1), 1.0)),
        }

    if name == "box2d":
        lo, hi = data["lo"], data["hi"]
        keys = jax.random.split(rng, 4)
        yl = _sample_1d(keys[0], lo[1], hi[1], n)
        yr = _sample_1d(keys[1], lo[1], hi[1], n)
        xb = _sample_1d(keys[2], lo[0], hi[0], n)
        xt = _sample_1d(keys[3], lo[0], hi[0], n)
        return {
            "left":   (jnp.hstack([jnp.full((n, 1), lo[0]), yl]), jnp.tile(jnp.array([-1.0, 0.0]), (n, 1))),
            "right":  (jnp.hstack([jnp.full((n, 1), hi[0]), yr]), jnp.tile(jnp.array([1.0, 0.0]), (n, 1))),
            "bottom": (jnp.hstack([xb, jnp.full((n, 1), lo[1])]), jnp.tile(jnp.array([0.0, -1.0]), (n, 1))),
            "top":    (jnp.hstack([xt, jnp.full((n, 1), hi[1])]), jnp.tile(jnp.array([0.0, 1.0]), (n, 1))),
        }

    if name == "circle":
        c, r = data["c"], data["r"]
        if method == "uniform":
            theta = jnp.linspace(0.0, 2.0 * jnp.pi, n, endpoint=False)
        else:
            theta = jax.random.uniform(rng, (n,), minval=0.0, maxval=2.0 * jnp.pi)
        pts = jnp.column_stack([c[0] + r * jnp.cos(theta), c[1] + r * jnp.sin(theta)])
        norms = jnp.column_stack([jnp.cos(theta), jnp.sin(theta)])
        return {"outer": (pts, norms)}

    if name == "sphere":
        c = jnp.asarray(data["c"])
        r = data["r"]
        k1, k2 = jax.random.split(rng)
        phi = jax.random.uniform(k1, (n,), minval=0.0, maxval=2.0 * jnp.pi)
        cos_t = jax.random.uniform(k2, (n,), minval=-1.0, maxval=1.0)
        sin_t = jnp.sqrt(jnp.maximum(0.0, 1.0 - cos_t ** 2))
        norms = jnp.column_stack([sin_t * jnp.cos(phi), sin_t * jnp.sin(phi), cos_t])
        return {"outer": (c + r * norms, norms)}

    if name == "box3d":
        lo, hi = data["lo"], data["hi"]
        keys = jax.random.split(rng, 6)
        faces = {}
        axes = [("x", 0), ("y", 1), ("z", 2)]
        for idx, (ax_name, ax_i) in enumerate(axes):
            other = [j for j in range(3) if j != ax_i]
            for side_idx, (prefix, val, sign) in enumerate([("min", lo[ax_i], -1.0), ("max", hi[ax_i], 1.0)]):
                k1, k2 = jax.random.split(keys[idx * 2 + side_idx])
                c1 = jax.random.uniform(k1, (n, 1), minval=lo[other[0]], maxval=hi[other[0]])
                c2 = jax.random.uniform(k2, (n, 1), minval=lo[other[1]], maxval=hi[other[1]])
                cols = [None, None, None]
                cols[ax_i] = jnp.full((n, 1), val)
                cols[other[0]] = c1
                cols[other[1]] = c2
                norm_vec = jnp.zeros(3).at[ax_i].set(sign)
                faces[f"{ax_name}_{prefix}"] = (jnp.hstack(cols), jnp.tile(norm_vec, (n, 1)))
        return faces

    if name == "cylinder3d":
        c_xy, r, z0, z1 = data["c_xy"], data["r"], data["z0"], data["z1"]
        k1, k2, k3 = jax.random.split(rng, 3)
        if method == "uniform":
            n_side = max(int(jnp.sqrt(n)), 4)
            th_1d = jnp.linspace(0.0, 2.0 * jnp.pi, n_side, endpoint=False)
            z_1d = jnp.linspace(z0, z1, max(n // n_side, 2))
            TH, ZG = jnp.meshgrid(th_1d, z_1d, indexing="ij")
            theta, z = TH.ravel(), ZG.ravel()
        else:
            theta = jax.random.uniform(k1, (n,), minval=0.0, maxval=2.0 * jnp.pi)
            z = jax.random.uniform(k2, (n,), minval=z0, maxval=z1)
        side_pts = jnp.column_stack([c_xy[0] + r * jnp.cos(theta), c_xy[1] + r * jnp.sin(theta), z])
        side_norms = jnp.column_stack([jnp.cos(theta), jnp.sin(theta), jnp.zeros_like(theta)])

        k_r, k_t = jax.random.split(k3)
        rad = r * jnp.sqrt(jax.random.uniform(k_r, (n,)))
        ang = jax.random.uniform(k_t, (n,), minval=0.0, maxval=2.0 * jnp.pi)
        cap_xy = jnp.column_stack([c_xy[0] + rad * jnp.cos(ang), c_xy[1] + rad * jnp.sin(ang)])
        bot_pts = jnp.hstack([cap_xy, jnp.full((n, 1), z0)])
        top_pts = jnp.hstack([cap_xy, jnp.full((n, 1), z1)])
        return {
            "side":   (side_pts, side_norms),
            "bottom": (bot_pts, jnp.tile(jnp.array([0.0, 0.0, -1.0]), (n, 1))),
            "top":    (top_pts, jnp.tile(jnp.array([0.0, 0.0, 1.0]), (n, 1))),
        }

    raise ValueError(f"Неизвестный примитив: {name!r}")
