"""Базовый класс SDFGeometry с поддержкой CSG (+, -, &), гибридных нормалей и авто-стыковки."""

from __future__ import annotations
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp


def _clean_static_dict(d: dict | None) -> dict:
    """Переводит JAX/NumPy массивы внутри static-словаря в обычные Python tuple/float."""
    if not d:
        return {}
    out = {}
    for k, v in d.items():
        if hasattr(v, "ndim"):
            out[k] = float(v) if v.ndim == 0 else tuple(float(x) for x in v.ravel())
        else:
            out[k] = v
    return out


def csg_union(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.minimum(a, b)


def csg_intersection(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.maximum(a, b)


def csg_difference(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.maximum(a, -b)


class SDFGeometry(eqx.Module):
    """Универсальная 1D/2D/3D геометрия на основе Signed Distance Function (SDF)."""

    sdf_fn: Callable = eqx.field(static=True)
    bounds: tuple[jax.Array, jax.Array]
    dim: int = eqx.field(static=True)
    primitive_name: str | None = eqx.field(static=True, default=None)
    primitive_data: dict = eqx.field(static=True, default_factory=dict)
    children: tuple = ()
    face_prefix: str | None = eqx.field(static=True, default=None)

    def __init__(
        self,
        sdf_fn: Callable,
        bounds: tuple[jax.Array, jax.Array],
        primitive_name: str | None = None,
        primitive_data: dict | None = None,
        children: tuple = (),
        face_prefix: str | None = None,
    ):
        lo = jnp.asarray(bounds[0])
        hi = jnp.asarray(bounds[1])
        self.sdf_fn = sdf_fn
        self.bounds = (lo, hi)
        self.dim = int(lo.shape[0])
        self.primitive_name = primitive_name
        self.primitive_data = _clean_static_dict(primitive_data)
        self.children = children
        self.face_prefix = face_prefix

    def named(self, prefix: str) -> "SDFGeometry":
        """Возвращает копию геометрии с префиксом для всех её граней (Fluent API)."""
        return eqx.tree_at(lambda g: g.face_prefix, self, prefix, is_leaf=lambda x: x is None)

    @property
    def face_names(self) -> list[str]:
        """Возвращает список доступных имён граней (с учётом всех CSG-операций и префиксов)."""
        sample_faces = self._collect_faces(2, jax.random.PRNGKey(0), method="random")
        return list(sample_faces.keys())

    def is_inside(self, x: jax.Array) -> jax.Array:
        """Маска точек внутри или на границе домена (SDF <= 0)."""
        return self.sdf_fn(x) <= 0.0

    def outward_normals(self, x: jax.Array) -> jax.Array:
        """Единичные внешние нормали через градиент SDF (работает для любых CSG-комбинаций)."""
        def sdf_single(pt: jax.Array) -> jax.Array:
            return self.sdf_fn(pt[None])[0]

        grads = jax.vmap(jax.grad(sdf_single))(x)
        norms = jnp.linalg.norm(grads, axis=-1, keepdims=True)
        return grads / jnp.maximum(norms, 1e-12)

    def project_to_boundary(self, x: jax.Array, n_iters: int = 5) -> jax.Array:
        """Проекция точек на нулевой уровень SDF(x) = 0 методом Ньютона."""
        def proj_single(pt: jax.Array) -> jax.Array:
            def body(_, p):
                val = self.sdf_fn(p[None])[0]
                g = jax.grad(lambda y: self.sdf_fn(y[None])[0])(p)
                g_sq = jnp.maximum(jnp.sum(g ** 2), 1e-12)
                return p - val * g / g_sq

            return jax.lax.fori_loop(0, n_iters, body, pt)

        return jax.vmap(proj_single)(x)

    def sample_interior(
        self,
        n_points: int,
        rng: jax.Array,
        method: str = "latin_hypercube",
    ) -> jax.Array:
        """Гарантированно набирает ровно n_points точек внутри домена."""
        from .samplers import sample_sdf_interior
        return sample_sdf_interior(self, n_points=n_points, rng=rng, method=method)

    def _primitive_faces(
        self, n: int, rng: jax.Array, method: str = "random"
    ) -> dict[str, tuple[jax.Array, jax.Array]]:
        from .primitives import primitive_faces
        return primitive_faces(self, n=n, rng=rng, method=method)

    def _collect_faces(
        self, n: int, rng: jax.Array, method: str = "random"
    ) -> dict[str, tuple[jax.Array, jax.Array]]:
        if not self.children:
            faces = self._primitive_faces(n, rng, method=method)
        else:
            a, b, op = self.children
            ka, kb = jax.random.split(rng)
            faces_a = a._collect_faces(n, ka, method=method)
            faces_b = b._collect_faces(n, kb, method=method)

            if op == "difference":
                faces_b = {k: (pts, -norms) for k, (pts, norms) in faces_b.items()}

            faces = dict(faces_a)
            for k, v in faces_b.items():
                new_k = k
                idx = 1
                while new_k in faces:
                    new_k = f"{k}_{idx}"
                    idx += 1
                faces[new_k] = v

        if self.face_prefix:
            faces = {f"{self.face_prefix}_{k}": v for k, v in faces.items()}
        return faces

    def sample_boundary_by_name(
        self,
        n_dict: dict[str, int],
        rng: jax.Array,
        method: str = "random",
        tol: float = 1e-4,
    ) -> dict[str, tuple[jax.Array, jax.Array]]:
        """Гарантированно набирает запрошенное число точек на каждой грани с учётом CSG-отсечения."""
        from .samplers import sample_sdf_boundary_by_name
        return sample_sdf_boundary_by_name(self, n_dict=n_dict, rng=rng, method=method, tol=tol)

    def find_interface(
        self,
        other: "SDFGeometry",
        n_points: int,
        rng: jax.Array,
        method: str = "random",
        tol: float = 1e-3,
    ) -> tuple[jax.Array, jax.Array]:
        """Автоматически находит общую границу с соседним SDF-доменом и внешние нормали self."""
        from .samplers import find_sdf_interface
        return find_sdf_interface(self, other=other, n_points=n_points, rng=rng, method=method, tol=tol)

    # ============================================================ CSG-операторы
    def __add__(self, other: "SDFGeometry") -> "SDFGeometry":
        return SDFGeometry(
            sdf_fn=lambda x: csg_union(self.sdf_fn(x), other.sdf_fn(x)),
            bounds=(jnp.minimum(self.bounds[0], other.bounds[0]), jnp.maximum(self.bounds[1], other.bounds[1])),
            children=(self, other, "union"),
        )

    def __sub__(self, other: "SDFGeometry") -> "SDFGeometry":
        return SDFGeometry(
            sdf_fn=lambda x: csg_difference(self.sdf_fn(x), other.sdf_fn(x)),
            bounds=self.bounds,
            children=(self, other, "difference"),
        )

    def __and__(self, other: "SDFGeometry") -> "SDFGeometry":
        return SDFGeometry(
            sdf_fn=lambda x: csg_intersection(self.sdf_fn(x), other.sdf_fn(x)),
            bounds=(jnp.maximum(self.bounds[0], other.bounds[0]), jnp.minimum(self.bounds[1], other.bounds[1])),
            children=(self, other, "intersection"),
        )

    def sample_test_grid(
        self,
        resolution: int = 40,
        strict_interior: bool = True,
        tol: float = 1e-5,
    ) -> jax.Array:
        """Генерирует регулярную тестовую сетку строго внутри этой геометрии."""
        from .samplers import sample_sdf_test_grid
        return sample_sdf_test_grid(
            self, resolution=resolution, strict_interior=strict_interior, tol=tol
        )
