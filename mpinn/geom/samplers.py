"""Сэмплеры точек для SDF-геометрий: random, uniform, quasi-random (Sobol/Halton) и поиск интерфейсов."""

from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from .sdf import SDFGeometry


def _quasi_random_unit(n: int, dim: int, method: str = "latin_hypercube", seed: int = 0) -> jax.Array:
    """Генерирует выборку в единичном гиперкубе [0, 1]^dim ('latin_hypercube', 'sobol')."""
    if method == "latin_hypercube":
        sampler = qmc.LatinHypercube(d=dim, scramble=True, seed=seed)
        return jnp.asarray(sampler.random(n))
    if method == "sobol":
        sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
        m = max(1, int(n - 1).bit_length())
        return jnp.asarray(sampler.random_base2(m=m)[:n])
    raise ValueError(
        f"Неизвестный метод сэмплинга: {method!r}. "
        "Доступны: 'latin_hypercube', 'sobol', 'random'."
    )


def sample_sdf_interior(
    geom: SDFGeometry,
    n_points: int,
    rng: jax.Array,
    method: str = "latin_hypercube",
) -> jax.Array:
    """Гарантированно набирает ровно n_points точек внутри SDF-домена с сохранением стратификации."""
    lo, hi = geom.bounds
    is_pure_box = (not geom.children) and (geom.primitive_name in ("interval", "box2d", "box3d"))

    def _draw_unit(subkey: jax.Array, count: int) -> jax.Array:
        if method in ("latin_hypercube", "sobol"):
            seed = int(jax.random.randint(subkey, (), 0, 1_000_000))
            return _quasi_random_unit(count, geom.dim, method=method, seed=seed)
        if method == "random":
            return jax.random.uniform(subkey, (count, geom.dim))
        raise ValueError(
            f"Неизвестный метод сэмплинга: {method!r}. "
            "Доступны: 'latin_hypercube', 'sobol', 'random'."
        )

    if is_pure_box:
        return lo + _draw_unit(rng, n_points) * (hi - lo)

    collected = []
    total = 0
    key = rng
    batch_size = max(n_points * 2, 256)

    for _ in range(50):
        key, subkey = jax.random.split(key)
        pts = lo + _draw_unit(subkey, batch_size) * (hi - lo)
        valid = pts[geom.is_inside(pts)]
        if len(valid) > 0:
            collected.append(valid)
            total += len(valid)
            if total >= n_points:
                break
        batch_size *= 2

    if total < n_points:
        raise RuntimeError(f"Не удалось набрать {n_points} точек внутри SDF-домена (собрано {total}).")
    return jnp.vstack(collected)[:n_points]


def sample_sdf_boundary_by_name(
    geom: SDFGeometry,
    n_dict: dict[str, int],
    rng: jax.Array,
    method: str = "random",
    tol: float = 1e-4,
) -> dict[str, tuple[jax.Array, jax.Array]]:
    """Гарантированно набирает запрошенное число точек на каждой грани с учётом CSG-отсечения."""
    result = {}
    keys = jax.random.split(rng, len(n_dict))

    for (name, n_req), face_key in zip(n_dict.items(), keys):
        if n_req <= 0:
            continue
        pts_acc, norms_acc = [], []
        collected = 0
        cand_n = n_req
        k_iter = face_key

        for _ in range(25):
            k_iter, subk = jax.random.split(k_iter)
            candidates = geom._collect_faces(cand_n, subk, method=method)
            if name not in candidates:
                raise KeyError(f"Грань {name!r} не найдена. Доступны: {list(candidates.keys())}")
            pts, norms = candidates[name]
            mask = jnp.abs(geom.sdf_fn(pts)) < tol
            valid_pts = pts[mask]
            valid_norms = norms[mask]

            if len(valid_pts) > 0:
                pts_acc.append(valid_pts)
                norms_acc.append(valid_norms)
                collected += len(valid_pts)
                if collected >= n_req:
                    break
            cand_n *= 2

        if collected < n_req:
            raise RuntimeError(f"На грани {name!r} набрано {collected} точек из {n_req}.")

        pts_all = jnp.vstack(pts_acc)
        norms_all = jnp.vstack(norms_acc)
        if len(pts_all) > n_req:
            k_perm = jax.random.fold_in(face_key, 999)
            perm = jax.random.permutation(k_perm, len(pts_all))[:n_req]
            pts_all, norms_all = pts_all[perm], norms_all[perm]
        result[name] = (pts_all, norms_all)

    return result


def find_sdf_interface(
    geom_a: SDFGeometry,
    other: SDFGeometry,
    n_points: int,
    rng: jax.Array,
    method: str = "random",
    tol: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """Автоматически находит общую границу между geom_a и other и внешние нормали geom_a."""
    cand_n = max(n_points * 4, 512)
    k_iter = rng

    for _ in range(15):
        k_iter, subk = jax.random.split(k_iter)
        faces = geom_a._collect_faces(cand_n, subk, method=method)
        pts_list, norms_list = [], []
        for pts, norms in faces.values():
            on_a = jnp.abs(geom_a.sdf_fn(pts)) < tol
            on_b = jnp.abs(other.sdf_fn(pts)) < tol
            mask = on_a & on_b
            if jnp.any(mask):
                pts_list.append(pts[mask])
                norms_list.append(norms[mask])

        if pts_list:
            pts_all = jnp.vstack(pts_list)
            norms_all = jnp.vstack(norms_list)
            if len(pts_all) >= n_points:
                k_perm = jax.random.fold_in(rng, 777)
                perm = jax.random.permutation(k_perm, len(pts_all))[:n_points]
                return pts_all[perm], norms_all[perm]
        cand_n *= 2

    raise ValueError("Не удалось найти общую границу с достаточным числом точек между двумя SDF-доменами.")


def sample_sdf_test_grid(
    geom: SDFGeometry,
    resolution: int = 40,
    strict_interior: bool = True,
    tol: float = 1e-5,
) -> jax.Array:
    """Генерирует равномерную регулярную тестовую сетку строго внутри SDF-геометрии."""
    lo, hi = geom.bounds
    axes = [jnp.linspace(lo[d], hi[d], resolution) for d in range(geom.dim)]
    grids = jnp.meshgrid(*axes, indexing="ij")
    pts = jnp.column_stack([g.ravel() for g in grids])

    sdf_vals = geom.sdf_fn(pts)
    mask = (sdf_vals < -tol) if strict_interior else (sdf_vals <= 0.0)
    valid = pts[mask]
    if len(valid) == 0:
        raise RuntimeError(
            f"На регулярной сетке с resolution={resolution} не попало ни одной точки внутрь геометрии. "
            "Увеличьте resolution."
        )
    return valid
