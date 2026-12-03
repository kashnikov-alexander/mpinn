"""Контейнеры данных и конфигурации эксперимента: MultiDomainData и TrainConfig."""

from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp

from ..phys.bc import DirichletBC, NeumannBC, RobinBC, InterfaceBC
from ..phys.scaling import ScaleInfo, infer_scales


@dataclass(frozen=True)
class TrainConfig:
    """Паспорт эксперимента и параметры запуска обучения."""
    n_epochs: int = 10_000
    batch_size: int | None = None
    seed: int = 0
    experiment_name: str = "mpinn_run"
    geometry_type: str = ""
    bc_type: str = ""
    arch: str = ""
    activation: str = "tanh"
    optimizer: str = "adam"
    lr_info: str = ""


class MultiDomainData(eqx.Module):
    """Единый PyTree-контейнер задачи (подходит и для 1-доменного PINN, и для MPINN)."""
    geometries: tuple
    colloc: tuple[jax.Array, ...]
    bcs: tuple[tuple[eqx.Module, ...], ...]
    interfaces: tuple[InterfaceBC, ...] = ()
    sources: tuple = ()
    scales: ScaleInfo | None = None
    x_test: jax.Array | None = None
    y_exact: jax.Array | None = None

    def __init__(
        self,
        geometries: tuple | list,
        colloc: tuple[jax.Array, ...] | None = None,
        bcs: tuple | list | None = None,
        interfaces: tuple[InterfaceBC, ...] | list[InterfaceBC] = (),
        sources: tuple | list = (),
        scales: ScaleInfo | None = None,
        x_test: jax.Array | None = None,
        y_exact: jax.Array | None = None,
        *,
        n_colloc: list[int] | tuple[int, ...] | int | None = None,
        method: str = "latin_hypercube",
        lams: tuple | list | None = None,
        test_resolution: int | None = None,
        exact_fn: Callable | None = None,
        key: jax.Array | None = None,
    ):
        self.geometries = tuple(geometries)
        n_doms = len(self.geometries)
        rng = key if key is not None else jax.random.PRNGKey(0)

        if colloc is not None:
            self.colloc = tuple(colloc)
        elif n_colloc is not None:
            counts = (n_colloc,) * n_doms if isinstance(n_colloc, int) else tuple(int(c) for c in n_colloc)
            if len(counts) != n_doms:
                raise ValueError(f"Длина n_colloc ({len(counts)}) != числу геометрий ({n_doms})")
            keys_c = jax.random.split(rng, n_doms)
            self.colloc = tuple(
                g.sample_interior(c, rng=k, method=method)
                for g, c, k in zip(self.geometries, counts, keys_c)
            )
        else:
            raise ValueError("Необходимо передать `colloc` или `n_colloc`.")

        self.bcs = tuple(() for _ in range(n_doms)) if bcs is None else tuple(tuple(b) for b in bcs)
        self.interfaces = tuple(interfaces)
        self.sources = tuple(sources) if sources else (0.0,) * n_doms

        if scales is None and lams is not None:
            self.scales = infer_scales(self.geometries, self.bcs, tuple(lams), self.sources, self.colloc)
        else:
            self.scales = scales

        if x_test is None and test_resolution is not None:
            x_test = jnp.vstack([g.sample_test_grid(resolution=test_resolution) for g in self.geometries])
        self.x_test = x_test
        self.y_exact = exact_fn(x_test).ravel() if (y_exact is None and x_test is not None and exact_fn is not None) else y_exact

    def slice(self, key: jax.Array, batch_size: int) -> "MultiDomainData":
        """Возвращает случайный мини-батч срез из кэша по PDE, BC и интерфейсам."""
        n_doms = len(self.colloc)
        *keys_c, rng = jax.random.split(key, n_doms + 1)

        def _sample_rows(pts: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
            n = len(pts)
            idx = jax.random.choice(k, n, shape=(min(batch_size, n),), replace=False)
            return pts[idx], idx

        new_colloc = tuple(_sample_rows(pts, k)[0] for pts, k in zip(self.colloc, keys_c))

        def _slice_cond(cond, k):
            pts, idx = _sample_rows(cond.points, k)
            out = eqx.tree_at(lambda c: c.points, cond, pts)
            if getattr(cond, "normals", None) is not None:
                out = eqx.tree_at(lambda c: c.normals, out, cond.normals[idx])
            for attr in ("T", "q", "h", "T_inf", "emissivity", "T_amb"):
                val = getattr(cond, attr, None)
                if isinstance(val, jax.Array) and val.ndim > 0:
                    out = eqx.tree_at(lambda c, a=attr: getattr(c, a), out, val[idx])
            return out

        new_bcs = []
        for dom_bcs in self.bcs:
            sliced = []
            for bc in dom_bcs:
                rng, k_bc = jax.random.split(rng)
                sliced.append(_slice_cond(bc, k_bc))
            new_bcs.append(tuple(sliced))

        new_ifs = []
        for iface in self.interfaces:
            rng, k_if = jax.random.split(rng)
            new_ifs.append(_slice_cond(iface, k_if))

        return MultiDomainData(
            geometries=self.geometries,
            colloc=new_colloc,
            bcs=tuple(new_bcs),
            interfaces=tuple(new_ifs),
            sources=self.sources,
            scales=self.scales,
            x_test=self.x_test,
            y_exact=self.y_exact,
        )
