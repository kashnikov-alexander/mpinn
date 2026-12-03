"""Граничные условия (Dirichlet, Neumann, Robin, Adiabatic) и условия сопряжения сред (InterfaceBC)."""

from __future__ import annotations
import abc
import dataclasses
import equinox as eqx
import jax
import jax.numpy as jnp


def _eval_bc_value(value, points: jax.Array) -> jax.Array:
    if callable(value):
        return jnp.asarray(value(points)).ravel()
    arr = jnp.asarray(value)
    return jnp.full((len(points),), arr) if arr.ndim == 0 else arr.ravel()


def _lambda_vals(model, x: jax.Array, lam) -> jax.Array:
    if callable(lam):
        return jnp.asarray(lam(model(x).ravel())).ravel()
    return jnp.full((len(x),), lam)


def _normal_derivative(model, points: jax.Array, normals: jax.Array) -> jax.Array:
    def single(x, n):
        return jnp.sum(jax.grad(lambda y: model(y[None]).squeeze())(x) * n)

    return jax.vmap(single)(points, normals)


class BoundaryCondition(eqx.Module):
    """Абстрактный базовый класс для всех граничных условий."""
    points: jax.Array

    @abc.abstractmethod
    def residual(self, model, lam=1.0) -> jax.Array:
        ...

    @classmethod
    def from_face(
        cls,
        geom,
        face: str,
        n_points: int,
        rng: jax.Array,
        method: str = "random",
        **kwargs,
    ):
        """Сэмплирует грань и автоматически передаёт normals, если класс их принимает."""
        pts, norms = geom.sample_boundary_by_name({face: n_points}, rng=rng, method=method)[face]
        if "normals" in {f.name for f in dataclasses.fields(cls)}:
            kwargs.setdefault("normals", norms)
        return cls(points=pts, **kwargs)


class DirichletBC(BoundaryCondition):
    """ГУ 1-го рода: T = T_val."""
    T: float | jax.Array | callable

    def residual(self, model, lam=1.0) -> jax.Array:
        return model(self.points).ravel() - _eval_bc_value(self.T, self.points)


class NeumannBC(BoundaryCondition):
    """ГУ 2-го рода: -lam * dT/dn = q."""
    normals: jax.Array
    q: float | jax.Array | callable

    def residual(self, model, lam) -> jax.Array:
        dT_dn = _normal_derivative(model, self.points, self.normals)
        lam_v = _lambda_vals(model, self.points, lam)
        return -lam_v * dT_dn - _eval_bc_value(self.q, self.points)


class RobinBC(BoundaryCondition):
    """ГУ 3-го рода (конвекция): -lam * dT/dn = h * (T - T_inf)."""
    normals: jax.Array
    h: float | jax.Array | callable
    T_inf: float | jax.Array | callable

    def residual(self, model, lam) -> jax.Array:
        T_pred = model(self.points).ravel()
        dT_dn = _normal_derivative(model, self.points, self.normals)
        lam_v = _lambda_vals(model, self.points, lam)
        h_v = _eval_bc_value(self.h, self.points)
        T_inf_v = _eval_bc_value(self.T_inf, self.points)
        return -lam_v * dT_dn - h_v * (T_pred - T_inf_v)


class AdiabaticBC(NeumannBC):
    """Частный случай ГУ Неймана с нулевым потоком: -lam * dT/dn = 0."""
    q: float = 0.0


class InterfaceBC(eqx.Module):
    """Условие сопряжения между доменом A и доменом B."""
    points: jax.Array
    normals: jax.Array
    pair_idx: tuple[int, int]
    pair_names: tuple[str, str] = eqx.field(static=True)
    R_contact: float = 0.0

    @classmethod
    def from_domains(
        cls,
        domains: dict[str, eqx.Module] | tuple | list,
        pair: tuple[str | int, str | int],
        n_points: int,
        rng: jax.Array,
        sides: tuple[str, str] | None = None,
        method: str = "random",
        R_contact: float = 0.0,
    ) -> "InterfaceBC":
        p_a, p_b = pair
        if isinstance(domains, dict):
            names = list(domains.keys())
            name_a = p_a if isinstance(p_a, str) else names[p_a]
            name_b = p_b if isinstance(p_b, str) else names[p_b]
            idx_a, idx_b = names.index(name_a), names.index(name_b)
            geom_a, geom_b = domains[name_a], domains[name_b]
        else:
            idx_a, idx_b = int(p_a), int(p_b)
            name_a, name_b = f"dom_{idx_a}", f"dom_{idx_b}"
            geom_a, geom_b = domains[idx_a], domains[idx_b]

        if sides is not None:
            side_a, _ = sides
            pts, norms = geom_a.sample_boundary_by_name({side_a: n_points}, rng=rng, method=method)[side_a]
        else:
            pts, norms = geom_a.find_interface(geom_b, n_points=n_points, rng=rng, method=method)

        return cls(
            points=pts,
            normals=norms,
            pair_idx=(idx_a, idx_b),
            pair_names=(name_a, name_b),
            R_contact=float(R_contact),
        )

    def residuals(self, pinn_a, pinn_b) -> tuple[jax.Array, jax.Array]:
        T_a = pinn_a.net(self.points).ravel()
        T_b = pinn_b.net(self.points).ravel()

        dT_a = _normal_derivative(pinn_a.net, self.points, self.normals)
        dT_b = _normal_derivative(pinn_b.net, self.points, -self.normals)

        flux_a = -_lambda_vals(pinn_a.net, self.points, pinn_a.lam) * dT_a
        flux_b = _lambda_vals(pinn_b.net, self.points, pinn_b.lam) * dT_b

        res_T = (T_a - T_b) - self.R_contact * flux_a
        res_flux = flux_a - flux_b
        return res_T, res_flux


class InterfaceRobinBC(InterfaceBC):
    """Обобщённое условие сопряжения Робина на интерфейсе (Basir & Senocak, 2023, arXiv:2307.12435).

    Как работает метод:
        Объединяет невязку скачка температуры `res_T` и невязку скачка потока `res_flux`
        в две взаимно ортогональные комбинации Робина с коэффициентом связи `alpha` [Вт/(м^2*К)]:
            r_1 = res_T + (1 / alpha) * res_flux   [К]
            r_2 = alpha * res_T - res_flux         [Вт/м^2]
        Одновременное зануление (r_1 = 0, r_2 = 0) эквивалентно точному выполнению условий
        сопряжения (включая контактное сопротивление R_contact), но ускоряет обмен потоком
        через границу при высоком контрасте теплопроводностей.

    Пример сборки:
        >>> iface = InterfaceRobinBC.from_domains(
        ...     doms, pair=("inner", "mid"), n_points=120, rng=key, alpha=10.0,
        ... )
    """
    alpha: float = 1.0

    def residuals(self, pinn_a, pinn_b) -> tuple[jax.Array, jax.Array]:
        res_T, res_flux = super().residuals(pinn_a, pinn_b)
        a = max(float(self.alpha), 1e-12)
        r_1 = res_T + res_flux / a
        r_2 = a * res_T - res_flux
        return r_1, r_2


STEFAN_BOLTZMANN = 5.670374419e-8  # Вт / (м^2 * К^4)


class RadiationBC(BoundaryCondition):
    """Нелинейное ГУ излучения (закон Стефана–Больцмана): -lam * dT/dn = eps * sigma * (T^4 - T_amb^4).

    Пример сборки:
        >>> bc_rad = RadiationBC.from_face(geom, "top", n_points=100, rng=key, emissivity=0.85, T_amb=300.0)
    """
    normals: jax.Array
    emissivity: float | jax.Array | callable
    T_amb: float | jax.Array | callable
    sigma: float = STEFAN_BOLTZMANN

    def residual(self, model, lam) -> jax.Array:
        T_pred = model(self.points).ravel()
        dT_dn = _normal_derivative(model, self.points, self.normals)
        lam_v = _lambda_vals(model, self.points, lam)
        eps_v = _eval_bc_value(self.emissivity, self.points)
        t_amb_v = _eval_bc_value(self.T_amb, self.points)
        return -lam_v * dT_dn - eps_v * self.sigma * (T_pred ** 4 - t_amb_v ** 4)
0