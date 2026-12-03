"""Единые безразмерные функции потерь, критерии агрегации и базовый класс Loss."""

from __future__ import annotations
import abc
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
from .bc import DirichletBC, NeumannBC, RobinBC, RadiationBC, _eval_bc_value
from .scaling import ScaleInfo


def mse(res: jax.Array) -> jax.Array:
    """Среднеквадратичная ошибка (L2)."""
    return jnp.mean(res ** 2)


def charbonnier(res: jax.Array, eps: float = 1e-3) -> jax.Array:
    """Гладкий L1 (псевдо-Хьюбер), устойчивый к выбросам на стыках и углах."""
    return jnp.mean(jnp.sqrt(res ** 2 + eps ** 2) - eps)


def huber(res: jax.Array, delta: float = 1.0) -> jax.Array:
    """Функция потерь Хьюбера (квадратичная вблизи нуля и линейная на больших невязках)."""
    abs_r = jnp.abs(res)
    quad = jnp.minimum(abs_r, delta)
    return jnp.mean(0.5 * quad ** 2 + delta * (abs_r - quad))


def log_cosh(res: jax.Array) -> jax.Array:
    """Логарифм гиперболического косинуса (гладкая вторая производная для L-BFGS)."""
    return jnp.mean(jnp.logaddexp(res, -res) - jnp.log(2.0))


def linf(res: jax.Array) -> jax.Array:
    """Чебышёвская норма L∞ (минимизация максимальной поточечной невязки)."""
    return jnp.max(jnp.abs(res))


def _domain_losses(
    pinn,
    x_colloc,
    bcs: tuple,
    source_fn=0.0,
    scales: ScaleInfo | None = None,
    criterion: Callable = mse,
):
    """Считает безразмерные (L_pde, L_dir, L_neu, L_rob) для одного домена."""
    res_pde = pinn.pde_fn(pinn.net, x_colloc, pinn.lam, source_fn)
    if scales is not None:
        res_pde = res_pde / scales.pde_scale
    L_pde = criterion(res_pde)

    zero = jnp.array(0.0, dtype=L_pde.dtype)
    L_dir = L_neu = L_rob = zero

    for bc in bcs:
        res_bc = bc.residual(pinn.net, pinn.lam)
        if scales is not None:
            res_bc = res_bc / (scales.T_scale if isinstance(bc, DirichletBC) else scales.flux_scale)
        val = criterion(res_bc)
        if isinstance(bc, DirichletBC):
            L_dir = L_dir + val
        elif isinstance(bc, (RobinBC, RadiationBC)):
            L_rob = L_rob + val
        elif isinstance(bc, NeumannBC):
            L_neu = L_neu + val
        else:
            raise TypeError(f"Неизвестный тип ГУ: {type(bc)}")

    return L_pde, L_dir, L_neu, L_rob


def _interface_losses(
    submodels: tuple,
    interfaces: tuple,
    scales: ScaleInfo | None,
    dtype,
    criterion: Callable = mse,
):
    """Считает безразмерные (L_if_T, L_if_flux) по всем интерфейсам."""
    L_if_T = jnp.array(0.0, dtype=dtype)
    L_if_flux = jnp.array(0.0, dtype=dtype)
    for iface in interfaces:
        idx_a, idx_b = iface.pair_idx
        res_T, res_flux = iface.residuals(submodels[idx_a], submodels[idx_b])
        if scales is not None:
            res_T = res_T / scales.T_scale
            res_flux = res_flux / scales.flux_scale
        L_if_T = L_if_T + criterion(res_T)
        L_if_flux = L_if_flux + criterion(res_flux)
    return L_if_T, L_if_flux


class Loss(eqx.Module):
    """Базовый класс функции потерь с выбираемым критерием `criterion` и шагом `step`."""
    criterion: Callable = eqx.field(static=True, default=mse)

    @staticmethod
    def _assemble(weights: tuple, aux: tuple, pde_gate: float | jax.Array = 1.0):
        L_pde, _, L_dir, L_neu, L_rob, L_if_T, L_if_flux = aux
        w_pde, w_dir, w_neu, w_rob, w_if_T, w_if_flux = weights
        total = (
            (w_pde * pde_gate) * L_pde
            + w_dir * L_dir
            + w_neu * L_neu
            + w_rob * L_rob
            + w_if_T * L_if_T
            + w_if_flux * L_if_flux
        )
        return total, aux

    @abc.abstractmethod
    def __call__(self, model, data, step: int | jax.Array = 0):
        ...


class StandardLoss(Loss):
    """Стандартный взвешенный безразмерный лосс (работает для PINN и MPINN)."""

    def __call__(self, model, data, step: int | jax.Array = 0):
        submodels = model.submodels
        scales = data.scales
        sources = data.sources if len(data.sources) == len(submodels) else (0.0,) * len(submodels)

        terms = [
            _domain_losses(p, x, b, s, scales, criterion=self.criterion)
            for p, x, b, s in zip(submodels, data.colloc, data.bcs, sources)
        ]
        L_pde, L_dir, L_neu, L_rob = (sum(col) for col in zip(*terms))
        L_if_T, L_if_flux = _interface_losses(
            submodels, data.interfaces, scales, L_pde.dtype, criterion=self.criterion
        )

        aux = (L_pde, L_dir + L_neu + L_rob, L_dir, L_neu, L_rob, L_if_T, L_if_flux)
        return self._assemble(model.loss_weights, aux)


class CAMLGateLoss(StandardLoss):
    """Мягкий CAML-гейтинг: задерживает включение PDE на `td` шагов и плавно включает за `tr` шагов."""
    td: int = eqx.field(static=True, default=1000)
    tr: int = eqx.field(static=True, default=2000)

    def gate(self, step: int | jax.Array) -> jax.Array:
        return jnp.clip((jnp.asarray(step, dtype=jnp.float32) - self.td) / jnp.maximum(self.tr, 1), 0.0, 1.0)

    def __call__(self, model, data, step: int | jax.Array = 0):
        _, aux = super().__call__(model, data, step)
        return self._assemble(model.loss_weights, aux, pde_gate=self.gate(step))


def _estimate_domain_volume(geom, rng: jax.Array, n_mc: int = 20_000) -> float:
    """Оценивает меру области (длину в 1D, площадь в 2D, объём в 3D) по bounding box."""
    if hasattr(geom, "volume"):
        val = geom.volume() if callable(geom.volume) else geom.volume
        return float(val)
    if hasattr(geom, "bounds"):
        lo, hi = geom.bounds
        lo_a, hi_a = jnp.asarray(lo), jnp.asarray(hi)
        box_vol = float(jnp.prod(hi_a - lo_a))
        pts = jax.random.uniform(rng, shape=(n_mc, len(lo_a)), minval=lo_a, maxval=hi_a)
        frac = float(jnp.mean(geom.is_inside(pts)))
        return box_vol * max(frac, 1e-8)
    return 1.0


def _estimate_bc_area(geom, bc, rng: jax.Array, n_mc: int = 20_000) -> float:
    """Оценивает меру грани (1 в 1D, длину дуги/отрезка в 2D, площадь в 3D)."""
    pts = bc.points
    dim = pts.shape[-1]
    if dim == 1:
        return 1.0
    if not hasattr(geom, "bounds") or getattr(bc, "normals", None) is None:
        return 1.0
    lo, hi = geom.bounds
    lo_a, hi_a = jnp.asarray(lo), jnp.asarray(hi)
    diag = float(jnp.linalg.norm(hi_a - lo_a))
    eps = 1e-3 * max(diag, 1e-8)
    box_vol = float(jnp.prod(hi_a - lo_a))
    # Оцениваем площадь активной грани по доле точек в тонком приграничном слое толщиной eps
    cand = jax.random.uniform(rng, shape=(n_mc, dim), minval=lo_a, maxval=hi_a)
    inside = geom.is_inside(cand)
    # Расстояние от каждой точки cand до ближайшей сэмплированной точки данной грани bc.points
    dists = jnp.min(jnp.linalg.norm(cand[:, None, :] - pts[None, :, :], axis=-1), axis=-1)
    h_pts = diag / max(len(pts) ** (1.0 / max(dim - 1, 1)), 1.0)
    r_tube = max(eps, 0.75 * h_pts)
    near_face = inside & (dists <= r_tube)
    # В 2D полуокружность/полутрубка радиуса r_tube имеет площадь (pi/2)*r^2; в 3D — (pi/2)*r^2 * L_tang
    vol_shell = box_vol * float(jnp.mean(near_face))
    return max(vol_shell / (0.5 * jnp.pi * (r_tube ** 2)) * r_tube, 1e-8)


class DeepRitzLoss(Loss):
    """Вариационная функция потерь в слабой постановке (Deep Ritz Method, E & Yu, CMS 2018).

    Как работает метод:
        Вместо уравнения 2-го порядка (`pde_fn`) минимизирует безразмерный энергетический функционал
        1-го порядка:
            Pi(T) = sum_i |Omega_i| * mean(0.5 * lam_i * ||grad T_i||^2 - f_i * T_i)
                  - sum_N |Gamma_N| * mean(q * T)
                  + sum_R |Gamma_R| * mean(0.5 * h * (T - T_inf)^2)
                  + sum_rad |Gamma_rad| * mean(eps * sigma * (T^5 / 5 - T_amb^4 * T))
                  + w_dir * L_dir + w_if_T * L_if_T.
        Условие Неймана, Робина, излучения и непрерывность тепловых потоков на стыках
        `[lam * dT/dn] = 0` выполняются автоматически как условие минимума энергии `dPi = 0`.

    Ограничения:
        1. Поддерживает только линейную теплопроводность `lam` (не зависящую от T).
        2. Требует достаточно больших весов `w_dir` и `w_if_T` (по умолчанию в `from_data` ставятся
           высокие штрафы), так как функционал энергии без ограничений Дирихле не ограничен снизу.

    Пример сборки:
        >>> loss_fn = DeepRitzLoss.from_data(data_neumann)
        >>> mpinn = MPINN.from_data(
        ...     data_neumann, archs=ARCHS, pde_fn=laplace, lams=LAMS,
        ...     weights=(1.0, 50.0, 1.0, 1.0, 50.0, 0.0), loss_fn=loss_fn, key=key,
        ... )
    """
    domain_measures: tuple[float, ...] = eqx.field(static=True, default=())
    bc_measures: tuple[tuple[float, ...], ...] = eqx.field(static=True, default=())

    @classmethod
    def from_data(
        cls,
        data,
        domain_measures: tuple[float, ...] | list[float] | None = None,
        bc_measures: tuple[tuple[float, ...], ...] | list[list[float]] | None = None,
        criterion: Callable = mse,
        seed: int = 0,
    ) -> "DeepRitzLoss":
        """Автоматически вычисляет объёмы доменов и площади границ из `MultiDomainData` (вне JIT)."""
        rng = jax.random.PRNGKey(seed)
        n_doms = len(data.geometries)

        if domain_measures is None:
            keys_d = jax.random.split(rng, n_doms + 1)
            rng = keys_d[-1]
            dom_m = tuple(_estimate_domain_volume(g, k) for g, k in zip(data.geometries, keys_d[:-1]))
        else:
            dom_m = tuple(float(v) for v in domain_measures)

        if bc_measures is None:
            bc_m_list = []
            for geom, dom_bcs in zip(data.geometries, data.bcs):
                row = []
                for bc in dom_bcs:
                    rng, k_b = jax.random.split(rng)
                    row.append(_estimate_bc_area(geom, bc, k_b))
                bc_m_list.append(tuple(row))
            bc_m = tuple(bc_m_list)
        else:
            bc_m = tuple(tuple(float(v) for v in row) for row in bc_measures)

        return cls(criterion=criterion, domain_measures=dom_m, bc_measures=bc_m)

    def __call__(self, model, data, step: int | jax.Array = 0):
        submodels = model.submodels
        n_doms = len(submodels)
        scales = data.scales
        sources = data.sources if len(data.sources) == n_doms else (0.0,) * n_doms

        first_colloc, *_ = data.colloc
        dim = first_colloc.shape[-1]
        dtype = first_colloc.dtype

        if scales is not None:
            energy_scale = scales.lam_ref * (scales.T_scale ** 2) * (scales.L_ref ** (dim - 2))
            t_scale = scales.T_scale
        else:
            energy_scale = 1.0
            t_scale = 1.0

        dom_m = self.domain_measures if len(self.domain_measures) == n_doms else (1.0,) * n_doms

        pi_int = jnp.array(0.0, dtype=dtype)
        pi_nat_bc = jnp.array(0.0, dtype=dtype)
        L_dir = jnp.array(0.0, dtype=dtype)

        for i, (pinn_i, pts_i, bcs_i, src_i, vol_i) in enumerate(
            zip(submodels, data.colloc, data.bcs, sources, dom_m)
        ):
            if callable(pinn_i.lam):
                raise TypeError("DeepRitzLoss поддерживает только линейную теплопроводность (lam не зависит от T).")

            grad_T = jax.vmap(jax.grad(lambda x: pinn_i.net(x[None]).squeeze()))(pts_i)
            grad_sq = jnp.sum(grad_T ** 2, axis=-1)
            T_vals = pinn_i.net(pts_i).ravel()
            f_vals = jnp.asarray(src_i(pts_i)).ravel() if callable(src_i) else jnp.asarray(src_i, dtype=dtype)

            dens = 0.5 * pinn_i.lam * grad_sq - f_vals * T_vals
            pi_int = pi_int + vol_i * jnp.mean(dens)

            bc_areas = self.bc_measures[i] if i < len(self.bc_measures) else (1.0,) * len(bcs_i)
            for bc, area in zip(bcs_i, bc_areas):
                if isinstance(bc, DirichletBC):
                    res_d = bc.residual(pinn_i.net, pinn_i.lam) / t_scale
                    L_dir = L_dir + self.criterion(res_d)
                elif isinstance(bc, NeumannBC):
                    T_b = pinn_i.net(bc.points).ravel()
                    q_v = _eval_bc_value(bc.q, bc.points)
                    pi_nat_bc = pi_nat_bc - area * jnp.mean(q_v * T_b)
                elif isinstance(bc, RobinBC):
                    T_b = pinn_i.net(bc.points).ravel()
                    h_v = _eval_bc_value(bc.h, bc.points)
                    t_inf_v = _eval_bc_value(bc.T_inf, bc.points)
                    pi_nat_bc = pi_nat_bc + area * jnp.mean(0.5 * h_v * ((T_b - t_inf_v) ** 2))
                elif isinstance(bc, RadiationBC):
                    T_b = pinn_i.net(bc.points).ravel()
                    eps_v = _eval_bc_value(bc.emissivity, bc.points)
                    t_amb_v = _eval_bc_value(bc.T_amb, bc.points)
                    pi_nat_bc = pi_nat_bc + area * jnp.mean(
                        eps_v * bc.sigma * ((T_b ** 5) / 5.0 - (t_amb_v ** 4) * T_b)
                    )
                else:
                    raise TypeError(f"Неизвестный тип ГУ: {type(bc)}")

        L_if_T = jnp.array(0.0, dtype=dtype)
        for iface in data.interfaces:
            idx_a, idx_b = iface.pair_idx
            res_T, _ = iface.residuals(submodels[idx_a], submodels[idx_b])
            L_if_T = L_if_T + self.criterion(res_T / t_scale)

        pi_norm = (pi_int + pi_nat_bc) / max(float(energy_scale), 1e-12)
        zero = jnp.array(0.0, dtype=dtype)
        # Потоки Неймана и интерфейсные потоки выполняются вариационно (не требуют штрафов)
        aux = (pi_norm, L_dir, L_dir, pi_nat_bc / max(float(energy_scale), 1e-12), zero, L_if_T, zero)
        w_pde, w_dir, _, _, _, w_if_T, _ = model.loss_weights
        total = w_pde * pi_norm + w_dir * L_dir + w_if_T * L_if_T
        return total, aux
