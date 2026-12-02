"""Многодоменный метод случайных признаков с аналитической сшивкой (Multi-Domain RFM / VarPro)."""

from __future__ import annotations
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp

from ..phys.bc import DirichletBC, NeumannBC, RobinBC, RadiationBC
from ..phys.losses import _domain_losses, _interface_losses
from .pinn import PINN


class _RFMDomainNet(eqx.Module):
    """Один домен RFM: замороженные случайные признаки `tanh(W @ x_norm + b)` + линейные веса `coeffs`."""
    W: jax.Array
    b: jax.Array
    coeffs: jax.Array
    x_min: jax.Array | None = None
    x_max: jax.Array | None = None
    T_ref: float = 0.0
    T_scale: float = 1.0

    def __call__(self, x: jax.Array) -> jax.Array:
        x_in = 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0 if self.x_min is not None else x
        phi = jnp.tanh(x_in @ self.W + self.b)
        ones = jnp.ones((len(phi), 1), dtype=phi.dtype)
        features = jnp.concatenate([phi, ones], axis=-1)
        y_norm = features @ self.coeffs
        return self.T_ref + self.T_scale * y_norm


class MultiDomainRFM(eqx.Module):
    """Многодоменный метод случайных признаков с прямым решением СЛАУ / МНК (LDD-RFM / VarPro).

    Источник:
        J. Chen, X. Chi, W. E, Z. Yang, "Bridging Traditional and Machine Learning-Based Algorithms
        for Solving PDEs: The Random Feature Method", JMLR, 2022; а также LDD-RFM (NeurIPS 2026).

    Как работает метод:
        1. В каждом домене `i` генерируется фиксированный базис из `n_features` случайных функций
           `phi_k(x) = tanh(W_i @ x_norm + b_i)` (плюс константа).
        2. Температура ищется как линейная комбинация этого базиса `T_i(x) = T_ref + T_scale * (Phi_i(x) @ c_i)`.
        3. Поскольку УрЧП, граничные условия и условия сопряжения линейны относительно коэффициентов `c_i`,
           система невязок собирается в точную матрицу Якоби `J` через прямое автодифференцирование
           `jax.jacfwd` и решается за один шаг методом наименьших квадратов (SVD / Тихонов) за миллисекунды.

    Ограничения метода (важно учитывать при выборе):
        1. **Только линейные задачи:** не поддерживает нелинейную теплопроводность `lam(T)` и
           нелинейное излучение `RadiationBC` (`T^4`), так как система невязок должна быть аффинной по `c`.
        2. **Масштабирование по памяти в 3D:** размер матрицы Якобиана `N_points x (M * n_features)`.
           При `M * n_features <= 3000` задача решается за доли секунды, но в сложных 3D-геометриях,
           требующих > 10 000 признаков на домен, матрица SVD становится слишком тяжёлой — там лучше
           использовать `MPINN` или `AdaIPINN` с `Adam + L-BFGS`.
        3. **Чувствительность к масштабу частот `sigma`:** для гладких решений оптимально `sigma = 1.0..2.5`,
           для решений с резкими градиентами в тонких слоях `sigma` может потребовать подстройки.

    Пример сборки и решения:
        >>> rfm = MultiDomainRFM.solve(
        ...     data_neumann, n_features=300, pde_fn=laplace, lams=LAMS, sigma=1.5, key=key,
        ... )
        >>> metrics, t_pred, y_true = evaluate(rfm, data_neumann)
    """
    nets: tuple[_RFMDomainNet, ...]
    pde_fn: Callable = eqx.field(static=True)
    lams: tuple = eqx.field(static=True)

    @property
    def n_domains(self) -> int:
        return len(self.nets)

    @property
    def submodels(self) -> tuple[PINN, ...]:
        return tuple(
            PINN(net=net, pde_fn=self.pde_fn, lam=lam)
            for net, lam in zip(self.nets, self.lams)
        )

    def predict_domain(self, geometries: tuple | list, x: jax.Array) -> jax.Array:
        t_pred = jnp.full((len(x),), jnp.nan, dtype=x.dtype)
        for net, geom in zip(self.nets, geometries):
            mask = geom.is_inside(x) & jnp.isnan(t_pred)
            t_pred = jnp.where(mask, net(x).ravel(), t_pred)
        return t_pred.reshape(-1, 1)

    @classmethod
    def solve(
        cls,
        data,
        n_features: int,
        pde_fn: Callable,
        lams: tuple | list,
        sigma: float = 1.5,
        reg: float = 1e-10,
        weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 0.0, 1.0, 1.0),
        *,
        key: jax.Array,
    ) -> "MultiDomainRFM":
        """Строит базис случайных признаков и решает линейную систему методом наименьших квадратов."""
        n_doms = len(data.geometries)
        if len(lams) != n_doms:
            raise ValueError(f"Длина lams ({len(lams)}) != числу доменов ({n_doms})")
        if any(callable(lam) for lam in lams):
            raise TypeError("MultiDomainRFM поддерживает только линейную теплопроводность (lam не зависит от T).")
        for dom_bcs in data.bcs:
            if any(isinstance(bc, RadiationBC) for bc in dom_bcs):
                raise TypeError("MultiDomainRFM поддерживает только линейные ГУ (без RadiationBC / T^4).")

        first_geom, *_ = data.geometries
        first_colloc, *_ = data.colloc
        dim = getattr(first_geom, "dim", first_colloc.shape[-1])
        dtype = first_colloc.dtype

        keys = jax.random.split(key, 2 * n_doms)
        sc = data.scales
        x_min = sc.x_min_iso if sc is not None else None
        x_max = sc.x_max_iso if sc is not None else None
        t_ref = sc.T_ref if sc is not None else 0.0
        t_scale = sc.T_scale if sc is not None else 1.0

        width_per_dom = int(n_features) + 1
        base_nets = tuple(
            _RFMDomainNet(
                W=jax.random.normal(keys[2 * i], (dim, int(n_features)), dtype=dtype) * sigma,
                b=jax.random.uniform(keys[2 * i + 1], (int(n_features),), minval=-jnp.pi, maxval=jnp.pi, dtype=dtype),
                coeffs=jnp.zeros((width_per_dom, 1), dtype=dtype),
                x_min=x_min,
                x_max=x_max,
                T_ref=t_ref,
                T_scale=t_scale,
            )
            for i in range(n_doms)
        )

        sources = data.sources if len(data.sources) == n_doms else (0.0,) * n_doms
        w_pde, w_dir, w_neu, w_rob, w_if_T, w_if_flux = [jnp.sqrt(max(float(w), 0.0)) for w in weights]

        def _build_nets(c_flat: jax.Array) -> tuple[_RFMDomainNet, ...]:
            c_blocks = c_flat.reshape(n_doms, width_per_dom, 1)
            return tuple(
                eqx.tree_at(lambda n: n.coeffs, net, c_blocks[i])
                for i, net in enumerate(base_nets)
            )

        def _residual_vec(c_flat: jax.Array) -> jax.Array:
            nets_c = _build_nets(c_flat)
            pinns_c = tuple(PINN(net=n, pde_fn=pde_fn, lam=l) for n, l in zip(nets_c, lams))
            chunks = []

            for i, p_i in enumerate(pinns_c):
                r_pde = p_i.pde_fn(p_i.net, data.colloc[i], p_i.lam, sources[i]).ravel()
                if sc is not None:
                    r_pde = r_pde / sc.pde_scale
                chunks.append(w_pde * r_pde / jnp.sqrt(max(len(r_pde), 1)))

                for bc in data.bcs[i]:
                    r_bc = bc.residual(p_i.net, p_i.lam).ravel()
                    if isinstance(bc, DirichletBC):
                        scale_bc = sc.T_scale if sc is not None else 1.0
                        w_bc = w_dir
                    elif isinstance(bc, RobinBC):
                        scale_bc = sc.flux_scale if sc is not None else 1.0
                        w_bc = w_rob
                    elif isinstance(bc, NeumannBC):
                        scale_bc = sc.flux_scale if sc is not None else 1.0
                        w_bc = w_neu
                    else:
                        raise TypeError(f"Неизвестный тип ГУ: {type(bc)}")
                    chunks.append(w_bc * (r_bc / scale_bc) / jnp.sqrt(max(len(r_bc), 1)))

            for iface in data.interfaces:
                idx_a, idx_b = iface.pair_idx
                r_T, r_flux = iface.residuals(pinns_c[idx_a], pinns_c[idx_b])
                r_T = r_T.ravel() / (sc.T_scale if sc is not None else 1.0)
                r_flux = r_flux.ravel() / (sc.flux_scale if sc is not None else 1.0)
                chunks.append(w_if_T * r_T / jnp.sqrt(max(len(r_T), 1)))
                chunks.append(w_if_flux * r_flux / jnp.sqrt(max(len(r_flux), 1)))

            return jnp.concatenate(chunks, axis=0)

        n_unknowns = n_doms * width_per_dom
        c_zero = jnp.zeros((n_unknowns,), dtype=dtype)
        r0 = _residual_vec(c_zero)
        J = jax.jacfwd(_residual_vec)(c_zero)

        if reg > 0.0:
            J_aug = jnp.vstack([J, jnp.sqrt(jnp.asarray(reg, dtype=dtype)) * jnp.eye(n_unknowns, dtype=dtype)])
            rhs_aug = jnp.concatenate([-r0, jnp.zeros((n_unknowns,), dtype=dtype)])
        else:
            J_aug, rhs_aug = J, -r0

        c_sol, _, _, _ = jnp.linalg.lstsq(J_aug, rhs_aug, rcond=None)
        return cls(nets=_build_nets(c_sol), pde_fn=pde_fn, lams=tuple(lams))

    def __call__(self, x: jax.Array, domain_idx: int = 0) -> jax.Array:
        return self.nets[domain_idx](x)
