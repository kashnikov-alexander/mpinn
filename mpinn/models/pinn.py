"""Модели PINN и MPINN с единым полиморфным интерфейсом."""

from __future__ import annotations
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp

from ..phys.losses import Loss, StandardLoss
from .nn import MLP, ScaledNet, apply_rwf


class PINN(eqx.Module):
    """Однодоменная физически информированная нейросеть."""
    net: eqx.Module
    pde_fn: Callable = eqx.field(static=True)
    lam: float | Callable = 1.0
    weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    loss_fn: Loss = StandardLoss()

    @property
    def n_domains(self) -> int:
        return 1

    @property
    def submodels(self) -> tuple["PINN", ...]:
        return (self,)

    @property
    def trainable(self):
        return self.net

    @property
    def loss_weights(self) -> tuple[float, float, float, float, float, float]:
        w_pde, w_dir, w_neu, w_rob = self.weights
        return (w_pde, w_dir, w_neu, w_rob, 0.0, 0.0)

    def with_trainable(self, new_net) -> "PINN":
        return eqx.tree_at(lambda m: m.net, self, new_net)

    def predict_domain(self, geometries: tuple | list, x: jax.Array) -> jax.Array:
        return self(x).reshape(-1, 1)

    @classmethod
    def from_data(
        cls,
        data,
        arch: tuple[int, int],
        pde_fn: Callable,
        lam: float | Callable = 1.0,
        net_cls: type[eqx.Module] = MLP,
        activation: Callable = jax.nn.tanh,
        weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        loss_fn: Loss = StandardLoss(),
        *,
        key: jax.Array,
    ) -> "PINN":
        """Создаёт однодоменный PINN из MultiDomainData."""
        first_geom, *_ = data.geometries
        first_colloc, *_ = data.colloc
        dim = getattr(first_geom, "dim", first_colloc.shape[-1])
        n_layers, width = arch
        base = net_cls(dim, width, 1, n_layers, activation=activation, key=key)
        net = ScaledNet.from_scales(base, data.scales) if data.scales is not None else base
        return cls(net=net, pde_fn=pde_fn, lam=lam, weights=weights, loss_fn=loss_fn)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.net(x)


class MPINN(eqx.Module):
    """Мультидоменный PINN (XPINN / композитные среды) с единым интерфейсом."""
    pinns: tuple[PINN, ...]
    weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    loss_fn: Loss = StandardLoss()

    @property
    def n_domains(self) -> int:
        return len(self.pinns)

    @property
    def submodels(self) -> tuple[PINN, ...]:
        return self.pinns

    @property
    def trainable(self):
        return tuple(p.net for p in self.pinns)

    def with_trainable(self, new_nets) -> "MPINN":
        updated = tuple(p.with_trainable(net) for p, net in zip(self.pinns, new_nets))
        return eqx.tree_at(lambda m: m.pinns, self, updated)

    @property
    def loss_weights(self) -> tuple[float, float, float, float, float, float]:
        return self.weights

    def predict_domain(self, geometries: tuple | list, x: jax.Array) -> jax.Array:
        t_pred = jnp.full((len(x),), jnp.nan, dtype=x.dtype)
        for pinn, geom in zip(self.pinns, geometries):
            mask = geom.is_inside(x) & jnp.isnan(t_pred)
            t_pred = jnp.where(mask, pinn(x).ravel(), t_pred)
        return t_pred.reshape(-1, 1)


    @classmethod
    def from_data(
        cls,
        data,
        archs: tuple[tuple[int, int], ...] | list[tuple[int, int]],
        pde_fn: Callable,
        lams: tuple | list,
        net_cls: type[eqx.Module] = MLP,
        activation: Callable = jax.nn.tanh,
        weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        loss_fn: Loss = StandardLoss(),
        *,
        key: jax.Array,
    ) -> "MPINN":
        """Декларативно собирает все подсети MPINN из MultiDomainData."""
        n_doms = len(data.geometries)
        if len(archs) != n_doms or len(lams) != n_doms:
            raise ValueError(f"Длины archs ({len(archs)}) и lams ({len(lams)}) != числу доменов ({n_doms})")

        first_geom, *_ = data.geometries
        first_colloc, *_ = data.colloc
        dim = getattr(first_geom, "dim", first_colloc.shape[-1])
        keys = jax.random.split(key, n_doms)
        pinns = tuple(
            PINN(
                net=(
                    ScaledNet.from_scales(base, data.scales)
                    if data.scales is not None
                    else (base := net_cls(dim, width, 1, n_layers, activation=activation, key=k))
                ),
                pde_fn=pde_fn,
                lam=lam,
            )
            for (n_layers, width), lam, k in zip(archs, lams, keys)
            if (base := net_cls(dim, width, 1, n_layers, activation=activation, key=k)) is not None
        )
        return cls(pinns=pinns, weights=weights, loss_fn=loss_fn)

    def __call__(self, x: jax.Array, domain_idx: int = 0) -> jax.Array:
        return self.pinns[domain_idx](x)


class _TrunkHeadNet(eqx.Module):
    """Связка общей магистрали `trunk` и головы домена `head` с обезразмериванием."""
    trunk: eqx.Module
    head: eqx.nn.Linear
    x_min: jax.Array | None = None
    x_max: jax.Array | None = None
    T_ref: float | jax.Array = 0.0
    T_scale: float = 1.0

    def __call__(self, x: jax.Array) -> jax.Array:
        x_in = 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0 if self.x_min is not None else x
        feats = self.trunk(x_in)
        y_norm = jax.vmap(self.head)(feats)
        return self.T_ref + self.T_scale * y_norm


class SharedTrunkMPINN(eqx.Module):
    """Мультидоменный PINN с общей магистралью (trunk) и отдельными головами (heads) для каждого слоя.

    Источник:
        Shared-Trunk PINNs for Multi-Domain PDEs (ST-PINN, Springer / JCP, 2024–2025).

    Пример сборки:
        >>> model = SharedTrunkMPINN.from_data(
        ...     data, trunk_arch=(4, 64), pde_fn=laplace, lams=LAMS,
        ...     trunk_cls=PirateNet, activation=jax.nn.silu, key=key,
        ... )
    """
    trunk: eqx.Module
    heads: tuple[eqx.nn.Linear, ...]
    pde_fn: Callable = eqx.field(static=True)
    lams: tuple = eqx.field(static=True)
    x_min: jax.Array | None = None
    x_max: jax.Array | None = None
    T_refs: jax.Array | None = None
    T_scale: float = 1.0
    weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    loss_fn: Loss = StandardLoss()

    @property
    def n_domains(self) -> int:
        return len(self.heads)

    @property
    def submodels(self) -> tuple[PINN, ...]:
        t_refs = self.T_refs if self.T_refs is not None else jnp.zeros((self.n_domains,))
        return tuple(
            PINN(
                net=_TrunkHeadNet(
                    trunk=self.trunk,
                    head=head,
                    x_min=self.x_min,
                    x_max=self.x_max,
                    T_ref=t_refs[i],
                    T_scale=self.T_scale,
                ),
                pde_fn=self.pde_fn,
                lam=self.lams[i],
            )
            for i, head in enumerate(self.heads)
        )

    @property
    def trainable(self):
        return (self.trunk, self.heads)

    @property
    def loss_weights(self) -> tuple[float, float, float, float, float, float]:
        return self.weights

    def with_trainable(self, new_pair) -> "SharedTrunkMPINN":
        new_trunk, new_heads = new_pair
        return eqx.tree_at(lambda m: (m.trunk, m.heads), self, (new_trunk, new_heads))

    def predict_domain(self, geometries: tuple | list, x: jax.Array) -> jax.Array:
        t_pred = jnp.full((len(x),), jnp.nan, dtype=x.dtype)
        for pinn, geom in zip(self.submodels, geometries):
            mask = geom.is_inside(x) & jnp.isnan(t_pred)
            t_pred = jnp.where(mask, pinn(x).ravel(), t_pred)
        return t_pred.reshape(-1, 1)


    @classmethod
    def from_data(
        cls,
        data,
        trunk_arch: tuple[int, int],
        pde_fn: Callable,
        lams: tuple | list,
        trunk_cls: type[eqx.Module] = MLP,
        activation: Callable = jax.nn.tanh,
        weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        loss_fn: Loss = StandardLoss(),
        *,
        key: jax.Array,
    ) -> "SharedTrunkMPINN":
        n_doms = len(data.geometries)
        if len(lams) != n_doms:
            raise ValueError(f"Длина lams ({len(lams)}) != числу доменов ({n_doms})")

        first_geom, *_ = data.geometries
        first_colloc, *_ = data.colloc
        dim = getattr(first_geom, "dim", first_colloc.shape[-1])
        n_layers, width = trunk_arch
        keys = jax.random.split(key, n_doms + 1)

        trunk = trunk_cls(dim, width, width, n_layers, activation=activation, key=keys[0])
        heads = tuple(eqx.nn.Linear(width, 1, key=keys[i + 1]) for i in range(n_doms))
        sc = data.scales
        return cls(
            trunk=trunk,
            heads=heads,
            pde_fn=pde_fn,
            lams=tuple(lams),
            x_min=sc.x_min_iso if sc is not None else None,
            x_max=sc.x_max_iso if sc is not None else None,
            T_refs=jnp.full((n_doms,), sc.T_ref if sc is not None else 0.0),
            T_scale=sc.T_scale if sc is not None else 1.0,
            weights=weights,
            loss_fn=loss_fn,
        )

    def __call__(self, x: jax.Array, domain_idx: int = 0) -> jax.Array:
        return self.submodels[domain_idx](x)


class _AdaIDomainNet(eqx.Module):
    """Проекция AdaI-PINN для конкретного домена `i` с индивидуальными наклонами активаций `slopes`."""
    layers: tuple[eqx.nn.Linear, ...]
    slopes: jax.Array
    fn: Callable = eqx.field(static=True)
    x_min: jax.Array | None = None
    x_max: jax.Array | None = None
    T_ref: float | jax.Array = 0.0
    T_scale: float = 1.0

    def __call__(self, x: jax.Array) -> jax.Array:
        x_in = 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0 if self.x_min is not None else x

        def forward_one(pt: jax.Array) -> jax.Array:
            h = pt
            for layer, a in zip(self.layers[:-1], self.slopes):
                h = self.fn(a * layer(h))
            return self.layers[-1](h)

        return self.T_ref + self.T_scale * jax.vmap(forward_one)(x_in)


class AdaIPINN(eqx.Module):
    """Adaptive Interface PINN (I-PINN / AdaI-PINN, Sarma & Roy et al., CMAME 2024).

    Как работает метод:
        Использует общую для всех доменов сеть (единые веса `layers`), но каждому домену `m`
        назначает собственный обучаемый вектор наклонов активации `domain_slopes[m, l]`
        (инициализируется `1.0`). Общие веса обеспечивают связность поля по всей сборке,
        а доменные коэффициенты активации формируют точный излом градиента на интерфейсах.

    Пример сборки:
        >>> model = AdaIPINN.from_data(
        ...     data, arch=(4, 64), pde_fn=laplace, lams=LAMS,
        ...     activation=jax.nn.silu, key=key,
        ... )
    """
    layers: tuple[eqx.nn.Linear, ...]
    domain_slopes: jax.Array
    fn: Callable = eqx.field(static=True)
    pde_fn: Callable = eqx.field(static=True)
    lams: tuple = eqx.field(static=True)
    x_min: jax.Array | None = None
    x_max: jax.Array | None = None
    T_refs: jax.Array | None = None
    T_scale: float = 1.0
    weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    loss_fn: Loss = StandardLoss()

    @property
    def n_domains(self) -> int:
        return len(self.lams)

    @property
    def submodels(self) -> tuple[PINN, ...]:
        t_refs = self.T_refs if self.T_refs is not None else jnp.zeros((self.n_domains,))
        return tuple(
            PINN(
                net=_AdaIDomainNet(
                    layers=self.layers,
                    slopes=self.domain_slopes[i],
                    fn=self.fn,
                    x_min=self.x_min,
                    x_max=self.x_max,
                    T_ref=t_refs[i],
                    T_scale=self.T_scale,
                ),
                pde_fn=self.pde_fn,
                lam=self.lams[i],
            )
            for i in range(self.n_domains)
        )

    @property
    def trainable(self):
        return (self.layers, self.domain_slopes)

    @property
    def loss_weights(self) -> tuple[float, float, float, float, float, float]:
        return self.weights

    def with_trainable(self, new_pair) -> "AdaIPINN":
        new_layers, new_slopes = new_pair
        return eqx.tree_at(lambda m: (m.layers, m.domain_slopes), self, (new_layers, new_slopes))

    def predict_domain(self, geometries: tuple | list, x: jax.Array) -> jax.Array:
        t_pred = jnp.full((len(x),), jnp.nan, dtype=x.dtype)
        for pinn, geom in zip(self.submodels, geometries):
            mask = geom.is_inside(x) & jnp.isnan(t_pred)
            t_pred = jnp.where(mask, pinn(x).ravel(), t_pred)
        return t_pred.reshape(-1, 1)


    @classmethod
    def from_data(
        cls,
        data,
        arch: tuple[int, int],
        pde_fn: Callable,
        lams: tuple | list,
        activation: Callable = jax.nn.tanh,
        weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        loss_fn: Loss = StandardLoss(),
        *,
        key: jax.Array,
    ) -> "AdaIPINN":
        n_doms = len(data.geometries)
        if len(lams) != n_doms:
            raise ValueError(f"Длина lams ({len(lams)}) != числу доменов ({n_doms})")

        n_layers, width = arch
        if n_layers < 2:
            raise ValueError(f"num_layers должен быть >= 2, получено {n_layers}")

        first_geom, *_ = data.geometries
        first_colloc, *_ = data.colloc
        dim = getattr(first_geom, "dim", first_colloc.shape[-1])

        base_mlp = MLP(dim, width, 1, n_layers, activation=activation, key=key)
        domain_slopes = jnp.ones((n_doms, n_layers - 1), dtype=jnp.float32)
        sc = data.scales

        return cls(
            layers=base_mlp.layers,
            domain_slopes=domain_slopes,
            fn=activation,
            pde_fn=pde_fn,
            lams=tuple(lams),
            x_min=sc.x_min_iso if sc is not None else None,
            x_max=sc.x_max_iso if sc is not None else None,
            T_refs=jnp.full((n_doms,), sc.T_ref if sc is not None else 0.0),
            T_scale=sc.T_scale if sc is not None else 1.0,
            weights=weights,
            loss_fn=loss_fn,
        )

    def __call__(self, x: jax.Array, domain_idx: int = 0) -> jax.Array:
        return self.submodels[domain_idx](x)
