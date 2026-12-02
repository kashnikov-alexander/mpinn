"""Нейросетевые архитектуры для PINN/MPINN (MLP, ModifiedMLP, PirateNet, FourierFeatures, ScaledNet, HardBCWrapper)."""

from __future__ import annotations
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp


def _init_linear_glorot(in_features: int, out_features: int, key: jax.Array) -> eqx.nn.Linear:
    """Создаёт eqx.nn.Linear с канонической для PINN инициализацией Glorot Normal и нулевыми смещениями."""
    layer = eqx.nn.Linear(in_features, out_features, key=key)
    w_key, _ = jax.random.split(key)
    new_weight = jax.nn.initializers.glorot_normal()(w_key, layer.weight.shape, dtype=layer.weight.dtype)
    layer = eqx.tree_at(lambda l: l.weight, layer, new_weight)
    layer = eqx.tree_at(lambda l: l.bias, layer, jnp.zeros_like(layer.bias))
    return layer


class MLP(eqx.Module):
    """Классический многослойный перцептрон (Multi-Layer Perceptron) с инициализацией Glorot Normal.

    Источник:
        Raissi, Perdikaris, Karniadakis, "Physics-informed neural networks: A deep learning framework
        for solving forward and inverse problems involving nonlinear partial differential equations",
        Journal of Computational Physics (JCP), 2019.

    Как работает:
        Последовательно применяет `num_layers - 1` полносвязных скрытых слоёв ширины `dmid`
        с гладкой функцией активации (`tanh` или `jax.nn.silu` / Swish) и линейный выходной слой.

    Пример использования:
        >>> net = MLP(din=2, dmid=64, dout=1, num_layers=4, activation=jax.nn.silu, key=key)
    """
    layers: tuple[eqx.nn.Linear, ...]
    activation: Callable = eqx.field(static=True)

    def __init__(
        self,
        din: int,
        dmid: int,
        dout: int,
        num_layers: int,
        activation: Callable = jax.nn.tanh,
        *,
        key: jax.Array,
    ):
        if num_layers < 2:
            raise ValueError(f"num_layers должен быть >= 2, получено {num_layers}")
        keys = jax.random.split(key, num_layers)
        dims = [din] + [dmid] * (num_layers - 1) + [dout]
        self.layers = tuple(
            _init_linear_glorot(dims[i], dims[i + 1], keys[i])
            for i in range(num_layers)
        )
        self.activation = activation

    def __call__(self, x: jax.Array) -> jax.Array:
        def forward_one(pt: jax.Array) -> jax.Array:
            h = pt
            for layer in self.layers[:-1]:
                h = self.activation(layer(h))
            return self.layers[-1](h)

        return jax.vmap(forward_one)(x)


# Псевдоним для обратной совместимости с существующими тестами и скриптами
FCNet = MLP


class ModifiedMLP(eqx.Module):
    """Модифицированный перцептрон с двумя энкодерами координат U, V и мультипликативным гейтингом.

    Источник:
        S. Wang, Y. Teng, P. Perdikaris, "Understanding and Mitigating Gradient Flow Pathologies
        in Physics-Informed Neural Networks", SIAM Journal on Scientific Computing (SISC), 2021
        (arXiv:2001.04536).

    Как работает метод:
        В обычном MLP при дифференцировании 2-го порядка градиенты по параметрам затухают в глубине сети.
        ModifiedMLP решает это за счёт прямой инъекции входных координат `x` в каждый скрытый слой:
        1. Вход `x` проецируется в два независимых энкодера:
           `u = sigma(W_u @ x + b_u)` и `v = sigma(W_v @ x + b_v)`.
        2. На каждом скрытом слое `l` вычисляется вентиль `z^(l) = sigma(W^(l) @ h^(l) + b^(l))`,
           после чего признаки смешиваются по формуле:
           `h^(l+1) = (1 - z^(l)) * u + z^(l) * v`.
        Это удерживает постоянный приток пространственных градиентов ко всем слоям и заметно
        подавляет ступеньки и осцилляции на интерфейсах сред.

    Пример использования:
        >>> net = ModifiedMLP(din=2, dmid=64, dout=1, num_layers=4, activation=jax.nn.tanh, key=key)
    """
    enc_u: eqx.nn.Linear
    enc_v: eqx.nn.Linear
    hidden_layers: tuple[eqx.nn.Linear, ...]
    out_layer: eqx.nn.Linear
    activation: Callable = eqx.field(static=True)

    def __init__(
        self,
        din: int,
        dmid: int,
        dout: int,
        num_layers: int,
        activation: Callable = jax.nn.tanh,
        *,
        key: jax.Array,
    ):
        if num_layers < 2:
            raise ValueError(f"num_layers должен быть >= 2, получено {num_layers}")
        keys = jax.random.split(key, num_layers + 2)
        self.enc_u = _init_linear_glorot(din, dmid, keys[0])
        self.enc_v = _init_linear_glorot(din, dmid, keys[1])
        dims = [din] + [dmid] * (num_layers - 1)
        self.hidden_layers = tuple(
            _init_linear_glorot(dims[i], dims[i + 1], keys[i + 2])
            for i in range(num_layers - 1)
        )
        self.out_layer = _init_linear_glorot(dmid, dout, keys[-1])
        self.activation = activation

    def __call__(self, x: jax.Array) -> jax.Array:
        def forward_one(pt: jax.Array) -> jax.Array:
            u = self.activation(self.enc_u(pt))
            v = self.activation(self.enc_v(pt))
            h = pt
            for layer in self.hidden_layers:
                z = self.activation(layer(h))
                h = (1.0 - z) * u + z * v
            return self.out_layer(h)

        return jax.vmap(forward_one)(x)


class PirateBlock(eqx.Module):
    """Адаптивный резидуальный блок сети PirateNet с инициализацией гейта alpha = 0."""
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    fc3: eqx.nn.Linear
    alpha: jax.Array
    activation: Callable = eqx.field(static=True)

    def __init__(self, dmid: int, activation: Callable = jax.nn.tanh, *, key: jax.Array):
        k1, k2, k3 = jax.random.split(key, 3)
        self.fc1 = _init_linear_glorot(dmid, dmid, k1)
        self.fc2 = _init_linear_glorot(dmid, dmid, k2)
        self.fc3 = _init_linear_glorot(dmid, dmid, k3)
        self.alpha = jnp.array(0.0, dtype=jnp.float32)
        self.activation = activation

    def __call__(self, x: jax.Array, u: jax.Array, v: jax.Array) -> jax.Array:
        f = self.activation(self.fc1(x))
        z1 = f * u + (1.0 - f) * v
        g = self.activation(self.fc2(z1))
        z2 = g * u + (1.0 - g) * v
        h = self.activation(self.fc3(z2))
        return self.alpha * h + (1.0 - self.alpha) * x


class PirateNet(eqx.Module):
    """Physics-Informed Residual Adaptive Network (PirateNet) со стартом из линейной модели.

    Источник:
        S. Wang, B. Li, Y. Chen, P. Perdikaris, "PirateNets: Physics-Informed Deep Learning
        with Residual Adaptive Networks", Journal of Machine Learning Research (JMLR), 2024
        (arXiv:2402.00326).

    Как работает метод:
        В глубоких PINN случайная инициализация портит вторые производные на ранних эпохах и часто
        приводит к «провалу» решения в плоскую константу. PirateNet устраняет эту проблему:
        1. Координаты `x` проецируются в начальное представление `x^(0) = sigma(W_in @ x + b_in)`
           и два энкодера `u = sigma(W_u @ x + b_u)`, `v = sigma(W_v @ x + b_v)`.
        2. Каждый блок `l` выполняет тройное гейтированное преобразование `h^(l)` и смешивает его
           с входом блока через **обучаемый скалярный параметр `alpha_l`**, инициализированный нулём:
           `x^(l+1) = alpha_l * h^(l) + (1 - alpha_l) * x^(l)`.
        3. На 0-й эпохе (`alpha_l = 0`) вся сеть эквивалентна гладкой 1-слойной базисной модели
           `W_out @ x^(0) + b_out` со здоровыми градиентами, а по мере обучения `alpha_l` плавно
           подключают нелинейную глубину ровно в той мере, в какой требует задача.

    Пример сборки в MPINN:
        >>> mpinn = MPINN.from_data(
        ...     data, archs=[(3, 64), (3, 64), (3, 64)], pde_fn=laplace, lams=LAMS,
        ...     net_cls=PirateNet, activation=jax.nn.silu, key=key,
        ... )
    """
    in_proj: eqx.nn.Linear
    enc_u: eqx.nn.Linear
    enc_v: eqx.nn.Linear
    blocks: tuple[PirateBlock, ...]
    out_layer: eqx.nn.Linear
    activation: Callable = eqx.field(static=True)

    def __init__(
        self,
        din: int,
        dmid: int,
        dout: int,
        num_layers: int,
        activation: Callable = jax.nn.tanh,
        *,
        key: jax.Array,
    ):
        if num_layers < 2:
            raise ValueError(f"num_layers должен быть >= 2, получено {num_layers}")
        n_blocks = num_layers - 1
        keys = jax.random.split(key, n_blocks + 4)
        self.in_proj = _init_linear_glorot(din, dmid, keys[0])
        self.enc_u = _init_linear_glorot(din, dmid, keys[1])
        self.enc_v = _init_linear_glorot(din, dmid, keys[2])
        self.blocks = tuple(
            PirateBlock(dmid, activation=activation, key=keys[i + 3])
            for i in range(n_blocks)
        )
        self.out_layer = _init_linear_glorot(dmid, dout, keys[-1])
        self.activation = activation

    def __call__(self, x: jax.Array) -> jax.Array:
        def forward_one(pt: jax.Array) -> jax.Array:
            h = self.activation(self.in_proj(pt))
            u = self.activation(self.enc_u(pt))
            v = self.activation(self.enc_v(pt))
            for block in self.blocks:
                h = block(h, u, v)
            return self.out_layer(h)

        return jax.vmap(forward_one)(x)


class FourierFeatures(eqx.Module):
    """Слой случайных признаков Фурье (RFF) для подавления spectral bias."""
    B: jax.Array
    base_net: eqx.Module

    def __init__(
        self,
        din: int,
        num_frequencies: int,
        base_net: eqx.Module,
        sigma: float = 1.0,
        *,
        key: jax.Array,
    ):
        self.B = jax.random.normal(key, (din, num_frequencies)) * sigma
        self.base_net = base_net

    def __call__(self, x: jax.Array) -> jax.Array:
        proj = 2.0 * jnp.pi * (x @ self.B)
        ff = jnp.concatenate([jnp.sin(proj), jnp.cos(proj)], axis=-1)
        return self.base_net(ff)


class ScaledNet(eqx.Module):
    """Обезразмеривание входа x -> [-1, 1] и выхода -> T_ref + T_scale * y."""
    base: eqx.Module
    x_min: jax.Array
    x_max: jax.Array
    T_ref: float
    T_scale: float

    def __init__(
        self,
        base: eqx.Module,
        x_min: jax.Array,
        x_max: jax.Array,
        T_ref: float = 0.0,
        T_scale: float = 1.0,
    ):
        self.base = base
        self.x_min = jnp.asarray(x_min)
        self.x_max = jnp.asarray(x_max)
        self.T_ref = float(T_ref)
        self.T_scale = float(T_scale)

    def __call__(self, x: jax.Array) -> jax.Array:
        x_norm = 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0
        return self.T_ref + self.T_scale * self.base(x_norm)
    
    @classmethod
    def from_scales(cls, base: eqx.Module, scales) -> "ScaledNet":
        return cls(
        base=base,
        x_min=scales.x_min_iso,
        x_max=scales.x_max_iso,
        T_ref=scales.T_ref,
        T_scale=scales.T_scale,
        )

    
class HardBCWrapper(eqx.Module):
    """Жёсткое выполнение ГУ Дирихле: T(x) = T_dirichlet(x) + distance_fn(x) * net(x).
    distance_fn(x) должна обращаться в 0 на границе Дирихле (например, SDF примитива).
    """
    net: eqx.Module
    distance_fn: Callable = eqx.field(static=True)
    boundary_val: float | Callable = eqx.field(static=True)

    def __call__(self, x: jax.Array) -> jax.Array:
        phi = jnp.asarray(self.distance_fn(x)).reshape(-1, 1)
        if callable(self.boundary_val):
          t0 = jnp.asarray(self.boundary_val(x)).reshape(-1, 1)
        else:
           t0 = self.boundary_val
        return t0 + phi * self.net(x)


class AdaptiveActivation(eqx.Module):
    """Обучаемая функция активации с адаптивным наклоном (L-LAAF): `sigma(a * x)`.

    Источник:
        A. D. Jagtap, K. Kawaguchi, G. E. Karniadakis, "Locally adaptive activation functions
        with slope recovery for deep and physics-informed neural networks", JCP, 2020 (arXiv:1909.12228).

    Пример сборки:
        >>> net = PirateNet(2, 64, 1, 4, activation=AdaptiveActivation(jax.nn.tanh), key=key)
    """
    fn: Callable = eqx.field(static=True)
    a: jax.Array

    def __init__(self, fn: Callable = jax.nn.tanh, a_init: float = 1.0):
        self.fn = fn
        self.a = jnp.array(a_init, dtype=jnp.float32)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fn(self.a * x)


class RWFLinear(eqx.Module):
    """Линейный слой с Random Weight Factorization: W = diag(exp(s)) @ V (Wang et al., 2023)."""
    V: jax.Array
    s: jax.Array
    bias: jax.Array | None

    @classmethod
    def from_linear(cls, layer: eqx.nn.Linear, key: jax.Array, mu_s: float = 1.0, sigma_s: float = 0.1) -> "RWFLinear":
        s = mu_s + sigma_s * jax.random.normal(key, (layer.out_features,), dtype=layer.weight.dtype)
        V = layer.weight / jnp.exp(s)[:, None]
        return cls(V=V, s=s, bias=layer.bias)

    def __call__(self, x: jax.Array) -> jax.Array:
        y = jnp.exp(self.s) * (self.V @ x)
        return y + self.bias if self.bias is not None else y


def apply_rwf(model: eqx.Module, key: jax.Array, mu_s: float = 1.0, sigma_s: float = 0.1) -> eqx.Module:
    """Функционально заменяет все eqx.nn.Linear внутри любой модели на RWFLinear."""
    is_linear = lambda leaf: isinstance(leaf, eqx.nn.Linear)
    leaves, treedef = jax.tree.flatten(model, is_leaf=is_linear)
    n_lin = sum(1 for lf in leaves if is_linear(lf))
    keys = iter(jax.random.split(key, max(n_lin, 1)))
    new_leaves = [
        RWFLinear.from_linear(lf, next(keys), mu_s=mu_s, sigma_s=sigma_s) if is_linear(lf) else lf
        for lf in leaves
    ]
    return jax.tree.unflatten(treedef, new_leaves)


class CuspFeatures(eqx.Module):
    """Слой Cusp-Capturing для захвата изломов градиента на интерфейсах в одной нейросети.

    Источник:
        Y.-H. Tseng, T.-S. Lin, W.-F. Hu, M.-C. Lai, "A cusp-capturing PINN for elliptic
        interface problems", Journal of Computational Physics (JCP), 2023 (arXiv:2210.08424),
        а также Discontinuity-Representing PINNs (DR-PINN).

    Как работает метод:
        Обычные гладкие сети (`tanh`, `silu`) принадлежат классу C^inf и сглаживают излом
        нормальной производной градиента `dT/dn` на границе раздела сред с разными `lam_1 != lam_2`.
        `CuspFeatures` расширяет входной вектор координат `x` модулями знаковых расстояний
        до каждого интерфейса `Gamma_k` (где `sdf_k(x) = 0`):
            z(x) = [x, sqrt(sdf_1(x)^2 + eps), ..., sqrt(sdf_K(x)^2 + eps)].
        1. Непрерывность `|sdf_k(x)|` автоматически гарантирует непрерывность температуры
           `[T] = 0` на границе раздела без штрафного слагаемого в функции потерь.
        2. Смена знака производной `d|sdf_k|/dn` при переходе через `sdf_k(x) = 0` даёт сети
           аналитический «шарнир» для точного излома теплового потока.
        3. Гладкая регуляризация `sqrt(phi^2 + eps)` (`eps = 1e-12`) сохраняет бесконечную
           дифференцируемость внутри доменов и предотвращает `NaN` в `jax.jvp` на самой границе.

    Ограничения:
        1. Требует быстрого вычисления знакового расстояния `sdf_k(x)` во всех внутренних точках
           (подходит для аналитических/CSG-геометрий, но неудобно для произвольных облаков точек).
        2. Предполагает идеальный тепловой контакт (`R_contact = 0`); при наличии скачка температуры
           на контакте используйте `MPINN` или `AdaIPINN` с `InterfaceBC` / `InterfaceRobinBC`.
        3. Входная размерность `base_net` должна быть равна `dim + len(sdf_fns)`.

    Пример сборки:
        >>> sdf_1 = lambda xy: jnp.linalg.norm(xy, axis=-1) - 4.0
        >>> sdf_2 = lambda xy: jnp.linalg.norm(xy, axis=-1) - 6.0
        >>> base = PirateNet(din=4, dmid=64, dout=1, num_layers=4, activation=jax.nn.silu, key=key)
        >>> net = ScaledNet.from_scales(CuspFeatures((sdf_1, sdf_2), base), data.scales)
    """
    base_net: eqx.Module
    sdf_fns: tuple[Callable, ...] = eqx.field(static=True)
    eps: float = eqx.field(static=True, default=1e-12)

    def __init__(
        self,
        sdf_fns: tuple[Callable, ...] | list[Callable],
        base_net: eqx.Module,
        eps: float = 1e-12,
    ):
        self.sdf_fns = tuple(
            (fn.sdf if hasattr(fn, "sdf") else fn) for fn in sdf_fns
        )
        self.base_net = base_net
        self.eps = float(eps)

    def __call__(self, x: jax.Array) -> jax.Array:
        cusps = [
            jnp.sqrt(jnp.asarray(fn(x)).reshape(len(x), 1) ** 2 + self.eps)
            for fn in self.sdf_fns
        ]
        aug_x = jnp.concatenate([x, *cusps], axis=-1)
        return self.base_net(aug_x)
