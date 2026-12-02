"""Модульные коллбэки для блочного обучения в fit():
Callback, EarlyStopping, PrintLogger, AdaptiveWeights (BRDR) и AdaptiveCollocation (RAD).
"""

from __future__ import annotations
from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp


class Callback:
    """Базовый класс хуков, вызываемых на границах чанков в `fit()`.

    Пример создания собственного коллбэка:
        >>> class MyCallback(Callback):
        ...     def on_chunk_end(self, step, model, data, losses, aux):
        ...         return model, data, False
    """

    def on_chunk_end(self, step: int, model, data, losses: jax.Array, aux: jax.Array):
        """Вызывается после каждого чанка эпох. Возвращает `(model, data, stop: bool)`."""
        return model, data, False

    def on_train_end(self, model):
        """Вызывается после завершения всех чанков (например, для возврата `best_model`)."""
        return model


class EarlyStopping(Callback):
    """Ранняя остановка обучения при выходе метрики на плато с восстановлением лучшей модели.

    Как работает:
        На границе каждого чанка вычисляет целевую метрику (`metric_fn(model, data)` или средний лосс чанка).
        Если улучшение превышает `min_delta`, сохраняет снимок модели и сбрасывает счётчик ожидания.
        Когда число чанков без прогресса достигает `patience`, останавливает цикл и в `on_train_end`
        возвращает лучшие веса.

    Пример использования:
        >>> es = EarlyStopping(
        ...     patience=6,
        ...     min_delta=1e-4,
        ...     metric_fn=lambda m, d: evaluate(m, d)[0]["rl2"],
        ... )
        >>> model, state, hist = fit(model, data, tx, n_epochs=10_000, chunk_size=250, callbacks=[es])
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-5,
        metric_fn: Callable | None = None,
        restore_best: bool = True,
    ):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.metric_fn = metric_fn
        self.restore_best = bool(restore_best)
        self.best_score = float("inf")
        self.best_step = 0
        self.wait = 0
        self.best_model = None

    def on_chunk_end(self, step: int, model, data, losses: jax.Array, aux: jax.Array):
        score = float(self.metric_fn(model, data)) if self.metric_fn is not None else float(jnp.mean(losses))
        if score < self.best_score - self.min_delta:
            self.best_score = score
            self.best_step = int(step)
            self.wait = 0
            if self.restore_best:
                self.best_model = model
            return model, data, False

        self.wait += 1
        return model, data, self.wait >= self.patience

    def on_train_end(self, model):
        if self.restore_best and self.best_model is not None:
            return self.best_model
        return model


class PrintLogger(Callback):
    """Аккуратный вывод прогресса обучения и валидационной метрики на границах чанков.

    Пример использования:
        >>> logger = PrintLogger(
        ...     metric_fn=lambda m, d: evaluate(m, d)[0]["max_error"],
        ...     metric_name="max_err",
        ...     every_chunks=2,
        ...     prefix="Adam",
        ... )
        >>> model, state, hist = fit(model, data, tx, n_epochs=5000, chunk_size=250, callbacks=[logger])
    """

    def __init__(
        self,
        metric_fn: Callable | None = None,
        metric_name: str = "metric",
        every_chunks: int = 1,
        prefix: str = "",
    ):
        self.metric_fn = metric_fn
        self.metric_name = metric_name
        self.every_chunks = max(1, int(every_chunks))
        self.prefix = f"[{prefix}] " if prefix else ""
        self._chunk_idx = 0

    def on_chunk_end(self, step: int, model, data, losses: jax.Array, aux: jax.Array):
        self._chunk_idx += 1
        if self._chunk_idx % self.every_chunks != 0:
            return model, data, False

        last_loss = float(jnp.asarray(losses).reshape(-1)[-1])
        msg = f"{self.prefix}step={step:>6d} | loss={last_loss:.3e}"
        if self.metric_fn is not None:
            msg += f" | {self.metric_name}={float(self.metric_fn(model, data)):.3e}"
        print(msg)
        return model, data, False


class AdaptiveWeights(Callback):
    """Динамическая балансировка весов слагаемых лосса по относительной скорости затухания (BRDR).

    Источник:
        Chen et al., "Balanced Residual Decay Rate for Physics-Informed Neural Networks",
        Journal of Computational Physics (JCP), 2025 (а также идеи SoftAdapt, Heydari et al., 2019).

    Как работает метод:
        1. На первом чанке запоминает начальные уровни всех активных невязок `L_k(0)`.
        2. На каждом следующем чанке обновляет экспоненциальное скользящее среднее `L_bar_k(t)`
           и вычисляет относительный коэффициент остатка `r_k(t) = L_bar_k(t) / (L_k(0) + eps)`.
        3. Компоненты, которые затухают медленнее остальных (большое `r_k`), получают больший вес
           `w_hat_k ~ (r_k ** alpha)`, нормированный так, чтобы сумма активных весов сохранялась,
           и плавно сглаженный с коэффициентом `beta`.
        4. Неактивные компоненты (`weight == 0.0`, например Робин при его отсутствии) остаются строго 0.0,
           а сам вектор весов хранится как `jax.Array`, поэтому XLA не перекомпилирует `_scan_chunk`.

    Пример сборки:
        >>> aw = AdaptiveWeights(alpha=0.5, beta=0.9, min_weight=0.1, max_weight=50.0)
        >>> model, state, hist = fit(
        ...     model, data, tx, n_epochs=8000, chunk_size=250,
        ...     callbacks=[aw, PrintLogger()],
        ... )
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.9,
        min_weight: float = 0.1,
        max_weight: float = 100.0,
        every_chunks: int = 1,
    ):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.every_chunks = max(1, int(every_chunks))
        self._chunk_idx = 0
        self.init_losses: jax.Array | None = None
        self.ema_losses: jax.Array | None = None

    def on_chunk_end(self, step: int, model, data, losses: jax.Array, aux: jax.Array):
        self._chunk_idx += 1
        l_pde, _, l_dir, l_neu, l_rob, l_if_t, l_if_flux = jnp.mean(aux, axis=0)
        all_comp = jnp.stack([l_pde, l_dir, l_neu, l_rob, l_if_t, l_if_flux])

        curr_w = jnp.asarray(model.weights, dtype=jnp.float32)
        comp = all_comp[: len(curr_w)]

        if self.init_losses is None:
            self.init_losses = jnp.maximum(comp, 1e-12)
            self.ema_losses = comp
            return model, data, False

        self.ema_losses = self.beta * self.ema_losses + (1.0 - self.beta) * comp
        if self._chunk_idx % self.every_chunks != 0:
            return model, data, False

        active = curr_w > 0.0
        decay_ratio = self.ema_losses / self.init_losses
        raw = jnp.where(active, (decay_ratio + 1e-12) ** self.alpha, 0.0)
        target_sum = jnp.sum(jnp.where(active, curr_w, 0.0))
        scaled = raw * (target_sum / jnp.maximum(jnp.sum(raw), 1e-12))
        clipped = jnp.where(active, jnp.clip(scaled, self.min_weight, self.max_weight), 0.0)
        new_w = self.beta * curr_w + (1.0 - self.beta) * clipped

        new_model = eqx.tree_at(lambda m: m.weights, model, new_w)
        return new_model, data, False


class AdaptiveCollocation(Callback):
    """Адаптивное перераспределение точек коллокации в зоны высокой невязки PDE (RAD / AC-PINN).

    Источник:
        1. Wu et al., "A comprehensive study of non-adaptive and residual-based adaptive sampling
           for physics-informed neural networks", CMAME, 2023 (метод RAD, ур. 5).
        2. Tessema et al., Physica Scripta, 2026 (AC-PINN — адаптивное уплотнение точек в слоях).

    Как работает метод:
        Раз в `every_chunks` чанков для каждого домена:
        1. Генерирует плотный пул из `n_candidates` случайных внутренних точек.
        2. Вычисляет модуль невязки уравнения `|r_pde(x)|` текущей нейросетью.
        3. Строит плотность вероятности RAD: `p(x) ~ |r_pde(x)|^k / E[|r_pde(x)|^k] + c`,
           которая концентрирует точки у крутых градиентов и интерфейсов, но сохраняет покрытие
           всего объёма за счёт базового уровня `c`.
        4. Перевыбирает `N_i` точек коллокации с весами `p(x)` и обновляет `data.colloc` без изменения
           формы массивов (без перекомпиляции XLA-графа).

    Пример сборки:
        >>> rad = AdaptiveCollocation(n_candidates=8000, k=1.0, c=1.0, every_chunks=4, seed=42)
        >>> model, state, hist = fit(
        ...     model, data, tx, n_epochs=10_000, chunk_size=250,
        ...     callbacks=[rad, EarlyStopping(patience=6), PrintLogger()],
        ... )
    """

    def __init__(
        self,
        n_candidates: int = 8000,
        k: float = 1.0,
        c: float = 1.0,
        every_chunks: int = 4,
        seed: int = 0,
    ):
        self.n_candidates = int(n_candidates)
        self.k = float(k)
        self.c = float(c)
        self.every_chunks = max(1, int(every_chunks))
        self.rng = jax.random.PRNGKey(seed)
        self._chunk_idx = 0

    def on_chunk_end(self, step: int, model, data, losses: jax.Array, aux: jax.Array):
        self._chunk_idx += 1
        if self._chunk_idx % self.every_chunks != 0:
            return model, data, False

        submodels = model.submodels
        n_doms = len(submodels)
        sources = data.sources if len(data.sources) == n_doms else (0.0,) * n_doms
        pde_scale = data.scales.pde_scale if data.scales is not None else 1.0

        keys = jax.random.split(self.rng, 2 * n_doms + 1)
        self.rng = keys[-1]

        new_colloc = []
        for i, (pinn_i, geom_i, old_pts, src_i) in enumerate(
            zip(submodels, data.geometries, data.colloc, sources)
        ):
            k_cand = keys[2 * i]
            k_draw = keys[2 * i + 1]
            cand_pts = geom_i.sample_interior(self.n_candidates, rng=k_cand, method="random")
            res = jnp.abs(pinn_i.pde_fn(pinn_i.net, cand_pts, pinn_i.lam, src_i).ravel()) / pde_scale
            err_k = res ** self.k
            probs = err_k / jnp.maximum(jnp.mean(err_k), 1e-12) + self.c
            probs = probs / jnp.sum(probs)
            idx = jax.random.choice(k_draw, self.n_candidates, shape=(len(old_pts),), replace=False, p=probs)
            new_colloc.append(cand_pts[idx])
        new_data = eqx.tree_at(lambda d: d.colloc, data, tuple(new_colloc))
        return model, new_data, False


class ReLoBRaLoWeights(Callback):
    """Адаптивная балансировка весов с краткосрочной памятью и случайным возвратом (ReLoBRaLo).

    Источник:
        Bischof & Kraus, "Multi-Objective Loss Balancing for Physics-Informed Deep Learning",
        CMAME, 2025 (arXiv:2110.09813).

    Как работает метод:
        1. Вычисляет два набора весов через softmax с температурой `temp`:
           - краткосрочный `w_step` по отношению к предыдущему чанку `L(t) / L(t-1)` (ловит локальные плато);
           - долгосрочный `w_init` по отношению к старту `L(t) / L(0)` (удерживает глобальный баланс).
        2. Обновляет веса по формуле `w = alpha * (rho * w_prev + (1 - rho) * w_init) + (1 - alpha) * w_step`,
           где `rho ~ Bernoulli(lookback_prob)` периодически сбрасывает накопившееся смещение к старту.
        3. При использовании с `CAMLGateLoss`/`CAMLLoss` рекомендуется задавать `start_step = td + tr`.

    Пример сборки:
        >>> relo = ReLoBRaLoWeights(alpha=0.9, temp=0.1, lookback_prob=0.9, start_step=2000)
        >>> model, state, hist = fit(
        ...     model, data, tx, n_epochs=10_000, chunk_size=250,
        ...     callbacks=[relo, EarlyStopping(patience=6), PrintLogger()],
        ... )
    """

    def __init__(
        self,
        alpha: float = 0.9,
        temp: float = 0.1,
        lookback_prob: float = 0.9,
        min_weight: float = 0.05,
        max_weight: float = 100.0,
        start_step: int = 0,
        seed: int = 0,
    ):
        self.alpha = float(alpha)
        self.temp = float(temp)
        self.lookback_prob = float(lookback_prob)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.start_step = int(start_step)
        self.rng = jax.random.PRNGKey(seed)
        self.init_losses: jax.Array | None = None
        self.prev_losses: jax.Array | None = None

    def _softmax_weights(self, ratio: jax.Array, active: jax.Array, target_sum: jax.Array) -> jax.Array:
        logits = jnp.where(active, jnp.clip(ratio / max(self.temp, 1e-4), -20.0, 20.0), -1e9)
        probs = jax.nn.softmax(logits)
        return jnp.where(active, probs * target_sum, 0.0)

    def on_chunk_end(self, step: int, model, data, losses: jax.Array, aux: jax.Array):
        if int(step) < self.start_step:
            return model, data, False

        l_pde, _, l_dir, l_neu, l_rob, l_if_t, l_if_flux = jnp.mean(aux, axis=0)
        all_comp = jnp.stack([l_pde, l_dir, l_neu, l_rob, l_if_t, l_if_flux])
        curr_w = jnp.asarray(model.weights, dtype=jnp.float32)
        comp = jnp.maximum(all_comp[: len(curr_w)], 1e-12)

        if self.init_losses is None:
            self.init_losses = comp
            self.prev_losses = comp
            return model, data, False

        active = curr_w > 0.0
        target_sum = jnp.sum(jnp.where(active, curr_w, 0.0))

        w_step = self._softmax_weights(comp / self.prev_losses, active, target_sum)
        w_init = self._softmax_weights(comp / self.init_losses, active, target_sum)

        self.rng, k_rho = jax.random.split(self.rng)
        rho = jax.random.bernoulli(k_rho, p=self.lookback_prob).astype(jnp.float32)

        blended = self.alpha * (rho * curr_w + (1.0 - rho) * w_init) + (1.0 - self.alpha) * w_step
        new_w = jnp.where(active, jnp.clip(blended, self.min_weight, self.max_weight), 0.0)
        self.prev_losses = comp

        new_model = eqx.tree_at(lambda m: m.weights, model, new_w)
        return new_model, data, False


class SWACallback(Callback):
    """Стохастическое усреднение весов модели на последних этапах обучения (SWA / Polyak Averaging).

    Источник:
        P. Izmailov, D. Podoprikhin, T. Garipov, D. Vetrov, A. G. Wilson,
        "Averaging Weights Leads to Wider Optima and Better Generalization",
        UAI, 2018 (arXiv:1803.05407).

    Как работает метод:
        Начиная с шага `start_step` на каждом `every_chunks`-м чанке накапливает скользящее среднее
        всех обучаемых весов нейросети: `w_avg = (n * w_avg + w_curr) / (n + 1)`.
        В `on_train_end` подставляет усреднённые веса в модель, сглаживая высокочастотный шум `Adam`
        и переводя решение в более широкий и устойчивый минимум (отлично работает перед `fit_lbfgs`).

    Пример сборки:
        >>> swa = SWACallback(start_step=4000, every_chunks=1)
        >>> model, state, hist = fit(model, data, tx, n_epochs=6000, chunk_size=250, callbacks=[swa])
    """

    def __init__(self, start_step: int = 2000, every_chunks: int = 1):
        self.start_step = int(start_step)
        self.every_chunks = max(1, int(every_chunks))
        self._chunk_idx = 0
        self.n_averaged = 0
        self.avg_trainable = None

    def on_chunk_end(self, step: int, model, data, losses: jax.Array, aux: jax.Array):
        self._chunk_idx += 1
        if int(step) < self.start_step or (self._chunk_idx % self.every_chunks != 0):
            return model, data, False

        curr_t = model.trainable
        if self.avg_trainable is None:
            self.avg_trainable = curr_t
            self.n_averaged = 1
        else:
            n = self.n_averaged
            self.avg_trainable = jax.tree.map(lambda a, b: (n * a + b) / (n + 1), self.avg_trainable, curr_t)
            self.n_averaged = n + 1

        return model, data, False

    def on_train_end(self, model):
        if self.avg_trainable is not None:
            return model.with_trainable(self.avg_trainable)
        return model


class GradNormWeights(Callback):
    """Градиентная балансировка весов лосса (Learning Rate Annealing / GradNorm, Wang et al., SISC 2021).

    Источник:
        1. S. Wang, Y. Teng, P. Perdikaris, "Understanding and Mitigating Gradient Flow Pathologies
           in Physics-Informed Neural Networks", SIAM J. Sci. Comput. (SISC), 2021 (arXiv:2001.04536).
        2. S. Wang, S. Sankaran, H. Wang, P. Perdikaris, "An Expert's Guide to Training
           Physics-Informed Neural Networks", JMLR, 2024 (arXiv:2308.08468).

    Как работает метод:
        1. На границе чанка вычисляет глобальную L2-норму градиента по всем обучаемым весам сети
           отдельно для каждой активной компоненты лосса: `G_k = ||grad_theta L_k||_2`
           (через векторизованный `jax.jacrev`).
        2. Вычисляет целевые веса обратно пропорционально нормам градиентов:
           `w_hat_k = (sum_j G_j) / (G_k + eps)`, чтобы ни одно слагаемое (например, `L_pde`)
           не подавляло градиенты граничных условий и стыков.
        3. Нормирует `w_hat` так, чтобы сумма активных весов сохранялась (не сбивая эффективный `lr`),
           ограничивает диапазон `[min_weight, max_weight]` и сглаживает с коэффициентом `beta`.
        4. Неактивные компоненты (`weight == 0.0`) остаются строго нулевыми.

    Пример сборки:
        >>> gn = GradNormWeights(beta=0.9, min_weight=0.1, max_weight=100.0, start_step=2000)
        >>> model, state, hist = fit(
        ...     model, data, tx, n_epochs=10_000, chunk_size=250,
        ...     callbacks=[gn, EarlyStopping(patience=6), PrintLogger()],
        ... )
    """

    def __init__(
        self,
        beta: float = 0.9,
        min_weight: float = 0.05,
        max_weight: float = 100.0,
        every_chunks: int = 1,
        start_step: int = 0,
    ):
        self.beta = float(beta)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.every_chunks = max(1, int(every_chunks))
        self.start_step = int(start_step)
        self._chunk_idx = 0

    def on_chunk_end(self, step: int, model, data, losses: jax.Array, aux: jax.Array):
        self._chunk_idx += 1
        if int(step) < self.start_step or (self._chunk_idx % self.every_chunks != 0):
            return model, data, False

        curr_w = jnp.asarray(model.weights, dtype=jnp.float32)
        active = curr_w > 0.0
        if int(jnp.sum(active)) <= 1:
            return model, data, False

        spec = jax.tree.map(eqx.is_inexact_array, model.trainable)
        params, static = eqx.partition(model.trainable, spec)

        def _comp_vec(p):
            m = model.with_trainable(eqx.combine(p, static))
            _, a = m.loss_fn(m, data, step)
            l_pde, _, l_dir, l_neu, l_rob, l_if_t, l_if_flux = a
            all_c = jnp.stack([l_pde, l_dir, l_neu, l_rob, l_if_t, l_if_flux])
            return all_c[: len(curr_w)]

        jac = jax.jacrev(_comp_vec)(params)
        sq_norms = sum(
            jnp.sum(leaf ** 2, axis=tuple(range(1, leaf.ndim)))
            for leaf in jax.tree.leaves(jac)
        )
        g_norms = jnp.sqrt(jnp.maximum(sq_norms, 1e-16))

        active_g = jnp.where(active, g_norms, 0.0)
        raw = jnp.where(active, jnp.sum(active_g) / (g_norms + 1e-8), 0.0)
        target_sum = jnp.sum(jnp.where(active, curr_w, 0.0))
        scaled = raw * (target_sum / jnp.maximum(jnp.sum(raw), 1e-12))
        clipped = jnp.where(active, jnp.clip(scaled, self.min_weight, self.max_weight), 0.0)
        new_w = self.beta * curr_w + (1.0 - self.beta) * clipped

        new_model = eqx.tree_at(lambda m: m.weights, model, new_w)
        return new_model, data, False


class CAMLCallback(Callback):
    """Записывает историю сдвигов C_m на границах чанков и фиксирует итоговый C_m в CAMLWrapper."""

    def on_chunk_end(self, step: int, model, data, *args):
        if hasattr(model, "record_offset"):
            model = model.record_offset(step, data)
        return model, data, False
