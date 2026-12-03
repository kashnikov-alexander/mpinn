"""Точные аналитические решения для однослойных и многослойных (MPINN) задач теплопроводности.

Конвенции:
    - x0 / r0 — внутренняя (левая) граница Дирихле: T = T0.
    - x1 / r1 (или bounds[-1]) — внешняя (правая) граница: Dirichlet, Neumann или Robin.
    - Знак потока: -lam * dT/dn = q (закон Фурье, q вдоль внешней нормали).
    - Для 2D/3D радиальных задач функции автоматически принимают как 1D массив (N, 1),
      так и 2D/3D координаты (N, d), вычисляя радиус r = ||x - center||.
"""

from __future__ import annotations
import jax.numpy as jnp


# ==================== 1D однослойная плоская стенка ====================

def line_1d_dirichlet_exact(T0: float, T1: float, x0: float, x1: float):
    """T(x0)=T0, T(x1)=T1."""
    def exact(x):
        return T0 + (T1 - T0) * (x - x0) / (x1 - x0)
    return exact


def line_1d_neumann_exact(T0: float, q: float, x0: float, x1: float, lam: float):
    """T(x0)=T0, -lam*dT/dx|_{x1}=q."""
    grad = -q / lam
    def exact(x):
        return T0 + grad * (x - x0)
    return exact


def line_1d_robin_exact(T0: float, T_inf: float, h: float, x0: float, x1: float, lam: float):
    """T(x0)=T0, h*(T(x1)-T_inf) + lam*dT/dx|_{x1}=0."""
    A = h * (T_inf - T0) / (h * (x1 - x0) + lam)
    def exact(x):
        return T0 + A * (x - x0)
    return exact


# ==================== 1D однослойный цилиндр ====================

def cylinder_1d_dirichlet_exact(T0: float, T1: float, r0: float, r1: float):
    """T(r0)=T0, T(r1)=T1."""
    def exact(x):
        return T0 + (T1 - T0) * jnp.log(x / r0) / jnp.log(r1 / r0)
    return exact


def cylinder_1d_neumann_exact(T0: float, q: float, r0: float, r1: float, lam: float):
    """T(r0)=T0, -lam*dT/dr|_{r1}=q."""
    C = (-q / lam) * r1
    def exact(x):
        return T0 + C * jnp.log(x / r0)
    return exact


def cylinder_1d_robin_exact(T0: float, T_inf: float, h: float, r0: float, r1: float, lam: float):
    """T(r0)=T0, h*(T(r1)-T_inf) + lam*dT/dr|_{r1}=0."""
    C1 = h * r1 * (T_inf - T0) / (lam + h * r1 * jnp.log(r1 / r0))
    def exact(x):
        return T0 + C1 * jnp.log(x / r0)
    return exact


# ==================== 1D однослойная сфера ====================

def sphere_1d_dirichlet_exact(T0: float, T1: float, r0: float, r1: float):
    """T(r0)=T0, T(r1)=T1."""
    inv_r0 = 1.0 / r0
    inv_r1 = 1.0 / r1
    def exact(x):
        return T0 + (T1 - T0) * (inv_r0 - 1.0 / x) / (inv_r0 - inv_r1)
    return exact


def sphere_1d_neumann_exact(T0: float, q: float, r0: float, r1: float, lam: float):
    """T(r0)=T0, -lam*dT/dr|_{r1}=q."""
    grad = -q / lam
    def exact(x):
        return T0 - grad * r1**2 * (1.0 / x - 1.0 / r0)
    return exact


def sphere_1d_robin_exact(T0: float, T_inf: float, h: float, r0: float, r1: float, lam: float):
    """T(r0)=T0, h*(T(r1)-T_inf) + lam*dT/dr|_{r1}=0."""
    C1 = h * (T_inf - T0) / ((lam / r1**2) + h * (1.0 / r0 - 1.0 / r1))
    def exact(x):
        return T0 + C1 * (1.0 / r0 - 1.0 / x)
    return exact


# ==================== N-слойные многодоменные решения (MPINN) ====================

def _multilayer_exact(
    geom_type: str,
    bounds: tuple[float, ...] | list[float],
    lams: tuple[float, ...] | list[float],
    T0: float,
    outer_bc: str = "dirichlet",
    T1: float | None = None,
    q: float | None = None,
    h: float | None = None,
    T_inf: float | None = None,
    R_contacts: tuple[float, ...] | list[float] | None = None,
    center: tuple[float, ...] | None = None,
):
    """Универсальное аналитическое решение для N слоёв (стена, цилиндр, сфера)
    с произвольными ГУ на внешней границе и контактным сопротивлением на стыках.
    """
    n_layers = len(lams)
    if len(bounds) != n_layers + 1:
        raise ValueError(f"Ожидалось {n_layers + 1} границ для {n_layers} слоёв, получено {len(bounds)}")

    r_contacts = tuple(R_contacts) if R_contacts is not None else (0.0,) * (n_layers - 1)
    if len(r_contacts) != n_layers - 1:
        raise ValueError(f"Ожидалось {n_layers - 1} контактных сопротивлений, получено {len(r_contacts)}")

    def _layer_res(a, b, lam):
        if geom_type == "line":
            return (b - a) / lam
        if geom_type == "cylinder":
            return jnp.log(b / a) / lam
        if geom_type == "sphere":
            return (1.0 / a - 1.0 / b) / lam
        raise ValueError(f"Неизвестный тип геометрии: {geom_type!r}")

    def _geom_factor(r_out):
        if geom_type == "line":
            return 1.0
        if geom_type == "cylinder":
            return r_out
        if geom_type == "sphere":
            return r_out ** 2
        raise ValueError(f"Неизвестный тип геометрии: {geom_type!r}")

    layer_R = [_layer_res(bounds[i], bounds[i + 1], lams[i]) for i in range(n_layers)]
    R_total = sum(layer_R) + sum(r_contacts)
    r_out = bounds[-1]
    g_out = _geom_factor(r_out)

    if outer_bc == "dirichlet":
        if T1 is None:
            raise ValueError("Для outer_bc='dirichlet' необходимо указать T1.")
        Q = (T1 - T0) / R_total
    elif outer_bc == "neumann":
        if q is None:
            raise ValueError("Для outer_bc='neumann' необходимо указать q.")
        Q = -q * g_out
    elif outer_bc == "robin":
        if h is None or T_inf is None:
            raise ValueError("Для outer_bc='robin' необходимо указать h и T_inf.")
        Q = (T_inf - T0) / (R_total + 1.0 / (h * g_out))
    else:
        raise ValueError(f"Неизвестный outer_bc={outer_bc!r}. Доступны: 'dirichlet', 'neumann', 'robin'.")

    # Накопленное термическое сопротивление до левой границы каждого слоя (с учётом скачка на R_contact)
    cum_R = [0.0]
    for i in range(n_layers - 1):
        cum_R.append(cum_R[-1] + layer_R[i] + r_contacts[i])

    c_arr = jnp.asarray(center) if center is not None else None

    def exact(x):
        x_arr = jnp.asarray(x)
        if geom_type == "line" or x_arr.ndim == 1 or x_arr.shape[1] == 1:
            s = x_arr.ravel()
        else:
            diff = x_arr if c_arr is None else (x_arr - c_arr)
            s = jnp.linalg.norm(diff, axis=1)

        T_val = jnp.zeros_like(s)
        for i in range(n_layers):
            part_R = _layer_res(bounds[i], jnp.maximum(s, bounds[i]), lams[i])
            T_layer = T0 + Q * (cum_R[i] + part_R)
            if i == 0:
                T_val = T_layer
            else:
                T_val = jnp.where(s > bounds[i], T_layer, T_val)
        return T_val.reshape(-1, 1)

    return exact


def multilayer_line_exact(
    bounds: tuple[float, ...] | list[float],
    lams: tuple[float, ...] | list[float],
    T0: float,
    outer_bc: str = "dirichlet",
    T1: float | None = None,
    q: float | None = None,
    h: float | None = None,
    T_inf: float | None = None,
    R_contacts: tuple[float, ...] | list[float] | None = None,
):
    """Точное решение для многослойной плоской стенки (1D)."""
    return _multilayer_exact("line", bounds, lams, T0, outer_bc, T1, q, h, T_inf, R_contacts)


def multilayer_cylinder_exact(
    radii: tuple[float, ...] | list[float],
    lams: tuple[float, ...] | list[float],
    T0: float,
    outer_bc: str = "dirichlet",
    T1: float | None = None,
    q: float | None = None,
    h: float | None = None,
    T_inf: float | None = None,
    R_contacts: tuple[float, ...] | list[float] | None = None,
    center: tuple[float, ...] | None = None,
):
    """Точное решение для многослойного полого цилиндра (работает и для 1D r, и для 2D (x, y))."""
    return _multilayer_exact("cylinder", radii, lams, T0, outer_bc, T1, q, h, T_inf, R_contacts, center)


def multilayer_sphere_exact(
    radii: tuple[float, ...] | list[float],
    lams: tuple[float, ...] | list[float],
    T0: float,
    outer_bc: str = "dirichlet",
    T1: float | None = None,
    q: float | None = None,
    h: float | None = None,
    T_inf: float | None = None,
    R_contacts: tuple[float, ...] | list[float] | None = None,
    center: tuple[float, ...] | None = None,
):
    """Точное решение для многослойной полой сферы (работает и для 1D r, и для 3D (x, y, z))."""
    return _multilayer_exact("sphere", radii, lams, T0, outer_bc, T1, q, h, T_inf, R_contacts, center)
