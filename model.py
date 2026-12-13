#!/usr/bin/env python3
"""Kronig-Penney model for a 1D periodic rectangular potential.

The model follows the second-module assignment. It computes the discriminant
of the one-cell transfer matrix, finds allowed energy bands, and independently
checks the transfer matrix by RK4 integration of the dimensionless
Schrodinger equation over one unit cell.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

# SI constants (CODATA exact/standard values)
HBAR = 1.054_571_817e-34       # J s
M_E = 9.109_383_7015e-31       # kg
E_CHARGE = 1.602_176_634e-19  # J/eV
NM = 1e-9

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
DATA = OUT / "data"
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

@dataclass(frozen=True)
class Params:
    a_nm: float = 0.60
    c_nm: float = 1.00
    m_ratio: float = 1.0

    @property
    def b_nm(self) -> float:
        return self.c_nm - self.a_nm

    @property
    def fill(self) -> float:
        return self.a_nm / self.c_nm

    @property
    def gamma(self) -> float:
        # Dimensionless coefficient in d²psi/ds² = gamma (V-E) psi,
        # with s=x/c and V,E in eV.
        c = self.c_nm * NM
        return 2.0 * self.m_ratio * M_E * c*c * E_CHARGE / HBAR**2


def kp_discriminant(E_eV: np.ndarray | float, U_eV: float,
                    p: Params = Params()) -> np.ndarray:
    """Return F(E)=Tr(M_cell)/2 for a well (V=0, width a) + barrier (V=U, width b)."""
    E = np.asarray(E_eV, dtype=float)
    E = np.maximum(E, 0.0)
    if U_eV <= 1e-14:
        # Uniform zero potential: exact free-electron result.
        Q = np.sqrt(p.gamma * E)
        return np.cos(Q)

    f = p.fill
    # Dimensionless wave number in the well: q*c; in the barrier: p*c or kappa*c.
    q = np.sqrt(p.gamma * E)
    out = np.empty_like(E)
    tol = 1e-10 * max(1.0, U_eV)
    below = E < U_eV - tol
    above = E > U_eV + tol
    equal = ~(below | above)

    if np.any(below):
        kap = np.sqrt(p.gamma * (U_eV - E[below]))
        qa = q[below] * f
        kb = kap * (1.0 - f)
        # Stable form also includes the physical sign of the barrier contribution.
        if np.any(q[below] < 1e-14):
            qv = q[below]
            # The E -> 0 limit: cosh(kappa*b) + kappa*a/2*sinh(kappa*b).
            val = np.cosh(kb) + 0.5 * kap * f * np.sinh(kb)
            small = qv < 1e-14
            normal = ~small
            if np.any(normal):
                qn = qv[normal]
                kn = kap[normal]
                qan = qa[normal]
                kbn = kb[normal]
                val[normal] = (np.cos(qan) * np.cosh(kbn)
                               + 0.5 * (kn/qn - qn/kn)
                               * np.sin(qan) * np.sinh(kbn))
            out[below] = val
        else:
            out[below] = (np.cos(qa) * np.cosh(kb)
                          + 0.5 * (kap/q[below] - q[below]/kap)
                          * np.sin(qa) * np.sinh(kb))

    if np.any(above):
        pbar = np.sqrt(p.gamma * (E[above] - U_eV))
        qa = q[above] * f
        pb = pbar * (1.0 - f)
        out[above] = (np.cos(qa) * np.cos(pb)
                      - 0.5 * (q[above]/pbar + pbar/q[above])
                      * np.sin(qa) * np.sin(pb))

    if np.any(equal):
        # Continuous E -> U limit; the barrier wave number tends to zero.
        qa = q[equal] * f
        out[equal] = np.cos(qa) - 0.5 * q[equal] * (1.0 - f) * np.sin(qa)
    return out


def rk4_discriminant(E_values: np.ndarray, U_eV: float, p: Params = Params(),
                     steps_per_nm_of_period: int = 1200) -> np.ndarray:
    """Numerically integrate two fundamental solutions with RK4 in one cell.

    Dimensionless coordinate s=x/c, state Y=[psi, dpsi/ds]. The two columns
    start from the identity, so the final matrix is the monodromy matrix.
    Its half trace is the Floquet discriminant.
    """
    E = np.asarray(E_values, dtype=float)
    n = E.size
    Y = np.zeros((n, 2, 2), dtype=float)
    Y[:, 0, 0] = 1.0
    Y[:, 1, 1] = 1.0
    gamma = p.gamma

    def rhs(state: np.ndarray, V: float) -> np.ndarray:
        d = np.empty_like(state)
        d[:, 0, :] = state[:, 1, :]
        d[:, 1, :] = (gamma * (V - E))[:, None] * state[:, 0, :]
        return d

    segments = [(p.fill, 0.0), (1.0 - p.fill, U_eV)]
    for length, V in segments:
        if length <= 0:
            continue
        n_steps = max(1, int(round(steps_per_nm_of_period * length)))
        h = length / n_steps
        for _ in range(n_steps):
            k1 = rhs(Y, V)
            k2 = rhs(Y + 0.5*h*k1, V)
            k3 = rhs(Y + 0.5*h*k2, V)
            k4 = rhs(Y + h*k3, V)
            Y += (h/6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return 0.5 * (Y[:, 0, 0] + Y[:, 1, 1])


def find_bands(U_eV: float, p: Params = Params(), E_max: float = 10.0,
               grid_size: int = 200_001, refine_with_rk4: bool = False) -> list[tuple[float, float]]:
    """Find allowed intervals. Dense analytical scan locates brackets; optional RK4
    integration of the differential equation refines every band edge.
    """
    E = np.linspace(1e-8, E_max, grid_size)
    F = kp_discriminant(E, U_eV, p)
    allowed = np.abs(F) <= 1.0
    starts = np.flatnonzero(allowed & ~np.r_[False, allowed[:-1]])
    ends = np.flatnonzero(allowed & ~np.r_[allowed[1:], False])
    bands: list[tuple[float, float]] = []
    if refine_with_rk4:
        edge_fn = lambda x: float(abs(rk4_discriminant(np.array([x]), U_eV, p,
                                                       steps_per_nm_of_period=1800)[0]) - 1.0)
    else:
        edge_fn = lambda x: float(abs(kp_discriminant(x, U_eV, p)) - 1.0)
    for s, e in zip(starts, ends):
        lo = float(E[s])
        hi = float(E[e])
        if s > 0:
            lo = brentq(edge_fn, float(E[s-1]), float(E[s]), xtol=1e-13, rtol=1e-13)
        if e < len(E)-1:
            hi = brentq(edge_fn, float(E[e]), float(E[e+1]), xtol=1e-13, rtol=1e-13)
        bands.append((lo, hi))
    return bands


def isolated_well_levels(p: Params = Params(), n_max: int = 3) -> list[float]:
    """Infinite square well levels: E_n=n²*pi²*hbar²/(2 m a²)."""
    a = p.a_nm * NM
    m = p.m_ratio * M_E
    base = np.pi**2 * HBAR**2 / (2*m*a*a) / E_CHARGE
    return [base*n*n for n in range(1, n_max+1)]


def write_csv_and_json(params: Params) -> dict:
    cases = [0.0, 0.5, 2.0, 5.0, 10.0]
    result: dict = {
        "model": "Kronig-Penney finite rectangular barriers",
        "parameters": {
            "well_width_nm": params.a_nm,
            "period_nm": params.c_nm,
            "barrier_width_nm": params.b_nm,
            "well_fraction": params.fill,
            "electron_mass_ratio": params.m_ratio,
            "electron_mass_kg": params.m_ratio*M_E,
        },
        "cases": [],
        "isolated_well_levels_eV": isolated_well_levels(params, 3),
    }
    rows = []
    for U in cases:
        bs = [(0.0, 10.0)] if U == 0 else find_bands(U, params, 10.0, refine_with_rk4=True)
        item = {"barrier_height_eV": U, "bands_eV": [], "gaps_eV": [],
                "edge_refinement": "RK4 + bisection" if U != 0 else "free-electron analytical limit"}
        for i, (lo, hi) in enumerate(bs[:6]):
            item["bands_eV"].append({"index": i+1, "lower": lo, "upper": hi,
                                     "width": hi-lo, "center": 0.5*(lo+hi)})
            rows.append([U, i+1, lo, hi, hi-lo, 0.5*(lo+hi)])
        for i in range(len(bs[:6])-1):
            gap = bs[i+1][0] - bs[i][1]
            item["gaps_eV"].append({"after_band": i+1, "width": gap})
        result["cases"].append(item)
    with (DATA / "band_edges.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["U_eV", "band", "E_min_eV", "E_max_eV", "band_width_eV", "band_center_eV"])
        w.writerows(rows)
    (DATA / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def make_figures(params: Params, result: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcff",
        "axes.grid": True,
        "grid.alpha": 0.22,
        "svg.fonttype": "none",
    })
    U_show = 5.0
    # 1. Potential profile across three cells.
    # Explicit step vertices keep the vector SVG compact while preserving the
    # exact piecewise-constant profile (three unit cells are displayed).
    a, c = params.a_nm, params.c_nm
    x = np.array([-1.0*c, -1.0*c+a, -1.0*c+a, 0.0*c, 0.0*c,
                  0.0*c+a, 0.0*c+a, 1.0*c, 1.0*c,
                  1.0*c+a, 1.0*c+a, 2.0*c])
    V = np.array([0, 0, U_show, U_show, 0, 0, U_show, U_show, 0, 0, U_show, U_show], dtype=float)
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    ax.fill_between(x, 0, V, color="#f59e0b", alpha=.22)
    ax.plot(x, V, color="#c77900", lw=2.2)
    for n in range(-1, 3):
        ax.axvline(n*params.c_nm, color="#2563eb", alpha=.35, ls="--", lw=1)
        ax.axvline(n*params.c_nm+params.a_nm, color="#64748b", alpha=.35, ls=":", lw=1)
    ax.set(xlabel="x, нм", ylabel="V(x), эВ", title="Периодический потенциал: яма шириной a и барьер высотой U")
    ax.text(0.5*params.a_nm, U_show*0.08, "яма: V = 0", ha="center", va="bottom", color="#1d4ed8", weight="bold")
    ax.text(params.a_nm+0.5*params.b_nm, U_show*0.82, "барьер: V = U", ha="center", va="center", color="#92400e", weight="bold")
    ax.set_ylim(-.35, U_show*1.22)
    fig.tight_layout()
    fig.savefig(FIG / "potential.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG / "potential.svg", format="svg", bbox_inches="tight")
    plt.close(fig)

    # 2. Characteristic discriminant and allowed zones.
    E = np.linspace(0.001, 10, 5000)
    F = kp_discriminant(E, U_show, params)
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    ax.axhspan(-1, 1, color="#10b981", alpha=.12, label="разрешено: |F(E)| ≤ 1")
    ax.plot(E, F, color="#334155", lw=1.65, label="F(E) = Tr(M)/2")
    ax.axhline(1, color="#059669", ls="--", lw=1.2)
    ax.axhline(-1, color="#059669", ls="--", lw=1.2)
    ax.set_ylim(-3, 3)
    ax.set(xlabel="Энергия E, эВ", ylabel="F(E)", title="Как из условия |F(E)| ≤ 1 возникают разрешённые зоны")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG / "discriminant.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG / "discriminant.svg", format="svg", bbox_inches="tight")
    plt.close(fig)

    # 3. E(k) diagram for selected U. Sample separately inside each band so
    # that very narrow high-barrier bands remain visible as smooth curves.
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    colors = {0.0: "#64748b", 2.0: "#2563eb", 5.0: "#d97706", 10.0: "#059669"}
    for U in [0.0, 2.0, 5.0, 10.0]:
        bs = [(0.0, 10.0)] if U == 0 else find_bands(U, params, 10.0)
        for band_index, (lo, hi) in enumerate(bs):
            if hi - lo <= 0:
                continue
            Eline = np.linspace(max(lo, 1e-8), hi, 500)
            FF = kp_discriminant(Eline, U, params)
            kc = np.arccos(np.clip(FF, -1, 1)) / np.pi
            ax.plot(kc, Eline, color=colors[U], lw=1.65, alpha=.86,
                    label=f"U = {U:g} эВ" if band_index == 0 else None)
    ax.set(xlim=(0, 1), ylim=(0, 10), xlabel=r"Квазиимпульс: $kc/\pi$ (первая зона Бриллюэна)",
           ylabel="Энергия E, эВ", title="Зонная структура E(k) при разных высотах барьера")
    ax.legend(ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "bands_compare.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG / "bands_compare.svg", format="svg", bbox_inches="tight")
    plt.close(fig)

    # 4. Widths of first three bands versus barrier height.
    Us = np.linspace(0.15, 10, 45)
    widths = np.full((len(Us), 3), np.nan)
    centers = np.full((len(Us), 3), np.nan)
    for j, U in enumerate(Us):
        bs = find_bands(float(U), params, E_max=10.0, grid_size=100_001)
        for i, (lo, hi) in enumerate(bs[:3]):
            widths[j, i] = hi-lo
            centers[j, i] = 0.5*(hi+lo)
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    for i, col in enumerate(["#2563eb", "#d97706", "#059669"]):
        ax.plot(Us, widths[:, i], marker="o", ms=2.8, lw=1.8, color=col, label=f"зона {i+1}")
    ax.set(xlabel="Высота барьера U, эВ", ylabel="Ширина разрешённой зоны, эВ",
           title="При росте барьера разрешённые зоны сужаются")
    ax.legend()
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(FIG / "bandwidth_vs_U.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG / "bandwidth_vs_U.svg", format="svg", bbox_inches="tight")
    plt.close(fig)

    # 5. Free-particle / finite barrier / isolated-well comparison.
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    cases = [(0.0, 3.0, "#64748b"), (5.0, 2.0, "#d97706"), (10.0, 1.0, "#059669")]
    for U, yrow, col in cases:
        bs = [(0.0, 10.0)] if U == 0 else find_bands(U, params, 10.0)
        for lo, hi in bs[:5]:
            ax.plot([lo, hi], [yrow, yrow], color=col, lw=8, solid_capstyle="butt")
        ax.plot([], [], color=col, lw=6, label=f"U = {U:g} эВ")
    levels = isolated_well_levels(params, 3)
    for i, en in enumerate(levels):
        ax.plot([en, en], [-0.20, 0.20], color="#7c3aed", lw=3)
        ax.text(en, 0.24, f"E{i+1}∞", rotation=0, va="bottom", ha="center", color="#6d28d9", fontsize=9)
    ax.set(xlim=(0, 10), ylim=(-.45, 3.45), yticks=[0, 1, 2, 3],
           yticklabels=["U → ∞: уровни ямы", "U = 10 эВ", "U = 5 эВ", "U = 0: свободный"] ,
           xlabel="Энергия E, эВ", title="От свободного электрона к уровням изолированной ямы")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=.15)
    fig.tight_layout()
    fig.savefig(FIG / "limits.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG / "limits.svg", format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = Params()
    result = write_csv_and_json(p)

    # Numerical RK4 convergence/validation at a separate test set.
    Et = np.linspace(0.15, 9.8, 151)
    Utest = 5.0
    exact = kp_discriminant(Et, Utest, p)
    check = rk4_discriminant(Et, Utest, p, steps_per_nm_of_period=1800)
    abs_err = np.abs(check-exact)
    rel_scale = np.maximum(1.0, np.abs(exact))
    validation = {
        "test_U_eV": Utest,
        "energies_count": len(Et),
        "steps_per_unit_cell_approximately": 1800,
        "max_absolute_error_in_half_trace": float(abs_err.max()),
        "max_scaled_error": float((abs_err/rel_scale).max()),
        "mean_absolute_error": float(abs_err.mean()),
    }
    result["rk4_validation"] = validation
    (DATA / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    make_figures(p, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("RK4 validation:", json.dumps(validation, ensure_ascii=False))

if __name__ == "__main__":
    main()
