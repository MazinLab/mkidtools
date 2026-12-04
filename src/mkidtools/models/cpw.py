"""Coplanar-waveguide (CPW) line parameters for zero-thickness superconducting films.

Closed-form conformal-mapping results for the capacitance and geometric inductance per unit length,
and a numerical cross-section solver for the inductance of coplanar thin-film strips with kinetic
inductance (the Pearl-film model, valid for any Pearl length).

These functions give the characteristic impedance of a feedline (needed for the coupling quality
factor), quick estimates of the kinetic-inductance fraction of a CPW resonator, and analytic test
oracles for the two-dimensional solver in :mod:`mkidtools.em`.

Geometry and conventions
------------------------
The centre strip has width ``w`` (half-width ``a = w/2``), the slots have width ``s`` (outer slot
edge at ``b = a + s``), and the ground planes have width ``g`` (outer edge at ``c = b + g``;
``g = None`` means infinite ground planes). All films have zero thickness and sit on the interface
between vacuum (above) and the substrate (below). The substrate is semi-infinite, or has thickness
``h`` with nothing below it, or has thickness ``h`` on a metal backplane (conductor-backed CPW).

A thin film with London depth λ and thickness ``d ≪ λ`` has sheet kinetic inductance
``L_s = μ0 λ²/d`` and Pearl length ``Λ = 2λ²/d = 2 L_s/μ0``.

References
----------
- G. Ghione and C. Naldi, Electron. Lett. 20, 179 (1984): finite-ground CPW modulus.
- R. N. Simons, *Coplanar Waveguide Circuits, Components, and Systems* (Wiley, 2001), Ch. 2:
  partial-capacitance formulas for finite and conductor-backed substrates.
- J. Pearl, Appl. Phys. Lett. 5, 65 (1964): thin-film screening length Λ = 2λ²/d.
- J. R. Clem, J. Appl. Phys. 113, 013910 (2013), arXiv:1210.5929: inductances of a thin-film
  superconducting CPW.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.constants as _const
import scipy.special as _sp
from numpy.typing import NDArray

__all__ = [
    "LineInductance",
    "cpw_capacitance_per_length",
    "cpw_geometric_inductance_per_length",
    "cpw_inductance_per_length",
    "cpw_modulus",
    "elliptic_ratio",
    "line_impedance",
    "phase_velocity",
    "quarter_wave_frequency",
    "thin_film_line_inductance",
    "uniaxial_substrate",
]

MU0: float = _const.mu_0
EPS0: float = _const.epsilon_0

_SUBSTRATE_KINDS = ("semi-infinite", "finite", "backed")


def elliptic_ratio(k: float, kp: float | None = None) -> float:
    """Ratio K(k)/K(k') of complete elliptic integrals of the first kind.

    Parameters
    ----------
    k : float
        Modulus, 0 < k < 1 (dimensionless).
    kp : float, optional
        Complementary modulus √(1 − k²). Pass it when it is known more accurately than
        ``sqrt(1 - k**2)`` (k close to 1).

    Returns
    -------
    float
        K(k)/K(k').

    Notes
    -----
    Uses ``scipy.special.ellipkm1`` so that both small k and k close to 1 keep full precision
    (SciPy's ``ellipk`` takes the parameter m = k²).
    """
    k = float(k)
    if not 0.0 < k < 1.0:
        raise ValueError(f"modulus must be in (0, 1), got {k}")
    kp2 = (1.0 - k) * (1.0 + k) if kp is None else float(kp) ** 2
    return float(_sp.ellipkm1(kp2) / _sp.ellipkm1(k * k))


def _map(x: float, kind: str, h: float | None) -> float:
    if kind == "semi-infinite":
        return x
    if kind == "finite":
        return float(np.sinh(np.pi * x / (2.0 * h)))
    return float(np.tanh(np.pi * x / (2.0 * h)))


def cpw_modulus(
    w: float,
    s: float,
    ground_width: float | None = None,
    *,
    substrate: str = "semi-infinite",
    thickness: float | None = None,
) -> tuple[float, float]:
    """Conformal-mapping modulus k (and k') of a zero-thickness CPW.

    Parameters
    ----------
    w : float
        Centre-strip width [m].
    s : float
        Slot width [m].
    ground_width : float, optional
        Width of each ground plane [m]. ``None`` means infinite ground planes.
    substrate : {"semi-infinite", "finite", "backed"}
        Which mapping to apply: the plain modulus, the ``sinh`` mapping of a substrate of finite
        thickness with nothing below it, or the ``tanh`` mapping of a conductor-backed substrate.
    thickness : float, optional
        Substrate thickness ``h`` [m]; required unless ``substrate="semi-infinite"``.

    Returns
    -------
    k, kp : float
        Modulus and complementary modulus √(1 − k²).

    Notes
    -----
    With f(x) = x, sinh(πx/2h) or tanh(πx/2h) and a = w/2, b = a + s, c = b + g,

        k = f(a)/f(b) · √[(1 − f(b)²/f(c)²)/(1 − f(a)²/f(c)²)],

    which reduces to k = a/b for a semi-infinite substrate with infinite ground planes
    (Ghione & Naldi 1984; Simons 2001, Ch. 2).
    """
    if substrate not in _SUBSTRATE_KINDS:
        raise ValueError(f"substrate must be one of {_SUBSTRATE_KINDS}, got {substrate!r}")
    if substrate != "semi-infinite" and (thickness is None or thickness <= 0):
        raise ValueError("a positive substrate thickness is required for this substrate kind")
    if w <= 0 or s <= 0:
        raise ValueError("w and s must be positive")
    a, b = 0.5 * w, 0.5 * w + s
    fa, fb = _map(a, substrate, thickness), _map(b, substrate, thickness)
    k = fa / fb
    if ground_width is not None:
        if ground_width <= 0:
            raise ValueError("ground_width must be positive")
        fc = _map(b + ground_width, substrate, thickness)
        k *= np.sqrt((1.0 - (fb / fc) ** 2) / (1.0 - (fa / fc) ** 2))
    k = float(k)
    return k, float(np.sqrt((1.0 - k) * (1.0 + k)))


def cpw_capacitance_per_length(
    w: float,
    s: float,
    eps_r: float,
    *,
    ground_width: float | None = None,
    substrate: str = "semi-infinite",
    thickness: float | None = None,
) -> float:
    """Capacitance per unit length C′ of a zero-thickness CPW.

    Parameters
    ----------
    w : float
        Centre-strip width [m].
    s : float
        Slot width [m].
    eps_r : float
        Relative permittivity of the substrate. For a uniaxial substrate use
        :func:`uniaxial_substrate` first.
    ground_width : float, optional
        Width of each ground plane [m]; ``None`` for infinite ground planes.
    substrate : {"semi-infinite", "finite", "backed"}
        Semi-infinite substrate, substrate of thickness ``thickness`` with vacuum below, or
        substrate of thickness ``thickness`` on a metal backplane.
    thickness : float, optional
        Substrate thickness [m].

    Returns
    -------
    float
        C′ [F/m].

    Notes
    -----
    Partial-capacitance method (Simons 2001, Ch. 2), with k₀ the vacuum modulus and k₁ the modulus
    of the chosen substrate mapping:

    - semi-infinite: ``C′ = 2ε₀(1 + ε_r) K(k₀)/K(k₀′)``, i.e. ε_eff = (1 + ε_r)/2 exactly;
    - finite: ``C′ = 4ε₀ K(k₀)/K(k₀′) + 2ε₀(ε_r − 1) K(k₁)/K(k₁′)``;
    - backed: ``C′ = 2ε₀ K(k₀)/K(k₀′) + 2ε₀ ε_r K(k₁)/K(k₁′)``.

    References
    ----------
    .. [1] R. N. Simons, Coplanar Waveguide Circuits, Components, and Systems (Wiley, 2001).
    .. [2] G. Ghione and C. Naldi, Electron. Lett. 20, 179 (1984).
    """
    k0, k0p = cpw_modulus(w, s, ground_width)
    r0 = elliptic_ratio(k0, k0p)
    if substrate == "semi-infinite":
        return 2.0 * EPS0 * (1.0 + eps_r) * r0
    k1, k1p = cpw_modulus(w, s, ground_width, substrate=substrate, thickness=thickness)
    r1 = elliptic_ratio(k1, k1p)
    if substrate == "finite":
        return 4.0 * EPS0 * r0 + 2.0 * EPS0 * (eps_r - 1.0) * r1
    return 2.0 * EPS0 * r0 + 2.0 * EPS0 * eps_r * r1


def cpw_geometric_inductance_per_length(
    w: float,
    s: float,
    *,
    ground_width: float | None = None,
    substrate: str = "semi-infinite",
    thickness: float | None = None,
) -> float:
    """Geometric (magnetic) inductance per unit length of a zero-thickness CPW.

    Parameters
    ----------
    w, s : float
        Centre-strip and slot widths [m].
    ground_width : float, optional
        Width of each ground plane [m]; ``None`` for infinite ground planes.
    substrate : {"semi-infinite", "finite", "backed"}
        Only a backplane (``"backed"``) changes the inductance; it is accepted for the other
        kinds so that the call mirrors :func:`cpw_capacitance_per_length`.
    thickness : float, optional
        Substrate thickness [m] (distance to the backplane).

    Returns
    -------
    float
        L′_geo [H/m], for perfect screening (Pearl length → 0).

    Notes
    -----
    For a TEM line in a homogeneous medium ``L′ C′_vac = μ₀ε₀``, so ``L′ = μ₀ε₀/C′_vac`` with
    ``C′_vac`` the capacitance with ε_r = 1. Without a backplane this is
    ``μ₀ K(k₀′)/(4 K(k₀))`` (Clem 2013, Eq. 8).
    """
    kind = "backed" if substrate == "backed" else "semi-infinite"
    c_vac = cpw_capacitance_per_length(
        w, s, 1.0, ground_width=ground_width, substrate=kind, thickness=thickness
    )
    return MU0 * EPS0 / c_vac


@dataclass(frozen=True)
class LineInductance:
    """Inductance per unit length of coplanar thin-film strips (:func:`thin_film_line_inductance`).

    Attributes
    ----------
    total : float
        Total inductance per unit length L′ [H/m].
    kinetic : float
        Kinetic part ``∫ L_s K² dx / I²`` [H/m].
    geometric : float
        Magnetic part ``total − kinetic`` [H/m].
    x : ndarray
        Panel centres [m].
    width : ndarray
        Panel widths [m].
    K : ndarray
        Sheet current density on each panel for unit current in the signal conductors [A/m per A].
    conductor : ndarray of int
        Index of the conductor that owns each panel.
    """

    total: float
    kinetic: float
    geometric: float
    x: NDArray[np.float64]
    width: NDArray[np.float64]
    K: NDArray[np.float64]
    conductor: NDArray[np.int64]

    @property
    def kinetic_fraction(self) -> float:
        """Kinetic-inductance fraction ``kinetic/total`` (dimensionless)."""
        return self.kinetic / self.total


def _log_panel_integral(u: NDArray) -> NDArray:
    """Antiderivative of ln|u|: u ln|u| − u (zero at u = 0)."""
    au = np.abs(u)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(au > 0, u * np.log(np.where(au > 0, au, 1.0)) - u, 0.0)


def _graded_panels(x0: float, x1: float, h_min: float, h_max: float, ratio: float) -> NDArray:
    """Panel edges on [x0, x1]: geometric growth h_min·ratio^k from both ends, capped at h_max."""
    width = x1 - x0
    h_max = min(h_max, width / 4.0)
    h_min = min(h_min, h_max)
    steps = [h_min]
    while steps[-1] * ratio < h_max and 2.0 * (sum(steps) + steps[-1] * ratio) < width:
        steps.append(steps[-1] * ratio)
    ramp = np.cumsum(steps)
    middle = width - 2.0 * ramp[-1]
    n_mid = max(1, int(np.ceil(middle / h_max)))
    inner = ramp[-1] + middle * np.arange(1, n_mid) / n_mid
    edges = np.concatenate([[0.0], ramp, inner, width - ramp[::-1], [width]])
    return x0 + np.unique(edges)


def thin_film_line_inductance(
    conductors: list[tuple[float, float, int]],
    L_s: float | list[float],
    *,
    resolution: float = 1.0,
) -> LineInductance:
    """Inductance per unit length of parallel coplanar thin-film strips (Pearl-film model).

    The strips run along z and lie in the plane y = 0. Signal strips (group +1) carry a total
    current I and return strips (group −1) carry −I; the strips of one group are connected at the
    ends, so they share a voltage and split the current between them self-consistently.

    Parameters
    ----------
    conductors : list of (x0, x1, group)
        Edges of each strip [m] and its group (+1 signal, −1 return).
    L_s : float or list of float
        Sheet kinetic inductance [H per square], one value or one per strip. Zero is allowed
        (perfect screening).
    resolution : float, optional
        Mesh refinement factor; 2 roughly doubles the number of panels. The default gives a
        relative accuracy of about 1e-4 in the total and 1e-3 in the kinetic inductance.

    Returns
    -------
    LineInductance
        Total, kinetic and geometric inductance per length, and the current distribution.

    Notes
    -----
    Solves, for the sheet current K(x) on all strips,

        L_s K(x) + A_z(x) = V_group,    A_z(x) = −(μ₀/2π) ∫ ln|x − x′| K(x′) dx′,

    with ∫K dx = ±I on each group (Clem 2013, Eqs. 28–29, 36). Because the net current is zero, the
    arbitrary length scale inside the logarithm drops out. K is piecewise constant on panels, and
    the equation is collocated at panel centres with the exact panel integral of the logarithm.
    Near every edge the panels grow geometrically from a twentieth of the Pearl length
    Λ = 2L_s/μ₀ (or of the narrowest strip, whichever is smaller; 10⁻⁵ of it when some L_s is
    zero), which resolves the edge singularity at a cost that grows only logarithmically as
    Λ → 0 and does not depend on the ground-plane width. The total inductance
    per length is ``V₊ − V₋`` at unit current, and the kinetic part is ``∫ L_s K² dx``.

    References
    ----------
    .. [1] J. R. Clem, J. Appl. Phys. 113, 013910 (2013).
    .. [2] J. Pearl, Appl. Phys. Lett. 5, 65 (1964).
    """
    if not conductors:
        raise ValueError("at least one signal and one return conductor are required")
    groups = np.array([int(c[2]) for c in conductors])
    if not (np.any(groups == 1) and np.any(groups == -1)) or np.any(np.abs(groups) != 1):
        raise ValueError("groups must be +1 or -1, with at least one of each")
    ls = np.broadcast_to(np.asarray(L_s, dtype=float), (len(conductors),))
    if np.any(ls < 0):
        raise ValueError("L_s must be non-negative")
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    widths = np.array([c[1] - c[0] for c in conductors], dtype=float)
    if np.any(widths <= 0):
        raise ValueError("each conductor needs x1 > x0")
    lam = 2.0 * ls / MU0
    # Grade every edge down to a twentieth of the smallest Pearl length, and much deeper where
    # some strip screens perfectly (Λ = 0), whose current has an unregularised 1/√u edge.
    scale = widths.min() * (1e-5 if np.any(lam == 0) else 1.0)
    if np.any(lam > 0):
        scale = min(scale, lam[lam > 0].min())
    h_min = scale / (20.0 * resolution)
    ratio = 1.0 + 0.15 / resolution
    lo, hi, owner = [], [], []
    for j, (x0, x1, _) in enumerate(conductors):
        e = _graded_panels(float(x0), float(x1), h_min, widths[j] / (40.0 * resolution), ratio)
        lo.append(e[:-1])
        hi.append(e[1:])
        owner.append(np.full(e.size - 1, j))
    lo = np.concatenate(lo)
    hi = np.concatenate(hi)
    owner = np.concatenate(owner)
    xc = 0.5 * (lo + hi)
    width = hi - lo
    n = xc.size

    G = -(MU0 / (2.0 * np.pi)) * (
        _log_panel_integral(hi[None, :] - xc[:, None])
        - _log_panel_integral(lo[None, :] - xc[:, None])
    )
    # unknowns: K (n), V_plus, V_minus
    A = np.zeros((n + 2, n + 2))
    A[:n, :n] = G + np.diag(ls[owner])
    sign = groups[owner]
    A[np.arange(n), n + (sign < 0)] = -1.0
    A[n, :n] = np.where(sign > 0, width, 0.0)
    A[n + 1, :n] = np.where(sign < 0, width, 0.0)
    rhs = np.zeros(n + 2)
    rhs[n] = 1.0
    rhs[n + 1] = -1.0
    sol = np.linalg.solve(A, rhs)
    K = sol[:n]
    total = float(sol[n] - sol[n + 1])
    kinetic = float(np.sum(ls[owner] * K**2 * width))
    return LineInductance(
        total=total,
        kinetic=kinetic,
        geometric=total - kinetic,
        x=xc,
        width=width,
        K=K,
        conductor=owner.astype(np.int64),
    )


def cpw_inductance_per_length(
    w: float,
    s: float,
    L_s: float,
    *,
    ground_width: float | None = None,
    L_s_ground: float | None = None,
    resolution: float = 1.0,
) -> LineInductance:
    """Total, kinetic and geometric inductance per length of a thin-film CPW.

    Parameters
    ----------
    w, s : float
        Centre-strip and slot widths [m].
    L_s : float
        Sheet kinetic inductance of the centre strip [H per square].
    ground_width : float, optional
        Width of each ground plane [m]. ``None`` uses ``50 (w + 2s)``; the geometric inductance
        is then within about 1e-3 of the infinite-ground value (the finite-ground correction
        falls as (b/c)²).
    L_s_ground : float, optional
        Sheet kinetic inductance of the ground planes [H per square]; defaults to ``L_s``.
    resolution : float, optional
        Mesh refinement factor, see :func:`thin_film_line_inductance`.

    Returns
    -------
    LineInductance
        See :func:`thin_film_line_inductance`.

    Notes
    -----
    Exact within the zero-thickness London (Pearl-film) model for any Pearl length Λ = 2L_s/μ₀.
    For Λ → 0 the total tends to :func:`cpw_geometric_inductance_per_length`, and the kinetic part
    grows as L_s [b/(4aK(k)²(b − a))] ln(a/Λ) + O(L_s), the coefficient coming from the
    1/√distance edge singularities of the Meissner current (Clem 2013, Eqs. 3–5); k = a/b.
    Clem's closed form for the constant term (his Eqs. 47–48) uses a trial current and reads
    7–17 % below this solver for 10⁻³ < Λ/a < 0.2 at k ≈ 0.45, so it is not provided here.
    For Λ much larger than every width the current is uniform in each strip and
    L′_k → L_s/w + L_s/(2g).
    """
    g = 50.0 * (w + 2.0 * s) if ground_width is None else ground_width
    a, b = 0.5 * w, 0.5 * w + s
    lg = L_s if L_s_ground is None else L_s_ground
    return thin_film_line_inductance(
        [(-b - g, -b, -1), (-a, a, 1), (b, b + g, -1)],
        [lg, L_s, lg],
        resolution=resolution,
    )


def uniaxial_substrate(
    eps_inplane: float, eps_normal: float, thickness: float | None = None
) -> tuple[float, float | None]:
    """Equivalent isotropic permittivity and thickness of a uniaxial substrate.

    Parameters
    ----------
    eps_inplane : float
        Relative permittivity in the plane of the films (ε⊥ for c-axis-normal sapphire, 9.3).
    eps_normal : float
        Relative permittivity along the surface normal (ε∥ for c-axis-normal sapphire, 11.5).
    thickness : float, optional
        Physical substrate thickness [m].

    Returns
    -------
    eps_eq : float
        ``√(ε_inplane ε_normal)``.
    thickness_eq : float or None
        ``thickness·√(ε_inplane/ε_normal)`` [m], or ``None``.

    Notes
    -----
    Scaling the normal coordinate by √(ε_inplane/ε_normal) turns Laplace's equation in the
    substrate isotropic, and the normal displacement then has the effective permittivity
    √(ε_inplane ε_normal).
    """
    eps_eq = float(np.sqrt(eps_inplane * eps_normal))
    t_eq = None if thickness is None else float(thickness * np.sqrt(eps_inplane / eps_normal))
    return eps_eq, t_eq


def line_impedance(L_per_length: float, C_per_length: float) -> float:
    """Characteristic impedance √(L′/C′) [Ω] of a lossless TEM line (L′ in H/m, C′ in F/m)."""
    return float(np.sqrt(L_per_length / C_per_length))


def phase_velocity(L_per_length: float, C_per_length: float) -> float:
    """Phase velocity 1/√(L′C′) [m/s] of a lossless TEM line (L′ in H/m, C′ in F/m)."""
    return float(1.0 / np.sqrt(L_per_length * C_per_length))


def quarter_wave_frequency(length: float, L_per_length: float, C_per_length: float) -> float:
    """Fundamental frequency [Hz] of a quarter-wave line resonator of ``length`` [m].

    ``f = 1/(4 ℓ √(L′C′))``, ignoring the end corrections of the open and shorted ends.
    """
    return float(1.0 / (4.0 * length * np.sqrt(L_per_length * C_per_length)))
