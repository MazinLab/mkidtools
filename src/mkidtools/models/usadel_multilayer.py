"""Dirty-limit Usadel solver for a multilayer stack: the proximity effect through the thickness.

What this solves
----------------
A stack of layers ``i = 1..N`` (bottom to top), each uniform in its plane and of thickness
``d_i``, is described by a real pair-potential profile ``Delta(z)`` and the pair angle
``theta(z; E)`` of the dirty-limit (Usadel) Green's function, ``G = cos theta``,
``F = sin theta``, with ``z`` the coordinate through the thickness.  Everything is solved on
Chebyshev--Lobatto collocation nodes, one block per layer, with the boundary and interface
conditions as rows of the collocation matrix.

Equations (SI units throughout; energies in J)
----------------------------------------------
Real energy (retarded, ``E -> E + i eta``; Dynes ``Gamma_i`` enters as ``E -> E + i Gamma_i``)::

    (hbar D_i / 2) theta'' + i E sin theta + Delta(z) cos theta
        - (alpha_i + Gamma_dep,i) sin theta cos theta = 0

Matsubara (``E = i eps``, theta real, ``eps -> eps + Gamma_i``)::

    (hbar D_i / 2) theta'' - eps sin theta + Delta cos theta
        - (alpha_i + Gamma_dep,i) sin theta cos theta = 0

* ``D_i = 1 / (2 e^2 N0_i rho_i)`` with ``N0`` the **single-spin** density of states (the
  Einstein relation ``sigma = e^2 nu D`` with the two-spin ``nu = 2 N0``).
* ``Gamma_dep,i = hbar D_i Q^2 / 2`` is the depairing energy of a uniform in-plane
  supercurrent, ``Q`` the gauge-invariant gradient of the *pair-potential* phase
  (``Q = d phi/dx - 2 e A_x / hbar``), the same in every layer.
* Free surfaces: ``theta' = 0``.
* Kupriyanov--Lukichev interface between layer ``L`` (below) and ``R`` (above), specific
  boundary resistance ``R_B`` [Ohm m^2]::

      theta'_L / rho_L = theta'_R / rho_R                      (spectral-current conservation)
      R_B theta'_L / rho_L = sin(theta_R - theta_L)             (barrier)

  ``R_B = 0`` gives ``theta`` continuous, ``R_B = inf`` decouples the layers.

Gap equation (``eps_n = (2n+1) pi k_B T``, ``h_T = 2 pi k_B T``)
-----------------------------------------------------------------
Default (``gap_form="bcs"``): per-layer BCS coupling with a smooth Debye cutoff,
``eps_D,i = k_B Theta_D,i`` (the Debye energy ``hbar omega_D``, as in
:mod:`mkidtools.models.usadel`)::

    Delta_i(z) = lambda_i P_i(z),
    P_i(z)     = h_T sum_{n>=0} sin theta_n(z) - int_{eps_D,i}^inf sin theta(eps, z) d eps,
    1/lambda_i = ln(2 e^gamma eps_D,i / (pi k_B T_c,i))

(the two divergent pieces of ``P_i`` are taken as one limit).  For a uniform layer this is
*identical* to ``usadel.gap_self_consistent``, ``Delta ln(T/T_c) = h_T sum (s_n - Delta/eps_n)
- int_{eps_D}^inf (s - Delta/eps)``.  Option ``gap_form="cutoff_free"`` is the same
machinery with one common cutoff ``eps_c`` in place of every ``eps_D,i``: it is the
cutoff-free equation ``Delta ln(T/T_c) + h_T sum (Delta/eps_n - sin theta_n) = 0`` truncated
smoothly at ``eps_c``.  It converges as ``eps_c -> inf`` inside a layer but not at an interface
node (see ``docs/background/proximity-effect.md``).

The Matsubara sum is evaluated without truncation error: ``n_explicit`` terms exactly, the
rest as the integral from ``a = n_explicit h_T`` (Gauss--Legendre panels in ``ln eps``) plus the
Euler--Maclaurin midpoint corrections at ``a`` (``h^2/24 f'(a) - 7 h^4/5760 f'''(a) + ...``, the
derivatives from a finite-difference stencil on the explicit terms).  ``sin theta(i eps)`` is
analytic for ``Re eps > 0``, so this converges for any minigap.

Observables
-----------
* DOS ``N(E, z)/N0 = Re cos theta``; coherence factors ``n = cos theta``, ``p = -i sin theta``
  at ``E >= 0``; negative energies follow from ``theta(-E) = theta(E)^*``.
* Sheet supercurrent ``J = sum_i int dz j(z)`` with
  ``j(z) = (sigma_n(z) Q / e) h_T sum_{n>=0} sin^2 theta_n(z)``; the kinetic inductance per
  square is ``L_k = (hbar / 2e) / (dJ/dQ)``.  For a uniform BCS film this is
  ``hbar R_sq / (pi Delta tanh(Delta / 2 k_B T))``.

References
----------
Usadel, PRL 25, 507 (1970); Kupriyanov & Lukichev, Sov. Phys. JETP 67, 1163 (1988);
Belzig, Bruder & Schoen, PRB 54, 9443 (1996); Zhou et al., JLTP 110, 841 (1998);
Anthore, Pothier & Esteve, PRL 90, 127001 (2003); Zhao et al., SuST 31, 015007 (2018).
The methods are described in ``docs/background/proximity-effect.md``.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import time
import warnings
from collections.abc import Callable, Sequence

import numpy as np
import scipy.special
from numpy.typing import ArrayLike, NDArray
from scipy import constants as _const

from mkidtools.models.usadel import BCS_RATIO, K_B

HBAR: float = _const.hbar
E_CHARGE: float = _const.e
EV: float = _const.e
_EULER_GAMMA: float = float(np.euler_gamma)


def n0_from_ev_um3(n0: float) -> float:
    """Convert a density of states from [1/(eV um^3)] to SI [1/(J m^3)].

    Parameters
    ----------
    n0 : float
        Single-spin density of states at the Fermi level [1/(eV um^3)].

    Returns
    -------
    float
        The same quantity in [1/(J m^3)].
    """
    return float(n0) / (EV * 1e-18)


# ----------------------------------------------------------------------------------------
# Material description
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Layer:
    """One layer of the stack.

    Parameters
    ----------
    d : float
        Thickness [m].
    rho : float
        Normal-state resistivity [Ohm m].
    T_c : float
        Bare critical temperature of the material [K].  Zero for a normal metal.  This is the
        pair-breaking-free value: with ``alpha > 0`` the layer's own T_c is lower (see
        ``usadel.suppressed_tc``).
    Theta_D : float, optional
        Debye temperature [K]; sets the BCS cutoff ``k_B Theta_D``.  Default 252 K
        (hafnium's value).
    N0 : float, optional
        Single-spin density of states at the Fermi level [1/(J m^3)].  Give exactly one of
        ``N0`` and ``D``.  Use :func:`n0_from_ev_um3` to convert from [1/(eV um^3)].
    D : float, optional
        Diffusion constant [m^2/s], instead of ``N0``.
    alpha : float, optional
        Spin-flip pair-breaking rate [J] (``usadel.py`` convention).  Default 0.
    Gamma : float, optional
        Dynes broadening [J], entering as ``E -> E + i Gamma`` (``eps -> eps + Gamma`` on the
        Matsubara axis, i.e. also in the gap equation).  Default 0.
    name : str, optional
        Label.

    Notes
    -----
    ``N0`` enters only through ``D = 1/(2 e^2 N0 rho)``; the interface conditions need
    ``rho`` and the Usadel equation ``D``.
    """

    d: float
    rho: float
    T_c: float
    Theta_D: float = 252.0
    N0: float | None = None
    D: float | None = None
    alpha: float = 0.0
    Gamma: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        if (self.N0 is None) == (self.D is None):
            raise ValueError("give exactly one of N0 [1/(J m^3)] and D [m^2/s]")
        if not (self.d > 0 and self.rho > 0 and self.Theta_D > 0):
            raise ValueError("d, rho and Theta_D must be positive")
        if self.T_c < 0 or self.alpha < 0 or self.Gamma < 0:
            raise ValueError("T_c, alpha and Gamma must be non-negative")
        if self.N0 is not None and self.N0 < 1e40:
            warnings.warn(
                f"N0 = {self.N0:g} looks like [1/(eV um^3)]; N0 must be in [1/(J m^3)] "
                "(use n0_from_ev_um3)",
                stacklevel=2,
            )

    @property
    def diffusion(self) -> float:
        """Diffusion constant ``D`` [m^2/s]."""
        if self.D is not None:
            return float(self.D)
        return 1.0 / (2.0 * E_CHARGE**2 * self.N0 * self.rho)

    @property
    def n0(self) -> float:
        """Single-spin DOS [1/(J m^3)] (derived from ``D`` if that was given)."""
        if self.N0 is not None:
            return float(self.N0)
        return 1.0 / (2.0 * E_CHARGE**2 * self.D * self.rho)

    @property
    def sigma_n(self) -> float:
        """Normal-state conductivity [S/m]."""
        return 1.0 / self.rho

    @property
    def delta_bcs0(self) -> float:
        """Weak-coupling bulk gap ``1.764 k_B T_c`` [J] (scale only)."""
        return BCS_RATIO * K_B * self.T_c

    def coherence_length(self) -> float:
        """Dirty-limit length ``sqrt(hbar D / Delta_BCS0)`` [m] (inf for a normal metal)."""
        if self.T_c <= 0:
            return math.inf
        return math.sqrt(HBAR * self.diffusion / self.delta_bcs0)


@dataclasses.dataclass(frozen=True)
class Stack:
    """A one-dimensional stack of layers, bottom (``z = 0``) to top.

    Parameters
    ----------
    layers : sequence of Layer
        Bottom to top.
    R_B : sequence of float
        Specific boundary resistance of each interface [Ohm m^2], ``len(layers) - 1`` of them.
        ``0`` is fully transparent, ``numpy.inf`` decoupled.
    """

    layers: tuple[Layer, ...]
    R_B: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(self.layers))
        object.__setattr__(self, "R_B", tuple(float(r) for r in self.R_B))
        if len(self.layers) == 0:
            raise ValueError("a stack needs at least one layer")
        if len(self.R_B) != len(self.layers) - 1:
            raise ValueError("need one R_B per interface (len(layers) - 1)")
        if any(r < 0 for r in self.R_B):
            raise ValueError("R_B must be >= 0")

    @property
    def thickness(self) -> float:
        """Total thickness [m]."""
        return float(sum(layer.d for layer in self.layers))

    @property
    def interfaces(self) -> NDArray[np.float64]:
        """Interface positions [m]."""
        return np.cumsum([layer.d for layer in self.layers])[:-1]

    def replace_layer(self, i: int, **changes) -> Stack:
        """Copy with layer ``i`` modified (``dataclasses.replace`` keywords)."""
        layers = list(self.layers)
        layers[i] = dataclasses.replace(layers[i], **changes)
        return Stack(tuple(layers), self.R_B)

    def with_R_B(self, R_B: float | Sequence[float]) -> Stack:
        """Copy with new boundary resistances (a scalar applies to every interface)."""
        if np.isscalar(R_B):
            R_B = (float(R_B),) * (len(self.layers) - 1)
        return Stack(self.layers, tuple(R_B))


@dataclasses.dataclass(frozen=True)
class UsadelOptions:
    """Numerical controls.  Defaults are converged for a representative bilayer of two
    superconductors (see ``docs/background/proximity-effect.md``).

    Parameters
    ----------
    nodes : int or tuple of int
        Chebyshev--Lobatto nodes per layer (including both ends).  Default 40.
    n_explicit : int
        Matsubara terms summed explicitly; the rest is integral + Euler--Maclaurin.  Default 48.
    n_panels, panel_order : int
        Gauss--Legendre panels (equal width in ``ln eps``) and nodes per panel on each
        segment ``[n_explicit h_T, eps_cut]``.  Defaults 10 and 8.
    tail_order : int
        Gauss--Legendre nodes on ``[eps_cut,max, inf)`` (supercurrent only).  Default 10.
    em_stencil : int
        Explicit terms used for the Euler--Maclaurin end derivatives.  Default 14.
    gap_form : {"bcs", "cutoff_free"}
        Gap equation; see the module docstring.  Default "bcs".
    eps_c : float, optional
        Common cutoff [J] for ``gap_form="cutoff_free"``.  Default ``100 pi k_B Theta_D,max``.
    tol : float
        Newton step tolerance (relative).  Default 1e-13.
    max_iter : int
        Newton iteration cap.  Default 60.
    """

    nodes: int | tuple[int, ...] = 40
    n_explicit: int = 48
    n_panels: int = 10
    panel_order: int = 8
    tail_order: int = 10
    em_stencil: int = 14
    gap_form: str = "bcs"
    eps_c: float | None = None
    tol: float = 1e-13
    max_iter: int = 60

    def nodes_for(self, n_layers: int) -> tuple[int, ...]:
        """Nodes per layer as a tuple."""
        if isinstance(self.nodes, (int, np.integer)):
            return (int(self.nodes),) * n_layers
        if len(self.nodes) != n_layers:
            raise ValueError("options.nodes must have one entry per layer")
        return tuple(int(n) for n in self.nodes)


DEFAULT_OPTIONS = UsadelOptions()


# ----------------------------------------------------------------------------------------
# Chebyshev and quadrature utilities
# ----------------------------------------------------------------------------------------
@functools.cache
def _cheb(n_nodes: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Ascending Chebyshev--Lobatto nodes on [-1, 1] and the first-derivative matrix.

    ``x_j = -cos(pi j / N)``.  Off-diagonal differences use the trigonometric identity
    and the diagonal the negative-sum trick (Baltensperger & Trummer 2003).
    """
    N = n_nodes - 1
    j = np.arange(n_nodes)
    x = -np.cos(np.pi * j / N)
    c = np.ones(n_nodes)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** j
    jj, kk = np.meshgrid(j, j, indexing="ij")
    # x_j - x_k for x = -cos: = 2 sin(pi (j+k)/2N) sin(pi (j-k)/2N)
    dx = 2.0 * np.sin(np.pi * (jj + kk) / (2 * N)) * np.sin(np.pi * (jj - kk) / (2 * N))
    D = np.outer(c, 1.0 / c) / (dx + np.eye(n_nodes))
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -D.sum(axis=1))
    return x, D


@functools.cache
def _clencurt(n_nodes: int) -> NDArray[np.float64]:
    """Clenshaw--Curtis weights on [-1, 1] for the nodes of :func:`_cheb`."""
    N = n_nodes - 1
    theta = np.pi * np.arange(n_nodes) / N
    w = np.zeros(n_nodes)
    v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N**2 - 1)
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[1:-1]) / (4 * k * k - 1)
        v -= np.cos(N * theta[1:-1]) / (N**2 - 1)
    else:
        w[0] = w[N] = 1.0 / N**2
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[1:-1]) / (4 * k * k - 1)
    w[1:-1] = 2.0 * v / N
    return w


def _bary_eval(x_nodes: NDArray, values: NDArray, x: NDArray) -> NDArray:
    """Barycentric interpolation on Chebyshev--Lobatto nodes (``values`` along axis -1)."""
    n = x_nodes.size
    w = (-1.0) ** np.arange(n)
    w[0] *= 0.5
    w[-1] *= 0.5
    x = np.atleast_1d(np.asarray(x, dtype=float))
    diff = x[:, None] - x_nodes[None, :]
    exact = np.isclose(diff, 0.0, rtol=0.0, atol=1e-15)
    diff = np.where(exact, 1.0, diff)
    k = w / diff
    num = values @ k.T
    den = k.sum(axis=1)
    out = num / den
    hit_rows, hit_cols = np.nonzero(exact)
    if hit_rows.size:
        out[..., hit_rows] = values[..., hit_cols]
    return out


def _fornberg(z0: float, x: NDArray[np.float64], m: int) -> NDArray[np.float64]:
    """Finite-difference weights ``c[k, j]`` for the k-th derivative at ``z0`` (k <= m)."""
    n = x.size
    c = np.zeros((m + 1, n))
    c1, c4 = 1.0, x[0] - z0
    c[0, 0] = 1.0
    for i in range(1, n):
        mn = min(i, m)
        c2, c5, c4 = 1.0, c4, x[i] - z0
        for j in range(i):
            c3 = x[i] - x[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[k, i] = c1 * (k * c[k - 1, i - 1] - c5 * c[k, i - 1]) / c2
                c[0, i] = -c1 * c5 * c[0, i - 1] / c2
            for k in range(mn, 0, -1):
                c[k, j] = (c4 * c[k, j] - k * c[k - 1, j]) / c3
            c[0, j] = c4 * c[0, j] / c3
        c1 = c2
    return c


@functools.cache
def _gauss_legendre(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Gauss--Legendre nodes and weights on [-1, 1]."""
    return np.polynomial.legendre.leggauss(n)


# ----------------------------------------------------------------------------------------
# Discretised operator
# ----------------------------------------------------------------------------------------
class _System:
    """Collocation discretisation of a stack (or of a decoupled part of one).

    Rows: Usadel equation at interior nodes; boundary/interface conditions at the end nodes.
    The residual is ``Lmat @ theta`` + pointwise terms on interior rows + ``-kl_s *
    sin(theta[kl_r] - theta[kl_l])`` on Kupriyanov--Lukichev rows.  All energies are in units
    of ``E_ref`` (dimensionless).
    """

    def __init__(self, stack: Stack, nodes: tuple[int, ...]):
        self.stack = stack
        layers = stack.layers
        self.n_layers = len(layers)
        self.nodes = nodes
        self.E_ref = max([lay.delta_bcs0 for lay in layers] + [0.0]) or K_B * 1.0
        off = np.concatenate([[0], np.cumsum(nodes)])
        self.offsets = off
        Nz = int(off[-1])
        self.Nz = Nz
        self.layer = np.concatenate([np.full(n, i) for i, n in enumerate(nodes)])
        z0 = np.concatenate([[0.0], np.cumsum([lay.d for lay in layers])])
        self.z_interfaces = z0
        z = np.empty(Nz)
        wz = np.empty(Nz)
        self.x_layer = []
        L = np.zeros((Nz, Nz))
        for i, lay in enumerate(layers):
            x, D1 = _cheb(nodes[i])
            self.x_layer.append(x)
            sl = slice(off[i], off[i + 1])
            z[sl] = z0[i] + 0.5 * lay.d * (x + 1.0)
            wz[sl] = 0.5 * lay.d * _clencurt(nodes[i])
            coef = 0.5 * HBAR * lay.diffusion * (2.0 / lay.d) ** 2 / self.E_ref
            L[sl, sl] = coef * (D1 @ D1)
        self.z, self.wz = z, wz
        interior = np.ones(Nz, dtype=bool)
        kl_r, kl_l, kl_s = [], [], []
        # bottom free surface
        _, D1 = _cheb(nodes[0])
        r = 0
        interior[r] = False
        L[r, :] = 0.0
        L[r, off[0] : off[1]] = D1[0]
        # top free surface
        _, D1 = _cheb(nodes[-1])
        r = Nz - 1
        interior[r] = False
        L[r, :] = 0.0
        L[r, off[-2] : off[-1]] = D1[-1]
        for i, RB in enumerate(stack.R_B):
            lay_l, lay_r = layers[i], layers[i + 1]
            _, DL = _cheb(nodes[i])
            _, DR = _cheb(nodes[i + 1])
            jl, jr = off[i + 1] - 1, off[i + 1]
            sll = slice(off[i], off[i + 1])
            slr = slice(off[i + 1], off[i + 2])
            interior[jl] = interior[jr] = False
            L[jl, :] = 0.0
            L[jr, :] = 0.0
            sL = lay_l.sigma_n * 2.0 / lay_l.d
            sR = lay_r.sigma_n * 2.0 / lay_r.d
            if math.isinf(RB):
                L[jl, sll] = DL[-1]
                L[jr, slr] = DR[0]
                continue
            L[jl, sll] = sL * DL[-1] / (sL + sR)
            L[jl, slr] = -sR * DR[0] / (sL + sR)
            # Barrier row R_B sigma theta' = sin(theta_R - theta_L), written with the flux of
            # the side with the smaller sigma/d (the Chebyshev-scaled flux coefficient; equal
            # to the other flux by the flux row).  Using the larger side would make the two
            # rows nearly parallel when sigma_L/d_L >> sigma_R/d_R.
            if sL <= sR:
                g = RB * sL
                L[jr, sll] = g * DL[-1] / (1.0 + g)
            else:
                g = RB * sR
                L[jr, slr] = g * DR[0] / (1.0 + g)
            kl_r.append(jr)
            kl_l.append(jl)
            kl_s.append(1.0 / (1.0 + g))
        self.Lmat = L
        self.interior = interior
        self.ii = np.nonzero(interior)[0]
        self.bb = np.nonzero(~interior)[0]
        self.kl_r = np.array(kl_r, dtype=int)
        self.kl_l = np.array(kl_l, dtype=int)
        self.kl_s = np.array(kl_s, dtype=float)
        lay_arr = self.layer
        self.alpha_t = np.array([lay.alpha for lay in layers])[lay_arr] / self.E_ref
        self.gamma_t = np.array([lay.Gamma for lay in layers])[lay_arr] / self.E_ref
        self.Dc = np.array([lay.diffusion for lay in layers])[lay_arr]
        self.sigma = np.array([lay.sigma_n for lay in layers])[lay_arr]

    # -- decoupled parts ------------------------------------------------------------------
    def components(self) -> list[NDArray[np.int64]]:
        """Node index sets of the parts separated by ``R_B = inf`` interfaces."""
        parts, start = [], 0
        for i, RB in enumerate(self.stack.R_B):
            if math.isinf(RB):
                parts.append(np.arange(self.offsets[start], self.offsets[i + 1]))
                start = i + 1
        parts.append(np.arange(self.offsets[start], self.offsets[-1]))
        return parts

    def a_t(self, Q: float) -> NDArray[np.float64]:
        """Total pair breaking ``(alpha + hbar D Q^2/2)/E_ref`` per node."""
        return self.alpha_t + 0.5 * HBAR * self.Dc * Q * Q / self.E_ref

    # -- residual and Jacobian (theta form, batched over rows of theta) --------------------
    def residual(self, theta, kcoef, Delta_t, a_t, idx=None):
        """Collocation residual for ``theta`` of shape (F, n); ``kcoef`` (F, n) multiplies sin."""
        sub = _Sub.of(self, idx)
        s, c = np.sin(theta), np.cos(theta)
        R = theta @ sub.Lmat.T
        pw = kcoef * s + Delta_t * c - a_t * s * c
        R[:, sub.ii] += pw[:, sub.ii]
        if sub.kl_r.size:
            R[:, sub.kl_r] -= sub.kl_s * np.sin(theta[:, sub.kl_r] - theta[:, sub.kl_l])
        return R

    def jacobian(self, theta, kcoef, Delta_t, a_t, idx=None):
        """Batched Jacobian dR/dtheta, shape (F, n, n)."""
        sub = _Sub.of(self, idx)
        F, n = theta.shape
        J = np.empty((F, n, n), dtype=np.result_type(theta, kcoef, float))
        J[:] = sub.Lmat
        s, c = np.sin(theta), np.cos(theta)
        dpw = kcoef * c - Delta_t * s - a_t * np.cos(2.0 * theta)
        J[:, sub.ii, sub.ii] += dpw[:, sub.ii]
        if sub.kl_r.size:
            cd = sub.kl_s * np.cos(theta[:, sub.kl_r] - theta[:, sub.kl_l])
            J[:, sub.kl_r, sub.kl_r] -= cd
            J[:, sub.kl_r, sub.kl_l] += cd
        return J


class _Sub:
    """Row/column restriction of a :class:`_System` to one decoupled component."""

    __slots__ = ("Lmat", "ii", "kl_r", "kl_l", "kl_s", "n")

    @staticmethod
    def of(sys: _System, idx) -> _Sub:
        key = None if idx is None else (int(idx[0]), int(idx[-1]))
        cache = sys.__dict__.setdefault("_subs", {})
        if key in cache:
            return cache[key]
        sub = _Sub()
        if idx is None:
            sub.Lmat, sub.n = sys.Lmat, sys.Nz
            sub.ii = sys.ii
            sub.kl_r, sub.kl_l, sub.kl_s = sys.kl_r, sys.kl_l, sys.kl_s
        else:
            idx = np.asarray(idx)
            lo = idx[0]
            sub.n = idx.size
            sub.Lmat = sys.Lmat[np.ix_(idx, idx)]
            sub.ii = np.nonzero(sys.interior[idx])[0]
            keep = (sys.kl_r >= lo) & (sys.kl_r <= idx[-1])
            sub.kl_r = sys.kl_r[keep] - lo
            sub.kl_l = sys.kl_l[keep] - lo
            sub.kl_s = sys.kl_s[keep]
        cache[key] = sub
        return sub


@functools.lru_cache(maxsize=64)
def _system(stack: Stack, nodes: tuple[int, ...]) -> _System:
    _check_resolution(stack, nodes)
    return _System(stack, nodes)


def _check_resolution(stack: Stack, nodes: tuple[int, ...]) -> None:
    """Warn when a layer's fixed node count is too low for its thickness.

    Two length scales must be resolved in each layer: ``xi = (hbar D_i/Delta_max)^{1/2}``, with
    ``Delta_max`` the largest bare gap of the stack (compared with the node spacing
    ``pi d/2N`` in the middle of the layer), and the interface core ``(hbar D_i/2
    eps_D,i)^{1/2}`` of the Debye-cutoff boundary layer (compared with the first Chebyshev node,
    ``d (1 - cos(pi/N))/2`` from the interface).  Called once per (stack, nodes) through the
    cache of :func:`_system`; the node count itself never changes with parameters.
    """
    gap_max = max((lay.delta_bcs0 for lay in stack.layers), default=0.0)
    for i, (lay, n) in enumerate(zip(stack.layers, nodes, strict=True)):
        N = n - 1
        first = 0.5 * lay.d * (1.0 - math.cos(math.pi / N))
        core = math.sqrt(HBAR * lay.diffusion / (2.0 * K_B * lay.Theta_D))
        mid = 0.5 * math.pi * lay.d / N
        xi = math.sqrt(HBAR * lay.diffusion / gap_max) if gap_max > 0 else math.inf
        # a single uniform layer has a uniform solution: any node count is exact
        if len(stack.layers) > 1 and (first > core or mid > xi):
            warnings.warn(
                f"layer {i} ({lay.name or 'unnamed'}, d = {lay.d * 1e9:.4g} nm): {n} nodes may be "
                f"too few (first node {first * 1e9:.3g} nm vs interface core {core * 1e9:.3g} nm; "
                f"mid spacing {mid * 1e9:.3g} nm vs xi {xi * 1e9:.3g} nm); check with more nodes",
                RuntimeWarning,
                stacklevel=4,
            )


# ----------------------------------------------------------------------------------------
# Matsubara frequency set and gap-equation couplings
# ----------------------------------------------------------------------------------------
def _cutoffs(stack: Stack, opts: UsadelOptions) -> NDArray[np.float64]:
    """Gap-equation cutoff energy of each layer [J]."""
    if opts.gap_form == "bcs":
        return np.array([K_B * lay.Theta_D for lay in stack.layers])
    if opts.gap_form == "cutoff_free":
        eps_c = opts.eps_c
        if eps_c is None:
            eps_c = 100.0 * np.pi * K_B * max(lay.Theta_D for lay in stack.layers)
        return np.full(len(stack.layers), float(eps_c))
    raise ValueError(f"unknown gap_form {opts.gap_form!r}")


def _couplings(stack: Stack, opts: UsadelOptions) -> NDArray[np.float64]:
    """BCS couplings ``lambda_i = 1/ln(2 e^gamma eps_cut,i / (pi k_B T_c,i))`` (0 if T_c = 0)."""
    cuts = _cutoffs(stack, opts)
    lam = np.zeros(len(stack.layers))
    for i, lay in enumerate(stack.layers):
        if lay.T_c > 0:
            arg = 2.0 * np.exp(_EULER_GAMMA) * cuts[i] / (np.pi * K_B * lay.T_c)
            if arg <= 1.0:
                raise ValueError(f"layer {i}: cutoff below the gap scale")
            lam[i] = 1.0 / math.log(arg)
    return lam


@dataclasses.dataclass(frozen=True)
class MatsubaraSet:
    """Energies and weights that evaluate the Matsubara sums.

    Attributes
    ----------
    eps : ndarray (F,)
        Energies on the imaginary axis [J]: ``n_explicit`` Matsubara energies followed by
        quadrature nodes.
    w_gap : ndarray (n_layers, F)
        ``P_i = sum_f w_gap[i, f] sin theta_f`` [J] (smooth cutoff of layer i).
    w_current : ndarray (F,)
        ``h_T sum_{n>=0} f(eps_n) = sum_f w_current[f] f(eps_f)`` [J] for a convergent f.
    h : float
        ``2 pi k_B T`` [J].
    a : float
        Start of the integral part, ``n_explicit h`` [J].
    """

    eps: NDArray[np.float64]
    w_gap: NDArray[np.float64]
    w_current: NDArray[np.float64]
    h: float
    a: float


def matsubara_set(
    T: float, cuts: Sequence[float], opts: UsadelOptions = DEFAULT_OPTIONS
) -> MatsubaraSet:
    """Build the energies and weights of the Matsubara sums at temperature ``T``.

    Parameters
    ----------
    T : float
        Temperature [K].
    cuts : sequence of float
        Gap-equation cutoff of each layer [J].
    opts : UsadelOptions
        Quadrature controls.

    Returns
    -------
    MatsubaraSet

    Notes
    -----
    ``h sum_{n>=0} f(eps_n) = h sum_{n<n1} f(eps_n) + int_a^inf f + (h^2/24) f'(a)
    - (7 h^4/5760) f'''(a) + (31 h^6/967680) f^(5)(a)``, ``a = n1 h`` (midpoint
    Euler--Maclaurin; ``B_2k(1/2)/(2k)!``).  The derivatives at ``a`` come from a
    ``em_stencil``-point Fornberg stencil on the last explicit terms, so all of it is one weight
    vector.  The integral is split at every distinct cutoff, ``[a, cut]`` in ``ln eps`` with a
    *fixed* number of panels (so the rule is smooth in T; a segment with ``cut < a`` simply has
    negative weights), plus ``[cut_max, inf)`` mapped by ``t = cut_max/eps`` for the current.
    The truncation error is ``O((h/a)^8)`` for any minigap because ``f`` is analytic for
    ``Re eps > 0``.
    """
    if T <= 0:
        raise ValueError("T must be positive")
    h = 2.0 * np.pi * K_B * T
    n1 = opts.n_explicit
    m = min(opts.em_stencil, n1)
    eps_exp = h * (np.arange(n1) + 0.5)
    a = n1 * h
    base = np.full(n1, h)
    xs = (eps_exp[n1 - m :] - a) / h  # scaled stencil, all negative
    c = _fornberg(0.0, xs, 5)
    base[n1 - m :] += h * (c[1] / 24.0 - 7.0 * c[3] / 5760.0 + 31.0 * c[5] / 967680.0)
    cuts = np.asarray(cuts, dtype=float)
    ucuts = sorted(set(cuts.tolist()))
    xg, wg = _gauss_legendre(opts.panel_order)
    seg_eps, seg_w = [], []
    for cut in ucuts:
        edges = np.linspace(math.log(a), math.log(cut), opts.n_panels + 1)
        half = 0.5 * np.diff(edges)
        mid = 0.5 * (edges[1:] + edges[:-1])
        u = (mid[:, None] + half[:, None] * xg).ravel()
        e = np.exp(u)
        seg_eps.append(e)
        seg_w.append((half[:, None] * wg).ravel() * e)
    xt, wt = _gauss_legendre(opts.tail_order)
    t = 0.5 * (xt + 1.0)
    top = ucuts[-1]
    tail_eps = top / t
    tail_w = 0.5 * wt * top / t**2
    eps = np.concatenate([eps_exp] + seg_eps + [tail_eps])
    F = eps.size
    n_layers = cuts.size
    w_gap = np.zeros((n_layers, F))
    w_gap[:, :n1] = base
    w_cur = np.zeros(F)
    w_cur[:n1] = base
    pos = n1
    for k, cut in enumerate(ucuts):
        nk = seg_eps[k].size
        for i in range(n_layers):
            if cuts[i] == cut:
                w_gap[i, pos : pos + nk] = seg_w[k]
        if k == len(ucuts) - 1:
            w_cur[pos : pos + nk] = seg_w[k]
        pos += nk
    w_cur[pos:] = tail_w
    return MatsubaraSet(eps=eps, w_gap=w_gap, w_current=w_cur, h=h, a=a)


# ----------------------------------------------------------------------------------------
# Linearised problem: stack T_c
# ----------------------------------------------------------------------------------------
class _LinearKernel:
    """Eigen-decomposition of the linearised Matsubara operator (small theta).

    With the boundary rows eliminated, ``(K + eps) theta_I = Delta_I`` on interior nodes, where
    ``K = -(hbar D/2) d^2/dz^2 + alpha + Gamma_dep + Gamma`` with linearised boundary
    conditions, and ``theta_B = P theta_I`` on boundary nodes.  ``K = V diag(mu) V^-1`` turns
    every Matsubara sum with the smooth cutoff into a closed form,
    ``h sum_n 1/(eps_n + mu) - int_cut^inf d eps/(eps + mu) = ln((cut + mu)/h) - psi(1/2 + mu/h)``.
    """

    def __init__(self, sys: _System, Q: float):
        L = sys.Lmat.copy()
        a = sys.a_t(Q) + sys.gamma_t
        ii, bb = sys.ii, sys.bb
        L[ii, ii] -= a[ii]
        # linearised KL rows: -kl_s (theta_r - theta_l)
        if sys.kl_r.size:
            L[sys.kl_r, sys.kl_r] -= sys.kl_s
            L[sys.kl_r, sys.kl_l] += sys.kl_s
        P = -np.linalg.solve(L[np.ix_(bb, bb)], L[np.ix_(bb, ii)])
        K = -(L[np.ix_(ii, ii)] + L[np.ix_(ii, bb)] @ P)
        mu, V = np.linalg.eig(K)
        if np.max(np.abs(mu.imag)) < 1e-10 * np.max(np.abs(mu)):
            mu, V = mu.real, V.real
        self.mu = mu * sys.E_ref
        self.V = V
        self.Vinv = np.linalg.inv(V)
        self.P = P
        self.sys = sys
        self.layer_I = sys.layer[ii]
        self.layer_B = sys.layer[bb]

    def gap_matrix(self, T: float, cuts: NDArray, lam: NDArray) -> tuple[NDArray, NDArray]:
        """Linearised gap maps ``Delta_I -> lambda P`` on interior and boundary nodes."""
        h = 2.0 * np.pi * K_B * T
        mu = self.mu
        Cl = np.log((cuts[:, None] + mu[None, :]) / h) - scipy.special.psi(0.5 + mu / h)[None, :]
        CI = Cl[self.layer_I]
        CB = Cl[self.layer_B]
        MI = lam[self.layer_I][:, None] * ((self.V * CI) @ self.Vinv)
        MB = lam[self.layer_B][:, None] * (((self.P @ self.V) * CB) @ self.Vinv)
        return MI, MB

    def leading(self, T: float, cuts, lam) -> tuple[float, NDArray]:
        """Largest eigenvalue of the interior gap map and its eigenvector."""
        MI, _ = self.gap_matrix(T, cuts, lam)
        w, v = np.linalg.eig(MI)
        k = int(np.argmax(w.real))
        return float(w[k].real), np.real(v[:, k])


@functools.lru_cache(maxsize=256)
def _linear_kernel(stack: Stack, nodes: tuple[int, ...], Q: float) -> _LinearKernel:
    return _LinearKernel(_system(stack, nodes), Q)


def stack_tc(
    stack: Stack,
    Q: float = 0.0,
    *,
    options: UsadelOptions = DEFAULT_OPTIONS,
    return_mode: bool = False,
):
    """Critical temperature of the stack from the linearised gap equation.

    Parameters
    ----------
    stack : Stack
    Q : float, optional
        Pair-phase gradient [1/m] (depairing).  Default 0.
    options : UsadelOptions
        Discretisation and gap form.
    return_mode : bool, optional
        Also return the critical mode ``Delta(z)`` (interior + boundary nodes, max = 1).

    Returns
    -------
    T_c : float
        [K].  Zero if no layer has a positive coupling.
    mode : ndarray, optional
        Normalised gap profile at the transition (nodes of the default grid).

    Notes
    -----
    Near T_c, ``theta_n = (K + eps_n)^-1 Delta`` and the gap equation becomes the linear
    eigenproblem ``Delta = M(T) Delta`` with ``M = Lambda c(K; T)`` evaluated in closed form
    (:class:`_LinearKernel`).  The Matsubara sum is exact (no truncation, no quadrature), and
    ``T_c`` solves ``rho(M(T)) = 1`` (``brentq`` in ``ln T``).  The nonlinear solver is never
    bisected.
    """
    nodes = options.nodes_for(len(stack.layers))
    lam = _couplings(stack, options)
    if not np.any(lam > 0):
        return (0.0, None) if return_mode else 0.0
    cuts = _cutoffs(stack, options)
    ker = _linear_kernel(stack, nodes, float(Q))
    T_hi = max(lay.T_c for lay in stack.layers)

    def g(lnT: float) -> float:
        return ker.leading(math.exp(lnT), cuts, lam)[0] - 1.0

    import scipy.optimize

    if g(math.log(T_hi)) >= 0.0:
        Tc = T_hi
    else:
        lo = math.log(T_hi) - math.log(1e4)
        if g(lo) <= 0.0:
            warnings.warn(
                f"stack_tc: no transition above {T_hi * 1e-4:.3g} K "
                "(1e-4 of the largest bare T_c); returning 0",
                RuntimeWarning,
                stacklevel=2,
            )
            Tc = 0.0
        else:
            lnTc = scipy.optimize.brentq(g, lo, math.log(T_hi), xtol=1e-15, rtol=1e-15, maxiter=200)
            Tc = math.exp(lnTc)
    if not return_mode:
        return Tc
    if Tc <= 0:
        return Tc, None
    _, vI = ker.leading(Tc, cuts, lam)
    _, MB = ker.gap_matrix(Tc, cuts, lam)
    mode = np.empty(ker.sys.Nz)
    mode[ker.sys.ii] = vI
    mode[ker.sys.bb] = MB @ vI
    mode /= mode[np.argmax(np.abs(mode))]
    return Tc, mode


# ----------------------------------------------------------------------------------------
# Self-consistent gap
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass
class GapResult:
    """Self-consistent (or prescribed) gap and Matsubara pair angles of a stack.

    Attributes
    ----------
    stack : Stack
    T : float
        Temperature [K].
    Q : float
        Pair-phase gradient [1/m].
    z : ndarray (Nz,)
        Node positions [m]; interface nodes appear twice (one per side).
    layer : ndarray (Nz,) of int
        Layer index of each node.
    Delta : ndarray (Nz,)
        Pair potential [J] (layer-wise Chebyshev polynomial; see :meth:`Delta_at`).
    matsubara : MatsubaraSet
        Energies and weights of the Matsubara sums.
    theta : ndarray (F, Nz)
        Pair angle on the imaginary axis at ``matsubara.eps``.
    lam : ndarray (n_layers,)
        BCS couplings.
    T_c : float
        Stack critical temperature [K] (at this ``Q``).
    converged : bool
    iterations : int
    residual : float
        Final max residual (units of ``E_ref``).
    self_consistent : bool
        False for a prescribed (rigid) ``Delta`` (:func:`fixed_gap`).
    elapsed : float
        Wall time [s].
    precision : float
        Last relative Newton step (an estimate of the attained relative accuracy of ``Delta``;
        rounding-limited near ``T_c``).  NaN for a rigid gap.
    """

    stack: Stack
    T: float
    Q: float
    options: UsadelOptions
    z: NDArray[np.float64]
    layer: NDArray[np.int64]
    Delta: NDArray[np.float64]
    matsubara: MatsubaraSet
    theta: NDArray[np.float64]
    lam: NDArray[np.float64]
    T_c: float
    converged: bool
    iterations: int
    residual: float
    self_consistent: bool
    elapsed: float
    history: list = dataclasses.field(default_factory=list, repr=False)
    precision: float = float("nan")

    @property
    def sys(self) -> _System:
        return _system(self.stack, self.options.nodes_for(len(self.stack.layers)))

    def layer_nodes(self, i: int) -> slice:
        """Slice of the node arrays belonging to layer ``i``."""
        off = self.sys.offsets
        return slice(off[i], off[i + 1])

    def interpolate(self, values: NDArray, z: ArrayLike, side: str = "below") -> NDArray:
        """Evaluate a node field (last axis = nodes) at depths ``z`` [m] by layer polynomials.

        At an interface ``side`` picks the layer below or above.
        """
        sys = self.sys
        z = np.atleast_1d(np.asarray(z, dtype=float))
        edges = sys.z_interfaces
        if side == "below":
            li = np.clip(np.searchsorted(edges, z, side="left") - 1, 0, sys.n_layers - 1)
        else:
            li = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, sys.n_layers - 1)
        values = np.asarray(values)
        out = np.empty(values.shape[:-1] + (z.size,), dtype=values.dtype)
        for i in np.unique(li):
            sel = li == i
            lay = self.stack.layers[i]
            x = 2.0 * (z[sel] - edges[i]) / lay.d - 1.0
            out[..., sel] = _bary_eval(sys.x_layer[i], values[..., self.layer_nodes(i)], x)
        return out

    def Delta_at(self, z: ArrayLike, side: str = "below") -> NDArray[np.float64]:
        """Pair potential [J] at depths ``z`` [m]."""
        return self.interpolate(self.Delta, z, side)


def _bulk_gap_guess(lay: Layer, T: float) -> float:
    """Rough bulk BCS gap at T [J] for initial guesses."""
    if lay.T_c <= 0 or lay.T_c <= T:
        return 0.0
    return lay.delta_bcs0 * math.tanh(1.74 * math.sqrt(lay.T_c / T - 1.0))


_THETA_MAX = 0.5 * np.pi


def _project(theta: NDArray) -> NDArray:
    """Clip Matsubara pair angles into the physical box ``[0, pi/2]``.

    For real ``Delta >= 0`` and ``eps > 0`` the physical solution has ``0 <= theta <= pi/2``
    everywhere: it minimises the functional of :func:`free_energy`, and reflecting ``theta``
    into the box never raises ``-eps cos theta - Delta sin theta`` while leaving the gradient
    and pair-breaking terms unchanged.  Outside the box the equation has extra real roots once
    the local pair breaking ``alpha + hbar D Q^2/2`` exceeds the local ``Delta``.
    """
    return np.clip(theta, 0.0, _THETA_MAX)


def _theta_newton(sys, kcoef, Delta_t, a_t, theta, tol, max_iter):
    """Projected Newton for the Matsubara pair angles at fixed Delta (all energies batched).

    Full Newton steps, each projected into ``[0, pi/2]`` (:func:`_project`).  (A residual line
    search is deliberately absent: far from the root a Newton step often raises the residual
    before converging, and halving there stalls the iteration.)  Returns ``(theta,
    iterations, residual, converged)``.
    """
    theta = _project(theta)
    it = 0
    conv = False
    dprev = math.inf
    for it in range(1, max_iter + 1):  # noqa: B007 (``it`` is returned)
        R = sys.residual(theta, kcoef, Delta_t, a_t)
        J = sys.jacobian(theta, kcoef, Delta_t, a_t)
        try:
            d = np.linalg.solve(J, R[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        th_new = _project(theta - d)
        dn = float(np.max(np.abs(th_new - theta)))
        theta = th_new
        if _converged(dn, dprev, 1.0, tol):
            conv = True
            break
        dprev = dn
    R = sys.residual(theta, kcoef, Delta_t, a_t)
    return theta, it, float(np.max(np.abs(R))), conv


def _local_theta(kcoef: NDArray, Delta_t: NDArray, a_t: NDArray, n_bisect: int = 60) -> NDArray:
    """Pair angle of the local (gradient-free) equation, the start of the Matsubara Newton.

    Solves ``Delta cos theta + kcoef sin theta - a sin theta cos theta = 0`` (``kcoef = -(eps +
    Gamma) < 0``) for ``theta`` in ``[0, pi/2]`` by bisection at every node and energy: the
    left end has ``f = Delta >= 0`` and the right end ``f = kcoef < 0``.  Unlike
    ``arctan(Delta/eps)`` this includes the pair breaking ``a``, which matters once ``a`` exceeds
    ``Delta`` (gapless layers, strong depairing).
    """
    lo = np.zeros(np.broadcast(kcoef, Delta_t).shape)
    hi = np.full(lo.shape, _THETA_MAX)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        f = Delta_t * np.cos(mid) + kcoef * np.sin(mid) - a_t * np.sin(mid) * np.cos(mid)
        pos = f > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return 0.5 * (lo + hi)


def _check_branch(theta: NDArray, Delta: NDArray) -> None:
    """Raise if a solution left the physical branch (``theta`` in [0, pi/2], ``Delta >= 0``)."""
    if np.min(np.sin(theta)) < -1e-12 or np.min(np.cos(theta)) < -1e-12:
        raise RuntimeError("Matsubara pair angle outside [0, pi/2] (unphysical root)")
    if np.min(Delta) < 0.0:
        raise RuntimeError("negative pair potential (unphysical root)")


def _report_failure(on_fail: str, message: str) -> None:
    if on_fail == "raise":
        raise RuntimeError(message)
    if on_fail == "warn":
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    elif on_fail != "ignore":
        raise ValueError(f"on_fail must be 'raise', 'warn' or 'ignore', got {on_fail!r}")


def _gap_newton(sys, kcoef, a_t, lam_n, Wt, Delta_t, options, theta0=None):
    """Joint projected Newton on ``(theta_f, Delta)`` from the start ``Delta_t`` (and ``theta0``).

    Returns ``(Delta_t, theta, converged, iterations, merit, history, last_step)``.
    """
    if theta0 is None:
        theta = _local_theta(kcoef, Delta_t[None, :], a_t[None, :])
        theta = _theta_newton(sys, kcoef, Delta_t, a_t, theta, 1e-10, 30)[0]
    else:
        theta = _project(np.array(theta0, dtype=float))
    ii = sys.ii
    eye = np.eye(sys.Nz)
    hist = []
    conv = False
    it = 0
    absL = np.abs(sys.Lmat)

    def merit(theta, Delta_t):
        R = sys.residual(theta, kcoef, Delta_t, a_t)
        G = Delta_t - lam_n * np.einsum("fz,fz->z", Wt, np.sin(theta))
        return R, G, max(float(np.max(np.abs(R))), float(np.max(np.abs(G))))

    def noise_floor(theta, Delta_t):
        # rounding level of the residual: |L| |theta| + pointwise terms, times ~100 eps
        lev = np.abs(theta) @ absL.T + np.abs(kcoef) + np.max(np.abs(Delta_t)) + 1.0
        return 100.0 * np.finfo(float).eps * float(np.max(lev))

    R, G, m0 = merit(theta, Delta_t)
    size_prev = math.inf
    size = math.inf
    n_floor = 0
    for it in range(1, options.max_iter + 1):
        c = np.cos(theta)
        J = sys.jacobian(theta, kcoef, Delta_t, a_t)
        try:
            Jinv = np.linalg.inv(J)
        except np.linalg.LinAlgError:
            break
        av = np.einsum("fij,fj->fi", Jinv, R)
        Cf = np.zeros_like(theta)
        Cf[:, ii] = c[:, ii]
        B = Jinv * Cf[:, None, :]
        wc = Wt * c
        S = eye + lam_n[:, None] * np.einsum("fz,fzk->zk", wc, B)
        rhs = -G - lam_n * np.einsum("fz,fz->z", wc, av)
        try:
            dD = np.linalg.solve(S, rhs)
        except np.linalg.LinAlgError:
            break
        dth = -av - np.einsum("fzk,k->fz", B, dD)
        scale = max(float(np.max(np.abs(Delta_t))), 1e-12)
        floor = noise_floor(theta, Delta_t)
        step = 1.0
        for _ in range(30):
            # projected trial point: theta in [0, pi/2], Delta >= 0 ("Physical branch" in solve_gap)
            th_new = _project(theta + step * dth)
            D_new = np.maximum(Delta_t + step * dD, 0.0)
            R_new, G_new, m_new = merit(th_new, D_new)
            if m_new < m0 or m_new < 10.0 * floor:
                break
            step *= 0.5
        size = max(
            float(np.max(np.abs(th_new - theta))), float(np.max(np.abs(D_new - Delta_t))) / scale
        )
        theta, Delta_t, R, G, m0 = th_new, D_new, R_new, G_new, m_new
        hist.append((it, step, size, m0))
        at_floor = m0 < 10.0 * floor
        n_floor = n_floor + 1 if at_floor else 0
        if size < options.tol or (step == 1.0 and size < 1e3 * options.tol and at_floor):
            conv = True
            break
        # Rounding-limited stagnation: the residual has sat at its rounding
        # floor and the step no longer shrinks quadratically.  Near T_c the gap equation's
        # Jacobian has an eigenvalue ~ 1 - T/T_c, so the attainable relative accuracy of Delta
        # is ~ eps_res/((1 - T/T_c) Delta) ~ 1e-16 (1 - T/T_c)^{-3/2}: 1e-7 at 1e-6, 1e-2 at 1e-9
        # below T_c.  The last step is returned as the precision estimate.
        if n_floor >= 4 and size > 0.2 * size_prev:
            conv = True
            break
        size_prev = size
    return Delta_t, theta, conv, it, m0, hist, size


def free_energy(gap: GapResult) -> float:
    """Free energy per unit area of a gap solution relative to the normal state [J/m^2].

    Parameters
    ----------
    gap : GapResult

    Returns
    -------
    float
        ``Omega_s - Omega_n`` [J/m^2]; negative for a stable superconducting state.

    Notes
    -----
    The Usadel functional whose stationary points are the Matsubara equations, the gap
    equation (with the smooth Debye cutoff) and the Kupriyanov--Lukichev conditions::

        Omega = sum_i int_i dz N0 [Delta^2/lambda + 2 sum_f W_i,f F_f(z)]
                + sum_interfaces 2 sum_f w_f (hbar/4 e^2 R_B) (1 - cos(theta_R - theta_L)),
        F = (hbar D/4)(theta'^2 + Q^2 sin^2 theta) - (eps + Gamma)(cos theta - 1)
            - Delta sin theta - (alpha/4)(cos 2 theta - 1),

    with ``W_i,f`` the gap weights of layer ``i`` (``h sum_n - int_{eps_D,i}^inf``) and ``w_f``
    the plain Matsubara weights.  ``dOmega/dDelta = 0`` is the gap equation; ``dOmega/dtheta =
    0`` the Usadel equation, and the boundary terms give ``sigma_L theta'_L = sin(theta_R -
    theta_L)/R_B`` (``N0 D = sigma/2e^2``).  For a uniform BCS film at ``T -> 0`` it is the
    condensation energy ``-N0 Delta^2 d/2`` (single-spin ``N0``).  Used to choose between
    solutions from different starts (:func:`solve_gap`).
    """
    sys = gap.sys
    ms = gap.matsubara
    th = gap.theta
    Dz = gap.Delta
    layers = gap.stack.layers
    n0 = np.array([lay.n0 for lay in layers])[sys.layer]
    alpha = np.array([lay.alpha for lay in layers])[sys.layer]
    Gam = np.array([lay.Gamma for lay in layers])[sys.layer]
    thp = np.empty_like(th)
    off = sys.offsets
    for i, lay in enumerate(layers):
        _, D1 = _cheb(int(off[i + 1] - off[i]))
        sl = slice(off[i], off[i + 1])
        thp[:, sl] = th[:, sl] @ D1.T * (2.0 / lay.d)
    s = np.sin(th)
    eps = ms.eps[:, None] + Gam[None, :]
    # cos theta - 1 = -2 sin^2(theta/2) and cos 2 theta - 1 = -2 sin^2 theta, without the
    # cancellation that would cost ~1e-4 relative at the high-energy end (theta ~ Delta/eps)
    Fd = (
        0.25 * HBAR * sys.Dc * (thp**2 + gap.Q**2 * s**2)
        + 2.0 * eps * np.sin(0.5 * th) ** 2
        - Dz * s
        + 0.5 * alpha * s**2
    )
    W = ms.w_gap[sys.layer].T
    lam = gap.lam[sys.layer]
    cond = np.where(lam > 0, Dz**2 / np.where(lam > 0, lam, 1.0), 0.0)
    dens = n0 * (cond + 2.0 * np.einsum("fz,fz->z", W, Fd))
    omega = float(np.sum(sys.wz * dens))
    for i, RB in enumerate(gap.stack.R_B):
        if math.isinf(RB) or RB == 0.0:
            continue
        jl, jr = off[i + 1] - 1, off[i + 1]
        jump = 2.0 * np.sin(0.5 * (th[:, jr] - th[:, jl])) ** 2  # 1 - cos(theta_R - theta_L)
        omega += 2.0 * float(ms.w_current @ jump) * HBAR / (4.0 * E_CHARGE**2 * RB)
    return omega


def solve_gap(
    stack: Stack,
    T: float,
    Q: float = 0.0,
    *,
    options: UsadelOptions = DEFAULT_OPTIONS,
    Delta_init: NDArray | None = None,
    theta_init: NDArray | None = None,
    on_fail: str = "raise",
) -> GapResult:
    """Self-consistent pair potential ``Delta(z)`` of a stack at temperature ``T``.

    Parameters
    ----------
    stack : Stack
    T : float
        Temperature [K].  ``Delta(z, T)`` is solved afresh at every call (thermal
        quasiparticles suppress it self-consistently).
    Q : float, optional
        Pair-phase gradient [1/m] of a uniform in-plane supercurrent.  Default 0.
    options : UsadelOptions
    Delta_init : ndarray (Nz,), optional
        Starting profile [J], e.g. the solution at a nearby ``Q`` or ``T`` (continuation).
    theta_init : ndarray (F, Nz), optional
        Starting Matsubara angles (``GapResult.theta`` at the same ``T``), used with
        ``Delta_init``.  Default: the local (gradient-free) solution at ``Delta_init``.
    on_fail : {"raise", "warn", "ignore"}, optional
        What to do if Newton does not converge.  Default "raise".

    Returns
    -------
    GapResult

    Raises
    ------
    RuntimeError
        If Newton does not converge (``on_fail="raise"``), or a solution leaves the physical
        branch.

    Notes
    -----
    Joint Newton iteration on the Matsubara pair angles of every energy and on ``Delta``.
    Each step solves ``J_f dtheta_f + C_f dDelta = -R_f`` for all energies at once (batched
    inverse of the stacked Jacobians) and eliminates ``dtheta`` into the Schur complement
    ``[I + Lambda sum_f W_f cos theta_f J_f^-1 C_f] dDelta = -G - ...`` of the gap equation
    ``G = Delta - Lambda sum_f W_f sin theta_f``; the gap update at fixed theta is thus the
    closed form ``Delta = Lambda P`` and Newton converges quadratically, also near ``T_c``
    where a fixed-point iteration slows down.  A backtracking line search guards the first
    steps.

    *Physical branch*.  Every trial point is projected into ``theta in [0,
    pi/2]``, ``Delta >= 0`` (:func:`_project`); outside that box the Matsubara equation has
    spurious real roots once ``alpha + hbar D Q^2/2`` exceeds the local ``Delta``.  The result
    is checked to lie on the branch.

    *Starts.*  Above the stack ``T_c`` the zero solution is returned.  At ``Q > 0`` without
    ``Delta_init`` the solution is continued from ``Q = 0`` in ``u = Q^2`` (steps halved on
    failure).  Near ``T_c`` (``T > 0.8 T_c``) two starts are tried: the critical mode of
    :func:`stack_tc` with the BCS amplitude ``3.06 k_B T_c (1 - T/T_c)^{1/2}``, and the same
    raised to each layer's own bulk gap (a weakly coupled second superconductor); if they
    converge to different solutions the one with the lower :func:`free_energy`
    is kept and a warning is issued.  Otherwise the start is the bulk gaps.
    """
    g = _solve_gap_impl(stack, T, Q, options, Delta_init, continuation=True, theta_init=theta_init)
    if not g.converged:
        _report_failure(
            on_fail,
            f"solve_gap did not converge (T = {T} K, Q = {Q} 1/m, "
            f"{g.iterations} iterations, residual {g.residual:.2e})",
        )
    else:
        _check_branch(g.theta, g.Delta)
    return g


def _solve_gap_impl(
    stack: Stack,
    T: float,
    Q: float,
    options: UsadelOptions,
    Delta_init: NDArray | None,
    continuation: bool,
    theta_init: NDArray | None = None,
) -> GapResult:
    """:func:`solve_gap` without the failure policy (``continuation``: allow Q-continuation)."""
    t0 = time.perf_counter()
    nodes = options.nodes_for(len(stack.layers))
    sys = _system(stack, nodes)
    lam = _couplings(stack, options)
    cuts = _cutoffs(stack, options)
    ms = matsubara_set(T, cuts, options)
    Tc, mode = stack_tc(stack, Q, options=options, return_mode=True)
    eps_t = ms.eps / sys.E_ref
    kcoef = -(eps_t[:, None] + sys.gamma_t[None, :])
    a_t = sys.a_t(Q)
    lam_n = lam[sys.layer]
    Wt = (ms.w_gap[sys.layer].T) / sys.E_ref  # (F, Nz)
    F = eps_t.size

    def finish(Delta_t, theta, conv, it, res, hist, self_consistent=True):
        return GapResult(
            stack=stack,
            T=float(T),
            Q=float(Q),
            options=options,
            z=sys.z.copy(),
            layer=sys.layer.copy(),
            Delta=Delta_t * sys.E_ref,
            matsubara=ms,
            theta=theta,
            lam=lam,
            T_c=Tc,
            converged=conv,
            iterations=it,
            residual=res,
            self_consistent=self_consistent,
            elapsed=time.perf_counter() - t0,
            history=hist,
        )

    if Tc <= T:
        return finish(np.zeros(sys.Nz), np.zeros((F, sys.Nz)), True, 0, 0.0, [])

    def attempt(D0, th0=None):
        out = _gap_newton(sys, kcoef, a_t, lam_n, Wt, np.maximum(D0, 0.0), options, th0)
        g = finish(out[0], out[1], out[2], out[3], out[4], out[5])
        g.precision = float(out[6])
        return g

    if Delta_init is not None:
        th0 = (
            theta_init if (theta_init is not None and np.shape(theta_init) == (F, sys.Nz)) else None
        )
        g = attempt(np.asarray(Delta_init, dtype=float) / sys.E_ref, th0)
        if not g.converged and th0 is not None:
            g = attempt(np.asarray(Delta_init, dtype=float) / sys.E_ref)
        if not g.converged and Q > 0 and continuation:
            g = _continue_in_q(stack, T, Q, options)
    elif Q > 0 and continuation:
        g = _continue_in_q(stack, T, Q, options)
    else:
        bulk = np.array([_bulk_gap_guess(stack.layers[i], T) for i in sys.layer]) / sys.E_ref
        if 0.8 * Tc < T and mode is not None:
            amp = 3.06 * K_B * Tc * math.sqrt(1.0 - T / Tc) / sys.E_ref
            start_a = amp * mode
            g = attempt(start_a)
            start_b = np.maximum(start_a, bulk)
            if np.any(start_b > 2.0 * start_a + 1e-12):
                gb = attempt(start_b)
                g = _pick(g, gb)
        else:
            start = bulk
            if not np.any(start > 0) and mode is not None:
                start = 3.06 * K_B * Tc * math.sqrt(max(1.0 - T / Tc, 0.0)) / sys.E_ref * mode
            g = attempt(start)
    g.elapsed = time.perf_counter() - t0
    return g


def _pick(ga: GapResult, gb: GapResult) -> GapResult:
    """Of two solutions, the converged one; if both, the lower free energy (warn if distinct)."""
    if not gb.converged:
        return ga
    if not ga.converged:
        return gb
    scale = max(float(np.max(ga.Delta)), float(np.max(gb.Delta)), 1e-300)
    tol = max(1e-7, 10.0 * max(ga.precision, gb.precision))
    if float(np.max(np.abs(ga.Delta - gb.Delta))) <= tol * scale:
        return ga
    fa, fb = free_energy(ga), free_energy(gb)
    keep = ga if fa <= fb else gb
    warnings.warn(
        f"solve_gap: two starts converged to different solutions (max Delta "
        f"{np.max(ga.Delta):.4g} vs {np.max(gb.Delta):.4g} J); kept the lower free energy "
        f"({min(fa, fb):.4g} vs {max(fa, fb):.4g} J/m^2)",
        RuntimeWarning,
        stacklevel=3,
    )
    return keep


def _continue_in_q(
    stack: Stack, T: float, Q: float, options: UsadelOptions, max_halvings: int = 20
) -> GapResult:
    """Solve at ``Q`` by continuation from ``Q = 0`` in ``u = Q^2``.

    The step in ``u`` doubles after each success and halves after each failure; more than
    ``max_halvings`` consecutive failures return the failed result.
    """
    g = _solve_gap_impl(stack, T, 0.0, options, None, continuation=False)
    if not g.converged:
        return g
    u_target = Q * Q
    u_cur = 0.0
    du = u_target
    fails = 0
    while u_cur < u_target:
        u_try = min(u_cur + du, u_target)
        gt = _solve_gap_impl(
            stack, T, math.sqrt(u_try), options, g.Delta, continuation=False, theta_init=g.theta
        )
        if gt.converged:
            g, u_cur = gt, u_try
            du *= 2.0
            fails = 0
        else:
            fails += 1
            if fails > max_halvings:
                return gt
            du *= 0.5
    return g


def fixed_gap(
    stack: Stack,
    T: float,
    Delta: ArrayLike | Sequence[float] | Callable,
    Q: float = 0.0,
    *,
    options: UsadelOptions = DEFAULT_OPTIONS,
    on_fail: str = "raise",
) -> GapResult:
    """Matsubara pair angles for a *prescribed* (rigid) pair potential.

    Parameters
    ----------
    stack : Stack
    T : float
        Temperature [K].
    Delta : array (Nz,), sequence of per-layer constants, or callable z -> Delta [J]
        The rigid profile (``>= 0``).
    Q : float, optional
        Pair-phase gradient [1/m].
    options : UsadelOptions
    on_fail : {"raise", "warn", "ignore"}, optional
        Default "raise".

    Returns
    -------
    GapResult
        With ``self_consistent = False``; usable by :func:`solve_spectral` and
        :func:`supercurrent`.
    """
    t0 = time.perf_counter()
    nodes = options.nodes_for(len(stack.layers))
    sys = _system(stack, nodes)
    if callable(Delta):
        Dz = np.asarray(Delta(sys.z), dtype=float)
    else:
        Dz = np.asarray(Delta, dtype=float)
        if Dz.size == len(stack.layers):
            Dz = Dz[sys.layer]
    if np.min(Dz) < 0:
        raise ValueError("a prescribed Delta must be >= 0")
    lam = _couplings(stack, options)
    ms = matsubara_set(T, _cutoffs(stack, options), options)
    eps_t = ms.eps / sys.E_ref
    kcoef = -(eps_t[:, None] + sys.gamma_t[None, :])
    Delta_t = Dz / sys.E_ref
    a_t = sys.a_t(Q)
    theta = _local_theta(kcoef, Delta_t[None, :], a_t[None, :])
    theta, it, res, conv = _theta_newton(
        sys, kcoef, Delta_t, a_t, theta, options.tol, options.max_iter
    )
    if not conv:
        _report_failure(on_fail, f"fixed_gap did not converge (residual {res:.2e})")
    else:
        _check_branch(theta, Dz)
    return GapResult(
        stack=stack,
        T=float(T),
        Q=float(Q),
        options=options,
        z=sys.z.copy(),
        layer=sys.layer.copy(),
        Delta=Dz.copy(),
        matsubara=ms,
        theta=theta,
        lam=lam,
        T_c=float("nan"),
        converged=conv,
        iterations=it,
        residual=res,
        self_consistent=False,
        elapsed=time.perf_counter() - t0,
    )


def _require_converged(gap: GapResult) -> None:
    if not gap.converged:
        raise ValueError("the gap solution did not converge (solve_gap(..., on_fail='raise'))")


# ----------------------------------------------------------------------------------------
# Supercurrent
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class SupercurrentResult:
    """Supercurrent and superfluid stiffness through the thickness.

    Attributes
    ----------
    z : ndarray (Nz,)
        Node positions [m].
    j_over_Q : ndarray (Nz,)
        Local current density per unit pair-phase gradient, ``j(z)/Q`` [A/m^2 per 1/m = A/m].
    J_over_Q : float
        Sheet current per unit Q, ``J/Q`` [A].  At ``Q -> 0`` this is ``dJ/dQ``.
    J : float
        Sheet current [A/m] at the gap result's ``Q``.
    L_k : float
        ``(hbar/2e)/(J/Q)`` [H per square] -- the kinetic sheet inductance at Q -> 0.
    layer_fraction : ndarray (n_layers,)
        Fraction of the supercurrent carried by each layer.
    """

    z: NDArray[np.float64]
    j_over_Q: NDArray[np.float64]
    J_over_Q: float
    J: float
    L_k: float
    layer_fraction: NDArray[np.float64]


def supercurrent(gap: GapResult) -> SupercurrentResult:
    """Supercurrent density ``j(z)`` and sheet current ``J`` of a gap solution.

    Parameters
    ----------
    gap : GapResult
        From :func:`solve_gap` (at the wanted ``Q``) or :func:`fixed_gap`.

    Returns
    -------
    SupercurrentResult

    Notes
    -----
    ``j(z) = (sigma_n(z) Q / e) h_T sum_{n>=0} sin^2 theta_n(z)`` (``Q`` the pair-phase
    gradient).  The prefactor follows from ``J = (2e/hbar) dOmega/dQ`` with the Usadel
    functional whose stationarity gives the depairing term ``hbar D Q^2/2``
    (``docs/background/proximity-effect.md``,
    ``docs/derivations/usadel_multilayer_d3_supercurrent.py``).  For a uniform BCS film it gives
    ``L_k = hbar R_sq/(pi Delta tanh(Delta/2 k_B T))``.  The Matsubara sum converges as
    ``eps^-2`` and is evaluated to rounding by ``matsubara.w_current``.  ``J/Q`` at finite
    ``Q`` is the secant stiffness.  For the differential ``dJ/dQ`` use
    :func:`mkidtools.models.multilayer_kinetic_inductance.stiffness`, which computes it exactly
    from the same gap solution (no second solve or finite difference).
    """
    _require_converged(gap)
    sys = gap.sys
    s2 = np.sin(gap.theta) ** 2
    acc = gap.matsubara.w_current @ s2  # [J]
    j_over_Q = sys.sigma * acc / E_CHARGE
    J_over_Q = float(np.sum(sys.wz * j_over_Q))
    frac = np.array(
        [
            np.sum(sys.wz[gap.layer_nodes(i)] * j_over_Q[gap.layer_nodes(i)])
            for i in range(sys.n_layers)
        ]
    )
    frac = frac / J_over_Q if J_over_Q > 0 else np.full(sys.n_layers, np.nan)
    L_k = HBAR / (2.0 * E_CHARGE * J_over_Q) if J_over_Q > 0 else math.inf
    return SupercurrentResult(
        z=gap.z.copy(),
        j_over_Q=j_over_Q,
        J_over_Q=J_over_Q,
        J=J_over_Q * gap.Q,
        L_k=L_k,
        layer_fraction=frac,
    )


# ----------------------------------------------------------------------------------------
# Real energies: sub-gap branch, minigap fold, retarded continuation
# ----------------------------------------------------------------------------------------
# Below the minigap theta = pi/2 + i psi with psi real (Re cos theta = 0), and the Usadel
# equation becomes the real problem
#     (hbar D/2) psi'' + E cosh psi - Delta sinh psi + a sinh psi cosh psi = 0,
#     KL: g psi'_L = sinh(psi_R - psi_L).
# Its branch starting at psi = 0, E = 0 ends in a square-root fold at E = E_g.

_PSI_DEGENERATE = 15.0  # psi above which the edge is BCS-like (log divergence, no fold)


def _psi_res(sub, psi, Et, Dt, at):
    R = sub.Lmat @ psi
    ch, sh = np.cosh(psi), np.sinh(psi)
    pw = Et * ch - Dt * sh + at * sh * ch
    R[sub.ii] += pw[sub.ii]
    if sub.kl_r.size:
        R[sub.kl_r] -= sub.kl_s * np.sinh(psi[sub.kl_r] - psi[sub.kl_l])
    return R


def _psi_jac(sub, psi, Et, Dt, at):
    J = sub.Lmat.copy()
    ch, sh = np.cosh(psi), np.sinh(psi)
    dpw = Et * sh - Dt * ch + at * np.cosh(2.0 * psi)
    J[sub.ii, sub.ii] += dpw[sub.ii]
    if sub.kl_r.size:
        cd = sub.kl_s * np.cosh(psi[sub.kl_r] - psi[sub.kl_l])
        J[sub.kl_r, sub.kl_r] -= cd
        J[sub.kl_r, sub.kl_l] += cd
    return J


def _psi_dE(sub, psi):
    out = np.zeros(sub.n)
    out[sub.ii] = np.cosh(psi[sub.ii])
    return out


def _psi_hess_v(sub, psi, v, Et, Dt, at):
    """d(J v)/d psi (matrix) and d(J v)/dE (vector) for the fold system."""
    H = np.zeros((sub.n, sub.n))
    ch, sh = np.cosh(psi), np.sinh(psi)
    p2 = Et * ch - Dt * sh + 2.0 * at * np.sinh(2.0 * psi)
    H[sub.ii, sub.ii] = p2[sub.ii] * v[sub.ii]
    if sub.kl_r.size:
        t = sub.kl_s * np.sinh(psi[sub.kl_r] - psi[sub.kl_l]) * (v[sub.kl_r] - v[sub.kl_l])
        H[sub.kl_r, sub.kl_r] -= t
        H[sub.kl_r, sub.kl_l] += t
    dJE = np.zeros(sub.n)
    dJE[sub.ii] = sh[sub.ii] * v[sub.ii]
    return H, dJE


def _reduced_min_eig(sub, J) -> float:
    """Smallest eigenvalue of -(J) with the boundary rows eliminated (gap stability)."""
    ii = sub.ii
    bb = np.setdiff1d(np.arange(sub.n), ii)
    P = -np.linalg.solve(J[np.ix_(bb, bb)], J[np.ix_(bb, ii)])
    K = -(J[np.ix_(ii, ii)] + J[np.ix_(ii, bb)] @ P)
    return float(np.min(np.linalg.eigvals(K).real))


@dataclasses.dataclass(frozen=True)
class FoldPoint:
    """The minigap fold of one decoupled part of the stack.

    Attributes
    ----------
    E_g : float
        Minigap [J] (zero if gapless).
    psi : ndarray
        ``Im theta`` at ``E_g`` (``theta = pi/2 + i psi``) on the part's nodes.
    v : ndarray
        Null vector of the Jacobian at the fold (``max |v| = 1``, ``sum v > 0``).
    c2 : float
        Fold coefficient: ``psi(E) = psi_g + c v sqrt(E - E_g) + ...``, ``c^2 < 0`` for a
        regular fold (real branch below ``E_g``) [1/J].
    kind : str
        "fold", "degenerate" (BCS-like log edge, e.g. a uniform layer with alpha = 0) or
        "gapless".
    path : list
        ``(E, psi)`` points of the sub-gap branch (for initial guesses).
    nodes : ndarray of int
        Node indices of the part.
    """

    E_g: float
    psi: NDArray[np.float64]
    v: NDArray[np.float64]
    c2: float
    kind: str
    path: list = dataclasses.field(repr=False, default_factory=list)
    nodes: NDArray[np.int64] = dataclasses.field(repr=False, default=None)


def _converged(dn: float, dprev: float, scale: float, tol: float) -> bool:
    """Newton stop test: step below ``tol``, or stalled at a rounding-limited small step.

    Close to the fold the Jacobian is nearly singular (smallest singular value ~ |E - E_g|^1/2)
    and the attainable step floor is ~cond * eps rather than ``tol``; a step that no longer
    shrinks quadratically while below 1e-8 is accepted as converged.
    """
    if dn < tol * scale:
        return True
    return dn < 1e-8 * scale and dn > 0.2 * dprev


def _newton_real(fun, jac, x, tol=1e-13, max_iter=20, accept=None):
    """Equilibrated real Newton iteration.

    Stops when :func:`_converged` holds or, if given, when ``accept(x, d)`` returns True for
    the new iterate ``x`` and the step ``d`` just taken.  Returns ``(x, ok, iterations)``.
    """
    dprev = math.inf
    for k in range(max_iter):
        r = fun(x)
        M = jac(x)
        # row and column equilibration: the interior rows carry (hbar D/2)(2/d)^2 N^4 while
        # the boundary rows are O(N^2) and the energy column O(1)
        rs = 1.0 / np.max(np.abs(M), axis=1)
        Ms = M * rs[:, None]
        cs = 1.0 / np.max(np.abs(Ms), axis=0)
        d = cs * np.linalg.solve(Ms * cs[None, :], r * rs)
        x = x - d
        if not np.all(np.isfinite(x)):
            return x, False, k + 1
        dn = float(np.max(np.abs(d)))
        if _converged(dn, dprev, max(1.0, float(np.max(np.abs(x)))), tol):
            return x, True, k + 1
        if accept is not None and accept(x, d):
            return x, True, k + 1
        dprev = dn
    return x, False, max_iter


def _fold_backward_error(sub, Y, Dt, at, lvec) -> float:
    """Componentwise backward error of the fold system at ``Y = (psi, v, E)`` (dimensionless).

    Each row of ``R(psi, E) = 0``, ``J v = 0``, ``l.v = 1`` contributes its residual divided by
    the sum of the absolute values of its terms.  A value ``b`` means ``Y`` is the exact fold
    of the same equations with every term perturbed by at most ``b`` relative.  That is the
    best floating point can attain however ill-conditioned the fold is: a few unit roundoffs,
    up to ``n eps`` for the length-``n`` collocation rows.

    References
    ----------
    W. Oettli and W. Prager, Numer. Math. 6, 405 (1964); N. J. Higham, *Accuracy and
    Stability of Numerical Algorithms*, 2nd ed. (SIAM, 2002), Ch. 7.
    """
    n = sub.n
    p, v, E = Y[:n], Y[n : 2 * n], Y[2 * n]
    ii = sub.ii
    ch, sh = np.cosh(p), np.sinh(p)
    absL = np.abs(sub.Lmat)
    sR = absL @ np.abs(p)
    sR[ii] += (np.abs(E * ch) + np.abs(Dt * sh) + np.abs(at * sh * ch))[ii]
    sJ = absL @ np.abs(v)
    sJ[ii] += ((np.abs(E * sh) + np.abs(Dt * ch) + np.abs(at * np.cosh(2.0 * p))) * np.abs(v))[ii]
    if sub.kl_r.size:
        dp = p[sub.kl_r] - p[sub.kl_l]
        sR[sub.kl_r] += sub.kl_s * np.abs(np.sinh(dp))
        sJ[sub.kl_r] += sub.kl_s * np.cosh(dp) * (np.abs(v[sub.kl_r]) + np.abs(v[sub.kl_l]))
    rR = _psi_res(sub, p, E, Dt, at)
    rJ = _psi_jac(sub, p, E, Dt, at) @ v
    sl = float(np.abs(lvec) @ np.abs(v)) + 1.0
    # a row whose terms all vanish has an exactly zero residual
    bR = np.abs(rR) / np.where(sR > 0.0, sR, 1.0)
    bJ = np.abs(rJ) / np.where(sJ > 0.0, sJ, 1.0)
    return float(max(np.max(bR), np.max(bJ), abs(lvec @ v - 1.0) / sl))


def _fold(sub, idx, Dt, at, E_ref) -> FoldPoint:
    """Follow the sub-gap branch from E = 0 and locate its fold (pseudo-arclength)."""
    n = sub.n
    psi = np.zeros(n)
    J0 = _psi_jac(sub, psi, 0.0, Dt, at)
    if _reduced_min_eig(sub, J0) <= 1e-12:
        return FoldPoint(0.0, psi, np.zeros(n), float("nan"), "gapless", [(0.0, psi)], idx)
    RE = _psi_dE(sub, psi)
    tp = -np.linalg.solve(J0, RE)
    T = np.concatenate([tp, [1.0]])
    T /= np.linalg.norm(T)
    X = np.concatenate([psi, [0.0]])
    path = [(0.0, psi.copy())]
    ds, ds_max = 0.05, 0.25
    kind = None
    for _ in range(4000):
        Xp = X + ds * T

        def fun(Y, Xp=Xp, T=T):
            return np.concatenate([_psi_res(sub, Y[:n], Y[n], Dt, at), [T @ (Y - Xp)]])

        def jac(Y, T=T):
            M = np.empty((n + 1, n + 1))
            M[:n, :n] = _psi_jac(sub, Y[:n], Y[n], Dt, at)
            M[:n, n] = _psi_dE(sub, Y[:n])
            M[n] = T
            return M

        Y, ok, k = _newton_real(fun, jac, Xp, tol=1e-12, max_iter=12)
        if not ok:
            ds *= 0.5
            if ds < 1e-10:
                raise RuntimeError("sub-gap continuation failed")
            continue
        M = jac(Y)
        Tn = np.linalg.solve(np.vstack([M[:n], T]), np.concatenate([np.zeros(n), [1.0]]))
        Tn /= np.linalg.norm(Tn)
        path.append((Y[n] * E_ref, Y[:n].copy()))
        if Tn[n] <= 0.0:
            X_fold, v0 = Y, Tn[:n]
            kind = "fold"
            break
        if np.max(Y[:n]) > _PSI_DEGENERATE:
            X, kind = Y, "degenerate"
            break
        X, T = Y, Tn
        ds = min(ds * (1.6 if k <= 3 else 1.0), ds_max)
    if kind == "degenerate":
        return FoldPoint(
            float(X[n] * E_ref), X[:n].copy(), np.zeros(n), float("nan"), "degenerate", path, idx
        )
    if kind is None:
        raise RuntimeError("no fold found on the sub-gap branch")
    # Augmented (Moore--Spence) system for (psi, v, E): R = 0, J v = 0, l.v = 1.
    lvec = v0 / np.dot(v0, v0)

    def funf(Y):
        p, v, E = Y[:n], Y[n : 2 * n], Y[2 * n]
        return np.concatenate(
            [_psi_res(sub, p, E, Dt, at), _psi_jac(sub, p, E, Dt, at) @ v, [lvec @ v - 1.0]]
        )

    def jacf(Y):
        p, v, E = Y[:n], Y[n : 2 * n], Y[2 * n]
        Jm = _psi_jac(sub, p, E, Dt, at)
        H, dJE = _psi_hess_v(sub, p, v, E, Dt, at)
        M = np.zeros((2 * n + 1, 2 * n + 1))
        M[:n, :n] = Jm
        M[:n, 2 * n] = _psi_dE(sub, p)
        M[n : 2 * n, :n] = H
        M[n : 2 * n, n : 2 * n] = Jm
        M[n : 2 * n, 2 * n] = dJE
        M[2 * n, n : 2 * n] = lvec
        return M

    Y0 = np.concatenate([X_fold[:n], v0 / (lvec @ v0), [X_fold[n]]])
    Y, ok, _ = _newton_real(funf, jacf, Y0, tol=1e-15, max_iter=30)
    if not ok:
        # The step test assumes a rounding floor below 1e-8; two cases stall above it.
        # (1) Weak coupling: the fold sits at large psi (a nearly bulk layer close to its own
        # BCS edge), the condition number grows like exp(2 max psi) (~R_B^{4/3} for TiN/Hf),
        # and psi wanders along the null vector v while E_g is fixed to the last bit.
        # (2) A thin, stiff layer (e.g. 1 nm N in the McMillan limit): its collocation rows
        # are huge terms that cancel, so their residual is only known to eps |L||psi| and E_g
        # itself jitters by ~1e-10 relative.  Whether a noise step happens to pass the stall
        # test then depends on the BLAS.
        # Accept an iterate once every row's residual is at the rounding error of its own
        # evaluation (the exact fold of a problem perturbed by <= n eps) and E moved by less
        # than sqrt(eps) relative, which bounds the jitter left in E_g.  Along v, psi at E_g
        # is in any case defined only to ~|c| (eps E_g)^(1/2).
        eps = float(np.finfo(float).eps)
        e_tol = math.sqrt(eps)

        def at_rounding(Y, d):
            return abs(d[2 * n]) <= e_tol * abs(Y[2 * n]) and (
                _fold_backward_error(sub, Y, Dt, at, lvec) <= n * eps
            )

        Y, ok, _ = _newton_real(funf, jacf, Y, tol=1e-13, max_iter=30, accept=at_rounding)
    if not ok:
        raise RuntimeError("fold refinement did not converge")
    p, v, Eg = Y[:n], Y[n : 2 * n], Y[2 * n]
    v = v / v[np.argmax(np.abs(v))]
    if v.sum() < 0:
        v = -v
    Jm = _psi_jac(sub, p, Eg, Dt, at)
    U_, _, _ = np.linalg.svd(Jm)
    w = U_[:, -1]
    ch, sh = np.cosh(p), np.sinh(p)
    p2 = Eg * ch - Dt * sh + 2.0 * at * np.sinh(2.0 * p)
    Hvv = np.zeros(n)
    Hvv[sub.ii] = p2[sub.ii] * v[sub.ii] ** 2
    if sub.kl_r.size:
        Hvv[sub.kl_r] -= (
            sub.kl_s * np.sinh(p[sub.kl_r] - p[sub.kl_l]) * (v[sub.kl_r] - v[sub.kl_l]) ** 2
        )
    c2 = -2.0 * (w @ _psi_dE(sub, p)) / (w @ Hvv) / E_ref
    return FoldPoint(float(Eg * E_ref), p.copy(), v, float(c2), "fold", path, idx)


def _parts(gap: GapResult):
    """Decoupled parts and the dimensionless fields restricted to each."""
    sys = gap.sys
    a_t = sys.a_t(gap.Q)
    Dt = gap.Delta / sys.E_ref
    out = []
    for idx in sys.components():
        sub = _Sub.of(sys, idx)
        out.append((idx, sub, Dt[idx], a_t[idx], sys.gamma_t[idx]))
    return out


def minigap(gap: GapResult, *, return_folds: bool = False):
    """Minigap ``E_g`` [J] of a gap solution, located directly at the square-root fold.

    Parameters
    ----------
    gap : GapResult
    return_folds : bool, optional
        Also return the :class:`FoldPoint` of every decoupled part.

    Returns
    -------
    E_g : float
        Lowest energy at which the density of states becomes nonzero anywhere [J].  Requires
        ``Gamma_i = 0`` in every layer (a Dynes layer has no hard gap).
    folds : list of FoldPoint, optional

    Notes
    -----
    Below ``E_g`` the solution is ``theta = pi/2 + i psi`` with real ``psi``.  Its branch from
    ``E = 0`` is followed by pseudo-arclength continuation until ``dE/ds`` changes sign; the
    fold is then solved as the augmented system ``R(psi, E) = 0, J v = 0, l.v = 1`` (Newton,
    quadratic), so ``E_g`` is exact to its rounding floor and a smooth function of every
    parameter.  That floor is a few ulp in general, but ~1e-10 relative (at most
    ``sqrt(eps)``, enforced) for a nanometre-thin, stiff layer whose collocation terms cancel.
    """
    _require_converged(gap)
    if any(lay.Gamma > 0 for lay in gap.stack.layers):
        raise ValueError("a Dynes-broadened layer has no hard minigap")
    folds = [_fold(sub, idx, Dt, at, gap.sys.E_ref) for idx, sub, Dt, at, _ in _parts(gap)]
    Eg = min(f.E_g for f in folds)
    return (Eg, folds) if return_folds else Eg


def spectral_grid(
    E_g: float,
    Delta_max: float,
    *,
    n_sub: int = 200,
    n_dense: int = 1500,
    n_sparse: int = 300,
    dense_factor: float = 3.0,
    max_factor: float = 20.0,
    b: float = 0.1,
) -> NDArray[np.float64]:
    """Energy grid whose knots move continuously with ``E_g`` and ``Delta_max`` [J].

    Parameters
    ----------
    E_g : float
        Minigap [J] (0 for gapless/broadened).
    Delta_max : float
        Largest pair potential in the stack [J].
    n_sub, n_dense, n_sparse : int
        Knots below ``E_g``, on ``(E_g, dense_factor Delta_max]`` and up to
        ``max_factor Delta_max``.
    b : float
        Width of the square-root region of the dense map.

    Returns
    -------
    ndarray
        Ascending energies from 0, including ``E_g`` exactly.

    Notes
    -----
    Below the gap ``E = E_g (1 - y^2)``, above ``E = E_g + (E_d - E_g) x^2 (1 + b)/(x + b)``
    with ``x, y`` uniform: both are ``E_g -+ const u^2`` at the edge, so ``theta`` is smooth in
    the knot index across the square-root fold.  The number and order of knots never change.
    """
    y = np.linspace(1.0, 0.0, n_sub + 1) if E_g > 0 else np.zeros(1)
    E_sub = E_g * (1.0 - y**2)
    x = np.linspace(0.0, 1.0, n_dense + 1)[1:]
    Ed = dense_factor * Delta_max
    s = x**2 * (1.0 + b) / (x + b)
    E_dense = E_g + (Ed - E_g) * s
    E_sp = np.linspace(Ed, max_factor * Delta_max, n_sparse + 1)[1:]
    return np.concatenate([E_sub, E_dense, E_sp])


def _complex_newton(sys, idx, theta, kz, Dt, at, tol=1e-12, max_iter=10):
    th = theta[None, :]
    k = kz[None, :]
    dprev = math.inf
    for it in range(1, max_iter + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            R = sys.residual(th, k, Dt, at, idx)
            J = sys.jacobian(th, k, Dt, at, idx)
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(J))):
            return th[0], False, it
        try:
            d = np.linalg.solve(J[0], R[0])
        except np.linalg.LinAlgError:
            return th[0], False, it
        th = th - d[None, :]
        if not np.all(np.isfinite(th)):
            return th[0], False, it
        dn = float(np.max(np.abs(d)))
        if _converged(dn, dprev, max(1.0, float(np.max(np.abs(th)))), tol):
            return th[0], True, it
        dprev = dn
    return th[0], False, max_iter


def _continue(
    params,
    solve_at,
    theta0,
    p0,
    max_jump=0.5,
    min_frac=1e-6,
    detour=None,
    detour_frac=1e-3,
    p_to_E=None,
):
    """Natural-parameter continuation through ``params`` (monotone), with bisection substeps.

    ``solve_at(p, guess) -> (theta, ok)``.  Returns the solutions at ``params`` and the
    number of Newton solves.  If the bisection towards a target shrinks below ``detour_frac``
    of the step and ``detour(p_from, p_to, theta_from) -> theta_to`` is given, the step is
    taken along that detour instead (``solve_spectral``: a path through the upper half plane
    around a near-singular coherence peak).  If it reaches its floor ``min_frac |p|`` first,
    ``RuntimeError`` is raised: the parameter grid is too coarse for the solution there.
    ``p_to_E`` (parameter -> energy [J]) only serves to report that point as an energy.
    """
    hist_p = [p0]
    hist_t = [theta0]
    out = []
    n_solves = 0
    for target in params:
        p_cur = hist_p[-1]
        p_start = p_cur
        todo = [target]
        while todo:
            if (
                detour is not None
                and len(todo) > 1
                and abs(todo[-1] - p_cur) < detour_frac * abs(target - p_start)
            ):
                th_t, ns = detour(p_cur, target, hist_t[-1])
                n_solves += ns
                hist_p, hist_t = [target], [th_t]
                todo = []
                p_cur = target
                break
            p_try = todo[-1]
            # quadratic extrapolation from the last three accepted points
            k = min(len(hist_p), 3)
            ps = np.array(hist_p[-k:])
            ts = np.array(hist_t[-k:])
            if k == 1 or p_try == ps[-1]:
                guess = ts[-1].copy()
            else:
                w = np.ones(k)
                for i in range(k):
                    for j in range(k):
                        if i != j:
                            w[i] *= (p_try - ps[j]) / (ps[i] - ps[j])
                guess = np.tensordot(w, ts, axes=1)
            th, ok = solve_at(p_try, guess)
            n_solves += 1
            if ok and np.max(np.abs(th - guess)) < max_jump:
                if p_try == hist_p[-1]:
                    hist_t[-1] = th
                else:
                    hist_p.append(p_try)
                    hist_t.append(th)
                todo.pop()
                p_cur = p_try
            else:
                mid = 0.5 * (p_cur + p_try)
                if abs(mid - p_cur) <= min_frac * max(abs(p_cur), abs(p_try), 1e-300):
                    msg = f"continuation stalled at parameter {p_try:g}"
                    if p_to_E is not None:
                        msg += (
                            f" (E = {p_to_E(p_try) / E_CHARGE * 1e6:.9g} ueV): the solution"
                            " changes faster between neighbouring energies than bisection can"
                            " follow, i.e. the energy grid does not resolve a sharp spectral"
                            " feature there (e.g. the coherence peak or gap edge of a layer"
                            " behind a very opaque interface)"
                        )
                    raise RuntimeError(msg)
                todo.append(mid)
            if len(hist_p) > 8:
                hist_p = hist_p[-4:]
                hist_t = hist_t[-4:]
        out.append(hist_t[-1])
    return out, n_solves


@dataclasses.dataclass
class SpectralResult:
    """Retarded pair angle on a real-energy grid, for every node of the stack.

    Attributes
    ----------
    E : ndarray (nE,)
        Energies [J], ascending, ``E >= 0``.
    z : ndarray (Nz,)
        Node positions [m].
    layer : ndarray (Nz,)
    cos_theta, sin_theta : ndarray (nE, Nz), complex
        Retarded ``cos theta`` and ``sin theta``.  Negative energies follow from
        ``theta(-E) = theta(E)^*``: ``cos theta(-E) = cos theta(E)^*``,
        ``sin theta(-E) = sin theta(E)^*``.
    E_g : float
        Minigap [J] (NaN in broadened mode).
    folds : list of FoldPoint
    mode : str
        "hard_gap" (eta = 0, no Dynes layer) or "broadened".
    gap : GapResult
    elapsed : float
    n_solves : int
    """

    E: NDArray[np.float64]
    z: NDArray[np.float64]
    layer: NDArray[np.int64]
    cos_theta: NDArray[np.complex128]
    sin_theta: NDArray[np.complex128]
    E_g: float
    folds: list
    mode: str
    gap: GapResult = dataclasses.field(repr=False)
    eta: float = 0.0
    elapsed: float = 0.0
    n_solves: int = 0

    @property
    def dos(self) -> NDArray[np.float64]:
        """``N(E, z)/N0 = Re cos theta``."""
        return self.cos_theta.real

    def coherence(self) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Nam coherence factors ``n = cos theta``, ``p = -i sin theta`` at ``E >= 0``.

        Negative energies: ``n(-E) = n(E)^*``, ``p(-E) = -p(E)^*`` (the symmetry of the Dynes
        factors in :mod:`mkidtools.models.conductivity`).
        """
        return self.cos_theta, -1j * self.sin_theta

    def at_depth(self, z: ArrayLike, side: str = "below"):
        """``(cos theta, sin theta)`` at depths ``z`` [m] (layer polynomial interpolation)."""
        return (
            self.gap.interpolate(self.cos_theta, z, side),
            self.gap.interpolate(self.sin_theta, z, side),
        )

    def dos_at(self, z: ArrayLike, side: str = "below") -> NDArray[np.float64]:
        """DOS ``N(E, z)/N0`` at depths ``z`` [m], shape (nE, len(z))."""
        return self.gap.interpolate(self.cos_theta.real, z, side)


def solve_spectral(
    gap: GapResult,
    energies: ArrayLike | None = None,
    *,
    eta: float = 0.0,
    grid: dict | None = None,
    E_start_factor: float = 20.0,
) -> SpectralResult:
    """Retarded spectral functions ``cos theta(E, z)``, ``sin theta(E, z)`` of a stack.

    Parameters
    ----------
    gap : GapResult
        Pair potential (self-consistent or rigid).
    energies : array_like, optional
        Energies [J], ``>= 0``.  Default :func:`spectral_grid` anchored to the minigap.
    eta : float, optional
        Extra broadening [J], ``E -> E + i eta``.  Default 0 (exact retarded limit).
    grid : dict, optional
        Keyword arguments for :func:`spectral_grid`.
    E_start_factor : float, optional
        Continuation starts at ``max(E_max, E_start_factor Delta_max)``.

    Returns
    -------
    SpectralResult

    Notes
    -----
    *Hard gap* (``eta = 0`` and no Dynes layer): below ``E_g`` the real sub-gap branch
    ``theta = pi/2 + i psi`` (continued in ``y = (1 - E/E_g)^{1/2}``); at ``E_g`` the fold; above
    it the complex retarded branch, continued **downwards** in ``u = (E - E_g)^{1/2}`` from
    high energy, where the retarded root ``theta ~ i Delta/E`` is unambiguous.  ``theta`` is
    analytic in ``u`` and ``y`` at the fold, so no step is singular.  *Broadened*: one complex
    continuation in ``E`` from the top down.  Each point is Newton-converged to 1e-12 with a
    quadratic predictor and bisection substeps; a step is rejected if it jumps by more than
    0.5 rad from its predictor.  Parts of the stack separated by ``R_B = inf`` are solved
    independently.
    """
    t0 = time.perf_counter()
    _require_converged(gap)
    sys = gap.sys
    stack = gap.stack
    broadened = eta > 0 or any(lay.Gamma > 0 for lay in stack.layers)
    parts = _parts(gap)
    folds = []
    if not broadened:
        folds = [_fold(sub, idx, Dt, at, sys.E_ref) for idx, sub, Dt, at, _ in parts]
        Eg = min(f.E_g for f in folds)
    else:
        Eg = float("nan")
    Dmax = float(np.max(gap.Delta)) if np.max(gap.Delta) > 0 else sys.E_ref
    if energies is None:
        E = spectral_grid(0.0 if broadened else Eg, Dmax, **(grid or {}))
    else:
        E = np.sort(np.asarray(energies, dtype=float))
        if E[0] < 0:
            raise ValueError("energies must be >= 0 (use theta(-E) = theta(E)^*)")
    nE = E.size
    cos_out = np.empty((nE, sys.Nz), dtype=complex)
    sin_out = np.empty((nE, sys.Nz), dtype=complex)
    E_start = max(float(E[-1]), E_start_factor * Dmax)
    n_solves = 0
    eta_t = eta / sys.E_ref
    for pi, (idx, sub, Dt, at, gt) in enumerate(parts):

        def kz_of(Ev, gt=gt):
            return 1j * Ev - eta_t - gt

        th_top0 = np.arctan(1j * Dt / (E_start / sys.E_ref + 1j * (eta_t + gt)))
        th_top, ok, _ = _complex_newton(
            sys, idx, th_top0.astype(complex), kz_of(E_start / sys.E_ref), Dt, at
        )
        if not ok:
            raise RuntimeError("Newton failed at the starting energy")

        def solve_E(Ev, guess, idx=idx, Dt=Dt, at=at):
            th, ok, _ = _complex_newton(sys, idx, guess, kz_of(Ev / sys.E_ref), Dt, at)
            ok = ok and float(np.min(np.cos(th).real)) > -1e-9
            return th, ok

        def make_detour(E_of, solve_E=solve_E):
            """Step from p_a to p_b along E(t) = E_a + (E_b - E_a) t + i (|E_b - E_a|/2) sin(pi t).

            The retarded functions are analytic in the upper half plane, so this reaches the
            same solution at p_b while staying ~|E_b - E_a|/2 away from a near-singular peak
            on the real axis (a weakly coupled layer's own edge).
            """

            def detour(p_a, p_b, th_a):
                Ea, Eb = E_of(p_a), E_of(p_b)
                h = 0.5 * abs(Eb - Ea)

                def solve_t(t, guess):
                    return solve_E(Ea + (Eb - Ea) * t + 1j * h * math.sin(math.pi * t), guess)

                ts = np.linspace(0.0, 1.0, 9)[1:]
                sols, ns = _continue(ts, solve_t, th_a, 0.0, p_to_E=lambda t: Ea + (Eb - Ea) * t)
                return sols[-1], ns

            return detour

        if broadened:
            order = np.argsort(-E)
            sols, ns = _continue(
                E[order],
                solve_E,
                th_top,
                E_start,
                detour=make_detour(lambda e: e),
                p_to_E=lambda e: e,
            )
            n_solves += ns
            th_all = np.empty((nE, idx.size), dtype=complex)
            th_all[order] = np.array(sols)
        else:
            fold = folds[pi]
            Egc = fold.E_g
            gapless = fold.kind == "gapless"
            th_all = np.empty((nE, idx.size), dtype=complex)
            # a gapless part has no fold: E = 0 is an ordinary point of the retarded branch,
            # reached by the same continuation (N(0) is finite there)
            above = (Egc <= E) if gapless else (Egc < E)
            if np.any(above):
                u = np.sqrt(E[above] - Egc)
                order = np.argsort(-u)

                def solve_u(uv, guess, Egc=Egc):
                    return solve_E(Egc + uv * uv, guess)

                sols, ns = _continue(
                    u[order],
                    solve_u,
                    th_top,
                    math.sqrt(E_start - Egc),
                    detour=make_detour(lambda uv, Egc=Egc: Egc + uv * uv),
                    p_to_E=lambda uv, Egc=Egc: Egc + uv * uv,
                )
                n_solves += ns
                tmp = np.empty((u.size, idx.size), dtype=complex)
                tmp[order] = np.array(sols)
                th_all[above] = tmp
            at_edge = (Egc == E) & (not gapless)
            th_all[at_edge] = np.pi / 2 + 1j * fold.psi
            below = Egc > E
            if np.any(below):
                psi_b, ns = _subgap_values(sub, Dt, at, fold, E[below], sys.E_ref)
                n_solves += ns
                th_all[below] = np.pi / 2 + 1j * psi_b
        cos_out[:, idx] = np.cos(th_all)
        sin_out[:, idx] = np.sin(th_all)
        if not broadened:
            # exact sub-gap forms (avoid rounding of cos(pi/2 + i psi) in the real part)
            below = folds[pi].E_g > E
            if np.any(below):
                psi_b = th_all[below].imag
                cos_out[np.ix_(below, idx)] = -1j * np.sinh(psi_b)
                sin_out[np.ix_(below, idx)] = np.cosh(psi_b) + 0j
    return SpectralResult(
        E=E,
        z=gap.z.copy(),
        layer=gap.layer.copy(),
        cos_theta=cos_out,
        sin_theta=sin_out,
        E_g=Eg,
        folds=folds,
        mode="broadened" if broadened else "hard_gap",
        gap=gap,
        eta=eta,
        elapsed=time.perf_counter() - t0,
        n_solves=n_solves,
    )


def _subgap_values(sub, Dt, at, fold: FoldPoint, E_req, E_ref):
    """Real sub-gap branch psi(E) at E < E_g, continued in y = sqrt(1 - E/E_g) from E = 0."""
    Eg = fold.E_g
    y = np.sqrt(np.clip(1.0 - E_req / Eg, 0.0, 1.0))
    order = np.argsort(-y)

    def solve_y(yv, guess):
        Ev = Eg * (1.0 - yv * yv) / E_ref

        def fun(p):
            return _psi_res(sub, p, Ev, Dt, at)

        def jac(p):
            return _psi_jac(sub, p, Ev, Dt, at)

        p, ok, _ = _newton_real(fun, jac, guess, tol=1e-13, max_iter=15)
        return p, ok

    psi0 = np.zeros(sub.n)
    sols, ns = _continue(y[order], solve_y, psi0, 1.0)
    out = np.empty((E_req.size, sub.n))
    out[order] = np.array(sols)
    return out, ns


__all__ = [
    "DEFAULT_OPTIONS",
    "FoldPoint",
    "GapResult",
    "Layer",
    "MatsubaraSet",
    "SpectralResult",
    "Stack",
    "SupercurrentResult",
    "UsadelOptions",
    "fixed_gap",
    "matsubara_set",
    "minigap",
    "n0_from_ev_um3",
    "solve_gap",
    "solve_spectral",
    "spectral_grid",
    "stack_tc",
    "supercurrent",
]
