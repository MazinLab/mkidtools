"""Nam conductivity through the thickness of a multilayer stack, and its sheet impedance.

What this computes
------------------
For a stack solved by :mod:`mkidtools.models.usadel_multilayer`, the local (dirty-limit)
complex conductivity ``sigma(z, omega)`` at every collocation node, from the retarded spectral
functions ``cos theta(E, z)``, ``sin theta(E, z)``.  From ``sigma(z)``:

* the thin-film sheet impedance ``Z_s = 1/int sigma dz`` (``L_s = Im Z_s/omega``,
  ``R_s = Re Z_s``);
* the exact one-dimensional Maxwell solution of the slab (film on a dielectric substrate,
  vacuum above), as a transfer (ABCD) matrix per layer, with the fields continuous at every
  interface;
* the RF current distribution ``j(z) = sigma(z) E(z)``.

Nam integrals (reduced to the per-node coherence factors)
--------------------------------------------------------
With ``n = cos theta`` and ``p = -i sin theta`` (retarded, ``E >= 0``) and ``w = hbar omega``::

    sigma_1/sigma_n = (1/w) int dE [f(E) - f(E + w)] [Re n(E) Re n(E+w) + Re p(E) Re p(E+w)]
    sigma_2/sigma_n = -(1/w) int dE [1 - 2 f(E + w)] [Im n(E) Re n(E+w) + Im p(E) Re p(E+w)]

over all real ``E`` (the same Li et al. forms as :mod:`mkidtools.models.conductivity`;
``sigma_2`` is returned positive).  Negative energies follow from the retarded symmetry
``theta(-E) = theta(E)^*``:

    n(-E) = n(E)^*,      p(-E) = -p(E)^*,

so ``Re n`` is even, ``Im n`` odd, ``Re p`` odd and ``Im p`` even.  (This is the symmetry of the
Dynes factors, and the one ``usadel_conductivity._coherence_at`` uses.  Taking ``n`` even and
``p`` odd as complex functions instead is wrong away from the BCS limit.)

Tabulation and quadrature
-------------------------
* **Grid.**  :func:`conductivity_energies` places table knots on segments between *anchors*: the
  gap edge of every decoupled part (``E_g`` of the stack, and in the decoupled limit each layer's
  own edge) and the local gap peaks of the high-gap layers.  Every knot is a fixed fraction of
  its segment, so the number and order of knots never change and each moves linearly with its
  anchors.  At an edge the knots are uniform in ``(E - E_e)^{1/2}`` after a geometric start
  (5e-9 of the segment); at a peak geometric from 1e-12 of the segment.  Both starts must
  resolve features that narrow as ``R_B`` grows at an opaque interface (see :class:`GridOptions`).
* **Interpolant.**  Per part, ``G(s) = s n``, ``s p`` is a not-a-knot cubic spline in
  ``s = |E - E_e|^{1/2}`` on each side of the part's edge ``E_e``.  ``theta`` is analytic in
  ``s`` at a square-root fold, and ``s n`` also stays analytic at a BCS-like
  ``1/(E - Delta)^{1/2}`` edge (decoupled ``alpha = 0`` layers), so one representation covers
  both.  Parts without a hard gap (Dynes ``Gamma > 0``, ``eta > 0``, gapless) use a spline in ``E``.
* **Panels.**  Gauss--Legendre (order 8) on the panels between every knot as seen by both
  factors (``+-E_k`` and ``+-E_k - w``), so each factor is a single polynomial in its own ``s`` on
  every panel.  Panels closer to an edge image (``+-E_e``, ``+-E_e - w``) than four times their own
  length are integrated in ``s`` anchored at that image (``E = c +- s^2``), with the anchored
  factor's ``s`` passed exactly, so the ``1/s`` of a BCS edge cancels the Jacobian ``2s`` without
  rounding.  Panels wider than ``2 k_B T`` inside the thermal windows are split.  Every panel is
  then integrated to rounding, so moving cut positions do not change the result: the integrals
  are smooth functions of every parameter, with no tolerance.

Conventions
-----------
SI units; energies in J.  ``sigma`` ratios are to the node's own ``sigma_n = 1/rho``.  For the
impedance functions the engineering convention ``e^{+j omega t}`` is used: ``sigma = sigma_1 -
j sigma_2`` and ``Z = R + j omega L``.

References
----------
Nam, Phys. Rev. 156, 470 and 487 (1967); Zhao et al., SuST 31, 015007 (2018), Eqs. (8)-(10);
Li et al., arXiv:2502.19818v2; Kerr, ALMA memo 245 (1999).  Methods:
``docs/background/proximity-effect.md``.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import time
import warnings
from collections.abc import Sequence

import numpy as np
import scipy.interpolate
import scipy.special
from numpy.typing import ArrayLike, NDArray
from scipy import constants as _const

from mkidtools.models.usadel_multilayer import (
    HBAR,
    K_B,
    GapResult,
    SpectralResult,
    _cheb,
    minigap,
    solve_spectral,
)

MU0: float = _const.mu_0
EPS0: float = _const.epsilon_0
ETA0: float = math.sqrt(_const.mu_0 / _const.epsilon_0)

# Gauss-Legendre order per panel.  Each factor is a cubic in its own s on a panel, the thermal
# factor is entire and varies on k_B T, and panels inside the thermal windows are at most 2 k_B T
# wide: the 8-point error there is ~1e-18 relative.
_GL_ORDER = 8
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_ORDER)
# A panel closer to an edge image than _SUBST_FACTOR times its length is integrated in s.  The
# others have their nearest branch point >= 4 lengths away: Bernstein ellipse rho = 9 + 80^0.5,
# GL-8 error ~ rho^-16 ~ 1e-20.
_SUBST_FACTOR = 4.0
# Thermal windows extend _THERMAL_CUT k_B T past each transition (e^-40 ~ 4e-18).
_THERMAL_CUT = 40.0
# Quadrature points evaluated per block (memory: block x 2 x nodes doubles per spline).
_BLOCK = 8192


# ----------------------------------------------------------------------------------------
# Energy grid
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class GridOptions:
    """Knots of the conductivity energy grid.

    Parameters
    ----------
    m : int
        Knots on each half-segment adjoining an edge or a flat end.  Default 300.
    peak_first : float
        First geometric offset from a peak anchor, as a fraction of the segment.  Default
        1e-12.  It must be below the width of the peak.  At an opaque interface that width is
        the high-gap layer's McMillan coupling energy, ``hbar/(4 e^2 N0 d R_B)``, which falls as
        ``1/R_B``.  For 13 nm TiN on Hf it is 26 peV at ``R_B = 1e-7 Ohm m^2``, against
        ``1e-12`` of the 0.55 meV segment, 5e-4 peV.  A coarser start leaves the peak
        unresolved: the conductivity loses accuracy without warning, and once a knot step
        spans the peak the continuation fails.
    peak_ratio : float
        Growth ratio of the geometric offsets at a peak.  Default 1.05.
    edge_first : float
        First knot from an edge in ``t = (2 (E - E_e)/L)^{1/2}`` (``L`` the segment), i.e. an
        energy offset ``edge_first^2 L/2``.  Default 1e-4, i.e. ``5e-9 L``.  Don't make it
        much smaller.  Just above a BCS-like edge, theta is ill-conditioned: its rounding error
        grows as ``(E - E_e)^{-1/2}``, so knots placed closer pick up noise that the spline
        passes into sigma.  Against Mattis--Bardeen for a uniform layer, sigma_2 agrees to
        ``<= 6e-9`` at 1e-4, ``4e-8`` at 3e-5 and ``1.5e-6`` at 1e-6.  The price is that the
        fold-to-BCS crossover of a weakly coupled layer is unresolved once it is narrower
        than ``5e-9 L``.  Its width falls roughly as ``R_B^{-4/3}``, so for Hf under 13 nm
        TiN the error at the Hf nodes is 5e-6 at ``R_B = 1e-8 Ohm m^2`` and 1e-4 at 1e-7;
        :func:`conductivity_profile` warns when this happens.
    edge_ratio : float
        Growth ratio of the geometric part of the edge grading in ``t``.  Default 1.1.
    n_sparse : int
        Uniform knots on ``(E_d, E_max]``.  Default 400.
    dense_factor : float
        ``E_d = dense_factor Delta_max``.  Default 3.
    max_factor : float
        End of the uniform sparse region, ``max_factor Delta_max``.  Default 40.
    n_far : int
        Geometric knots from there to ``far_factor Delta_max``.  Default 360.
    far_factor : float
        ``E_max = far_factor Delta_max``, the end of the table and of the integrals.  Default
        1e5.  Inside a layer ``Im sin^2 theta ~ hbar D Delta Delta''/E^3``, but where ``Delta``
        jumps (a transparent interface between different couplings) it falls only as ``1/E^2``
        within ``(hbar D/2E)^{1/2}`` of the jump.  The node-wise ``sigma_2`` there converges as
        ``1/E_max`` (3.6e-6 at 1e4, 3e-8 at 1e5 for a transparent, R_B = 0, bilayer of two
        superconductors with very different gaps); sheet integrals converge
        much faster, because the affected depth shrinks as ``E^{-1/2}``.
    """

    m: int = 300
    peak_first: float = 1e-12
    peak_ratio: float = 1.05
    edge_first: float = 1e-4
    edge_ratio: float = 1.1
    n_sparse: int = 400
    dense_factor: float = 3.0
    max_factor: float = 40.0
    n_far: int = 360
    far_factor: float = 1e5

    def scaled(self, factor: float) -> GridOptions:
        """A grid with ``factor`` times the knot density (for convergence checks).

        ``peak_first`` shrinks by ``factor`` too, so the check also covers the narrowest peak
        the grid has to resolve.  ``edge_first`` is kept, because a closer edge start adds
        rounding noise rather than resolution (see ``edge_first``).  So this check cannot
        reveal an unresolved fold-to-BCS crossover; :func:`conductivity_profile` warns about
        that case instead.
        """
        return dataclasses.replace(
            self,
            m=int(round(self.m * factor)),
            n_sparse=int(round(self.n_sparse * factor)),
            n_far=int(round(self.n_far * factor)),
            peak_first=self.peak_first / factor,
            peak_ratio=1.0 + (self.peak_ratio - 1.0) / factor,
            edge_ratio=1.0 + (self.edge_ratio - 1.0) / factor,
        )


DEFAULT_GRID = GridOptions()


def _graded(first: float, ratio: float, h: float, end: float) -> NDArray[np.float64]:
    """``[0, first, first r, ...]`` until the gap reaches ``h``, then uniform to ``end``."""
    geo = [0.0, first]
    while geo[-1] * (ratio - 1.0) < h and geo[-1] * ratio < end:
        geo.append(geo[-1] * ratio)
    n_uni = max(1, math.ceil((end - geo[-1]) / h))
    return np.concatenate([np.array(geo[:-1]), np.linspace(geo[-1], end, n_uni + 1)])


@functools.cache
def _half_offsets(
    kind: str, m: int, first: float, ratio: float, edge_first: float, edge_ratio: float
) -> NDArray[np.float64]:
    """Ascending offsets in [0, 1/2] from a segment end, starting at 0 (fixed numbers).

    ``edge``: ``t^2/2`` with ``t`` geometric from ``edge_first`` (ratio ``edge_ratio``) until its
    gap reaches ``1/m``, then uniform to 1.  Uniform ``t`` is uniform in ``(E - E_e)^{1/2}``, the
    variable in which ``theta`` is analytic at a fold; the geometric start resolves the
    crossover of a nearly decoupled layer from the fold (``s n ~ s^2``) to its BCS-like peak
    (``s n ~ const``), which shrinks as the coupling falls.  ``flat``: ``k/(2m)``.
    ``peak``: geometric from ``first`` by ``ratio`` until the gap reaches ``1/m``, then uniform.
    """
    if kind == "edge":
        return 0.5 * _graded(edge_first, edge_ratio, 1.0 / m, 1.0) ** 2
    if kind == "flat":
        return 0.5 * np.arange(m + 1) / m
    if kind != "peak":
        raise ValueError(f"unknown anchor kind {kind!r}")
    return _graded(first, ratio, 1.0 / m, 0.5)


@functools.cache
def _segment_fractions(lo: str, hi: str, opts: GridOptions) -> NDArray[np.float64]:
    """Knot fractions in [0, 1] of a segment whose ends are of kinds ``lo`` and ``hi``."""
    args = (opts.m, opts.peak_first, opts.peak_ratio, opts.edge_first, opts.edge_ratio)
    a = _half_offsets(lo, *args)
    b = 1.0 - _half_offsets(hi, *args)[::-1]
    return np.concatenate([a[:-1], b])


def conductivity_energies(
    anchors: Sequence[tuple[float, str]], Delta_max: float, options: GridOptions = DEFAULT_GRID
) -> NDArray[np.float64]:
    """Energy grid [J] for the conductivity tables, with knots that move with the anchors.

    Parameters
    ----------
    anchors : sequence of (float, str)
        ``(E, kind)`` with ``kind`` "edge" (a hard gap edge: quadratic grading on both sides) or
        "peak" (a sharp density-of-states peak: geometric grading on both sides).  Energies [J],
        strictly inside ``(0, E_d)``.
    Delta_max : float
        Largest pair potential in the stack [J]; sets the dense, sparse and far regions.
    options : GridOptions

    Returns
    -------
    ndarray
        Ascending energies from 0 to ``far_factor Delta_max`` that contain every anchor exactly.

    Notes
    -----
    The segments ``[0, a_1], [a_1, a_2], ..., [a_last, E_d]`` get knots at fixed fractions
    (:func:`_segment_fractions`), so the knot count is fixed by the anchor kinds alone and every
    knot is a linear function of its two anchors.  Knots therefore never cross as parameters
    change (see ``docs/background/proximity-effect.md``).
    """
    E_d = options.dense_factor * Delta_max
    E_lin = options.max_factor * Delta_max
    E_max = options.far_factor * Delta_max
    pts = sorted((float(e), k) for e, k in anchors)
    for (e1, _), (e2, _) in zip(pts[:-1], pts[1:], strict=False):
        if not e2 > e1:
            raise ValueError("anchors must be distinct")
    if pts and not (pts[0][0] > 0.0 and pts[-1][0] < E_d):
        raise ValueError("anchors must lie in (0, dense_factor * Delta_max)")
    ends = [(0.0, "flat")] + pts + [(E_d, "flat")]
    knots = []
    for (A, ka), (B, kb) in zip(ends[:-1], ends[1:], strict=False):
        f = _segment_fractions(ka, kb, options)
        seg = A + (B - A) * f
        seg[-1] = B
        knots.append(seg[:-1])
    knots.append(np.array([E_d]))
    knots.append(np.linspace(E_d, E_lin, options.n_sparse + 1)[1:])
    if options.n_far > 0 and E_max > E_lin:
        knots.append(np.geomspace(E_lin, E_max, options.n_far + 1)[1:])
    return np.concatenate(knots)


def _default_peaks(gap: GapResult, edges: Sequence[float]) -> list[float]:
    """Peak anchors: the largest local pair potential of every high-gap layer.

    A layer is "high gap" if its bare gap ``1.764 k_B T_c,i`` is at least twice the smallest
    bare gap of the superconducting layers; this depends only on material parameters, so the
    anchor count is constant across a fit.  A peak within 1e-3 of an edge (a decoupled layer,
    whose own edge is already an anchor) is dropped.
    """
    layers = gap.stack.layers
    bare = [lay.delta_bcs0 for lay in layers if lay.T_c > 0]
    if not bare:
        return []
    lo = min(bare)
    out = []
    for i, lay in enumerate(layers):
        if lay.T_c <= 0 or lay.delta_bcs0 < 2.0 * lo:
            continue
        peak = float(np.max(gap.Delta[gap.layer_nodes(i)]))
        if peak <= 0 or any(abs(peak - e) <= 1e-3 * e for e in edges):
            continue
        out.append(peak)
    return out


def conductivity_anchors(
    gap: GapResult, *, peaks: Sequence[float] | None = None, eta: float = 0.0
) -> list[tuple[float, str]]:
    """Anchors of the conductivity grid for a gap solution.

    Parameters
    ----------
    gap : GapResult
    peaks : sequence of float, optional
        Peak energies [J].  Default :func:`_default_peaks` (hard gap); in broadened mode the
        largest pair potential of every layer, plus the ``eta = 0`` minigap when it exists.
    eta : float, optional
        Broadening [J] that will be passed to ``solve_spectral``.

    Returns
    -------
    list of (float, str)
        Sorted ``(E, kind)``.
    """
    broadened = eta > 0 or any(lay.Gamma > 0 for lay in gap.stack.layers)
    if not broadened:
        _, folds = minigap(gap, return_folds=True)
        edges = sorted({f.E_g for f in folds if f.kind != "gapless" and f.E_g > 0})
        if peaks is None:
            peaks = _default_peaks(gap, edges)
        anchors = [(e, "edge") for e in edges] + [(float(p), "peak") for p in peaks]
    else:
        if peaks is None:
            cand = []
            for i in range(len(gap.stack.layers)):
                d = float(np.max(gap.Delta[gap.layer_nodes(i)]))
                if d > 0:
                    cand.append(d)
            if all(lay.Gamma == 0 for lay in gap.stack.layers):
                cand.append(minigap(gap))
            peaks = []
            for c in sorted(cand):
                if c > 0 and all(abs(c - p) > 1e-3 * p for p in peaks):
                    peaks.append(c)
        anchors = [(float(p), "peak") for p in peaks]
    return sorted(anchors)


# ----------------------------------------------------------------------------------------
# Per-part coherence tables
# ----------------------------------------------------------------------------------------
class _PartTable:
    """Cubic-spline tables of ``n = cos theta`` and ``p = -i sin theta`` for one decoupled part.

    ``mode = "sqrt"`` (hard gap, edge ``E_e > 0``): ``G = s n``, ``s p`` in
    ``s = |E - E_e|^{1/2}``, one spline below and one above the edge.  ``mode = "linear"``:
    ``n``, ``p`` in ``E``.  Each spline carries two column groups, real parts ``(Re n, Re p)``
    and imaginary parts ``(Im n, Im p)``.
    """

    def __init__(self, E: NDArray, n: NDArray, p: NDArray, E_e: float, kind: str):
        self.m = n.shape[1]
        self.E_e = float(E_e)
        CS = scipy.interpolate.CubicSpline

        def cols(nn, pp):
            return (
                np.concatenate([nn.real, pp.real], axis=1),
                np.concatenate([nn.imag, pp.imag], axis=1),
            )

        if kind in ("fold", "degenerate") and E_e > 0:
            self.mode = "sqrt"
            above = E_e < E
            below = E_e > E
            sa = np.sqrt(E[above] - E_e)
            sb = np.sqrt(E_e - E[below])[::-1]
            Ga_n, Ga_p = sa[:, None] * n[above], sa[:, None] * p[above]
            Gb_n, Gb_p = sb[:, None] * n[below][::-1], sb[:, None] * p[below][::-1]
            if kind == "fold":
                # theta is finite at a fold, so s n and s p vanish there exactly.
                z = np.zeros((1, self.m))
                sa = np.concatenate([[0.0], sa])
                sb = np.concatenate([[0.0], sb])
                Ga_n, Ga_p = np.vstack([z, Ga_n]), np.vstack([z, Ga_p])
                Gb_n, Gb_p = np.vstack([z, Gb_n]), np.vstack([z, Gb_p])
            # degenerate (BCS-like) edge: the knot at E_e is left out and s n is extrapolated
            # to s = 0, where it is finite (sqrt(E_e/2) for BCS).
            ra, ia = cols(Ga_n, Ga_p)
            rb, ib = cols(Gb_n, Gb_p)
            self.above = (CS(sa, ra, axis=0), CS(sa, ia, axis=0))
            self.below = (CS(sb, rb, axis=0), CS(sb, ib, axis=0))
        else:
            self.mode = "linear"
            r, i = cols(n, p)
            self.lin = (CS(E, r, axis=0), CS(E, i, axis=0))

    def values(
        self, x: NDArray, exact: tuple[NDArray, NDArray] | None = None, which: str = "all"
    ) -> tuple[NDArray, ...]:
        """Coherence factors at signed energies ``x`` [J], shape (len(x), m) each.

        Parameters
        ----------
        x : ndarray
            Signed energies.
        exact : tuple of ndarray, optional
            ``(s, branch)``: exact ``||x| - E_e|^{1/2}`` (NaN where unknown) and side of the edge
            (+1 above, -1 below, 0 unknown); sqrt mode only.
        which : {"all", "real"}
            "real" returns only ``(Re n, Re p)``.

        Returns
        -------
        tuple of ndarray
            ``(Re n, Re p)`` or ``(Re n, Im n, Re p, Im p)``, with the retarded symmetry
            ``n(-E) = n^*``, ``p(-E) = -p^*`` applied for ``x < 0``.
        """
        ax = np.abs(x)
        neg = x < 0
        m = self.m
        if self.mode == "linear":
            re = self.lin[0](ax)
            im = self.lin[1](ax) if which == "all" else None
        else:
            up = ax > self.E_e
            s = np.sqrt(np.abs(ax - self.E_e))
            if exact is not None:
                s_ex, br = exact
                s = np.where(np.isnan(s_ex), s, s_ex)
                up = np.where(br != 0, br > 0, up)
            re = np.empty((x.size, 2 * m))
            im = np.empty((x.size, 2 * m)) if which == "all" else None
            for mask, spl in ((up, self.above), (~up, self.below)):
                if not np.any(mask):
                    continue
                sm = s[mask]
                inv = (1.0 / sm)[:, None]
                re[mask] = spl[0](sm) * inv
                if im is not None:
                    im[mask] = spl[1](sm) * inv
        rn, rp = re[:, :m], re[:, m:]
        # Re n even, Re p odd
        rp = np.where(neg[:, None], -rp, rp)
        if which != "all":
            return rn, rp
        n_im, p_im = im[:, :m], im[:, m:]
        # Im n odd, Im p even
        n_im = np.where(neg[:, None], -n_im, n_im)
        return rn, n_im, rp, p_im


# ----------------------------------------------------------------------------------------
# Quadrature panels
# ----------------------------------------------------------------------------------------
def _split_thermal(
    lo: NDArray, hi: NDArray, windows: Sequence[tuple[float, float]], width: float
) -> tuple[NDArray, NDArray]:
    """Split panels that overlap a thermal window and are wider than ``width``."""
    L = hi - lo
    over = np.zeros(lo.size, dtype=bool)
    for a, b in windows:
        over |= (hi > a) & (lo < b)
    n_sub = np.where(over & (width < L), np.ceil(L / width), 1.0).astype(np.int64)
    if not np.any(n_sub > 1):
        return lo, hi
    idx = np.repeat(np.arange(lo.size), n_sub)
    k = np.arange(idx.size) - np.repeat(np.cumsum(n_sub) - n_sub, n_sub)
    step = (L / n_sub)[idx]
    return lo[idx] + k * step, lo[idx] + (k + 1) * step


def _quadrature(cuts: NDArray, images: NDArray, image_info: list, windows, width: float):
    """Gauss--Legendre nodes on the panels between ``cuts`` with edge-anchored substitution.

    Parameters
    ----------
    cuts : ndarray
        Ascending panel ends [J].
    images : ndarray
        Ascending edge images [J] (may be empty).
    image_info : list of (int, int)
        For each image, ``(factor, sign)``: factor 1 is the coefficient at ``e``, 2 at ``e + w``;
        ``sign`` is +1 if the image is at ``+E_e`` (in that factor's own energy), -1 at ``-E_e``.
    windows, width
        Thermal splitting (see :func:`_split_thermal`).

    Returns
    -------
    e, weights : ndarray
    exact1, exact2 : tuple of ndarray
        ``(s, branch)`` for factor 1 (``x = e``) and factor 2 (``x = e + w``): the exact
        ``||x| - E_e|^{1/2}`` and the side of the edge (+1 above, -1 below) where a panel is
        anchored on that factor's edge image; NaN and 0 elsewhere.
    """
    lo, hi = _split_thermal(cuts[:-1], cuts[1:], windows, width)
    keep = hi > lo
    lo, hi = lo[keep], hi[keep]
    L = hi - lo
    n = lo.size
    if images.size:
        k_lo = np.searchsorted(images, lo, side="right") - 1  # image <= lo
        k_hi = np.searchsorted(images, hi, side="left")  # image >= hi
        c_lo = np.where(k_lo >= 0, images[np.clip(k_lo, 0, None)], -np.inf)
        c_hi = np.where(k_hi < images.size, images[np.clip(k_hi, None, images.size - 1)], np.inf)
        near_lo = (lo - c_lo) < _SUBST_FACTOR * L
        near_hi = (c_hi - hi) < _SUBST_FACTOR * L
    else:
        k_lo = k_hi = np.zeros(n, dtype=int)
        c_lo, c_hi = np.full(n, -np.inf), np.full(n, np.inf)
        near_lo = near_hi = np.zeros(n, dtype=bool)
    both = near_lo & near_hi
    mid = 0.5 * (lo + hi)
    # panel list: (a, b, anchor value, direction, image index); direction +1: e = c + s^2
    A, B, C, Dn, K = [], [], [], [], []

    def add(sel, a, b, c, d, k):
        A.append(a[sel])
        B.append(b[sel])
        C.append(c[sel])
        Dn.append(np.full(int(np.sum(sel)), d, dtype=float))
        K.append(k[sel])

    plain = ~near_lo & ~near_hi
    zero_k = np.full(n, -1)
    add(plain, lo, hi, np.zeros(n), 0.0, zero_k)
    only_lo = near_lo & ~both
    add(only_lo, lo, hi, c_lo, 1.0, k_lo)
    only_hi = near_hi & ~both
    add(only_hi, lo, hi, c_hi, -1.0, k_hi)
    add(both, lo, mid, c_lo, 1.0, k_lo)
    add(both, mid, hi, c_hi, -1.0, k_hi)
    a, b, c = np.concatenate(A), np.concatenate(B), np.concatenate(C)
    d, kimg = np.concatenate(Dn), np.concatenate(K)
    sub = d != 0
    # plain panels in e
    half = 0.5 * (b - a)
    midp = 0.5 * (b + a)
    e = np.empty((a.size, _GL_ORDER))
    wts = np.empty((a.size, _GL_ORDER))
    s_node = np.full((a.size, _GL_ORDER), np.nan)
    pl = ~sub
    e[pl] = midp[pl, None] + half[pl, None] * _GL_X
    wts[pl] = half[pl, None] * _GL_W
    # substituted panels: s from sqrt(|a - c|) to sqrt(|b - c|)
    if np.any(sub):
        sa = np.sqrt(np.abs(np.where(d[sub] > 0, a[sub], b[sub]) - c[sub]))
        sb = np.sqrt(np.abs(np.where(d[sub] > 0, b[sub], a[sub]) - c[sub]))
        hs = 0.5 * (sb - sa)
        ms = 0.5 * (sb + sa)
        s = ms[:, None] + hs[:, None] * _GL_X
        e[sub] = c[sub, None] + d[sub, None] * s * s
        wts[sub] = hs[:, None] * _GL_W * 2.0 * s
        s_node[sub] = s
    s1 = np.full(e.shape, np.nan)
    s2 = np.full(e.shape, np.nan)
    b1 = np.zeros(e.shape, dtype=np.int8)
    b2 = np.zeros(e.shape, dtype=np.int8)
    if np.any(sub):
        info = np.array(image_info, dtype=int) if image_info else np.zeros((0, 2), dtype=int)
        rows = np.nonzero(sub)[0]
        fac = info[kimg[rows], 0]
        # |x| = E_e + sign * direction * s^2: above the edge iff sign * direction > 0
        br = np.where(info[kimg[rows], 1] * d[rows] > 0, 1, -1).astype(np.int8)
        for f, s_out, b_out in ((1, s1, b1), (2, s2, b2)):
            r = rows[fac == f]
            s_out[r] = s_node[r]
            b_out[r] = br[fac == f][:, None]
    return (e.ravel(), wts.ravel(), (s1.ravel(), b1.ravel()), (s2.ravel(), b2.ravel()))


# ----------------------------------------------------------------------------------------
# Conductivity profile
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass
class ConductivityProfile:
    """Local Nam conductivity at every node of a stack.

    Attributes
    ----------
    omega : ndarray (n_omega,)
        Angular frequencies [rad/s].
    T : float
        Temperature [K].
    z : ndarray (Nz,)
        Node positions [m] (interface nodes appear twice).
    layer : ndarray (Nz,)
        Layer index per node.
    sigma_n : ndarray (Nz,)
        Normal-state conductivity [S/m].
    sigma1, sigma2 : ndarray (n_omega, Nz)
        ``sigma_1/sigma_n`` and the positive ``sigma_2/sigma_n``.
    stiffness : ndarray (Nz,)
        Matsubara superfluid stiffness ``S(z) = 2 pi k_B T sum_{n>=0} sin^2 theta_n`` [J]; the
        static limit is ``sigma_2 hbar omega / sigma_n -> 2 S``.
    anchors : list of (float, str)
        Grid anchors [J].
    energies : ndarray
        Table knots [J].
    spectral : SpectralResult
    gap : GapResult
    elapsed : float
        Wall time of the integrals [s] (the spectral solve is in ``spectral.elapsed``).
    """

    omega: NDArray[np.float64]
    T: float
    z: NDArray[np.float64]
    layer: NDArray[np.int64]
    sigma_n: NDArray[np.float64]
    sigma1: NDArray[np.float64]
    sigma2: NDArray[np.float64]
    stiffness: NDArray[np.float64]
    anchors: list
    energies: NDArray[np.float64]
    spectral: SpectralResult = dataclasses.field(repr=False)
    gap: GapResult = dataclasses.field(repr=False)
    elapsed: float = 0.0

    @property
    def static_ratio(self) -> NDArray[np.float64]:
        """``sigma_2 hbar omega/(2 S sigma_n)`` = 1 + O((hbar omega/E_g)^2), (n_omega, Nz)."""
        w = HBAR * self.omega[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.sigma2 * w / (2.0 * self.stiffness[None, :])

    def sigma(self, k: int = 0) -> NDArray[np.complex128]:
        """Complex conductivity ``sigma_n (sigma_1 - j sigma_2)`` [S/m] at ``omega[k]``.

        Engineering convention ``e^{+j omega t}``.
        """
        return self.sigma_n * (self.sigma1[k] - 1j * self.sigma2[k])


def _stiffness(gap: GapResult) -> NDArray[np.float64]:
    return gap.matsubara.w_current @ np.sin(gap.theta) ** 2


# Warn when the turn-over of a minigap edge is narrower than this many times the distance to the
# farther of its two neighbouring knots.  Calibration: 13 nm TiN on 80 nm Hf, 20 mK, 3.51 GHz.
# sigma_2 error at the Hf nodes against a resolved grid, by ratio:
#   44 (R_B = 1e-9 Ohm m^2): 1e-8;  10 (3e-9): 1.6e-7;  2.2 (1e-8): 5e-6;  0.1 (1e-7): 1e-4.
_CROSSOVER_FACTOR = 20.0


def _crossover_width(fold) -> float:
    """Energy [J] over which ``max psi`` rises its last unit before the fold (inf if none).

    Below the minigap of a weakly coupled layer, the sub-gap branch follows its BCS-like form
    ``psi ~ atanh(E/Delta)`` almost to ``E_g``, and turns over into the square-root fold only
    within this width, which falls roughly as ``R_B^{-4/3}`` (measured for TiN/Hf).
    """
    if fold.kind != "fold" or len(fold.path) < 2:
        return math.inf
    Es = np.array([e for e, _ in fold.path])
    pm = np.array([float(np.max(p)) for _, p in fold.path])
    target = float(np.max(fold.psi)) - 1.0
    below = np.nonzero(pm <= target)[0]
    if below.size == 0 or below[-1] + 1 >= pm.size:
        return math.inf
    i = below[-1]
    E1 = Es[i] + (Es[i + 1] - Es[i]) * (target - pm[i]) / (pm[i + 1] - pm[i])
    return float(fold.E_g - E1)


def _warn_unresolved_crossover(folds, E: NDArray) -> None:
    """RuntimeWarning for each fold edge whose turn-over the neighbouring knots do not resolve."""
    for f in folds:
        width = _crossover_width(f)
        if not math.isfinite(width):
            continue
        Eg = f.E_g
        lo, hi = E[Eg > E], E[Eg < E]
        spacing = max(Eg - lo.max() if lo.size else 0.0, hi.min() - Eg if hi.size else 0.0)
        if width < _CROSSOVER_FACTOR * spacing:
            peV = _const.e * 1e-12
            warnings.warn(
                f"conductivity_profile: the minigap edge at {f.E_g / (_const.e * 1e-6):.6g} ueV "
                f"turns over from its BCS-like form within ~{width / peV:.3g} peV, which the "
                f"neighbouring energy knots ({spacing / peV:.3g} peV away) do not resolve "
                "(a weakly coupled layer behind a very opaque interface).  sigma at that layer "
                "may then be off by more than 1e-7, and by up to ~1e-4 when the turn-over is "
                "10 times narrower than the knot spacing.  A smaller GridOptions.edge_first "
                "does not help (see its notes).",
                RuntimeWarning,
                stacklevel=3,
            )


def conductivity_profile(
    gap: GapResult,
    omega: float | ArrayLike,
    *,
    spectral: SpectralResult | None = None,
    peaks: Sequence[float] | None = None,
    eta: float = 0.0,
    grid: GridOptions = DEFAULT_GRID,
    nodes: ArrayLike | None = None,
) -> ConductivityProfile:
    """Nam conductivity ``sigma_1(z)/sigma_n``, ``sigma_2(z)/sigma_n`` at every node.

    Parameters
    ----------
    gap : GapResult
        Pair potential and Matsubara angles at temperature ``gap.T`` (self-consistent or rigid).
    omega : float or array_like
        Angular frequencies [rad/s], ``> 0``.  The spectral functions do not depend on
        ``omega``, so several frequencies cost one spectral solve.
    spectral : SpectralResult, optional
        Retarded spectral functions on :func:`conductivity_energies` of
        :func:`conductivity_anchors` (it is checked that every anchor is a knot).  Default:
        solved here.
    peaks : sequence of float, optional
        Peak anchors [J] (see :func:`conductivity_anchors`).  For a fit in which the default
        could change its count, pass them explicitly.
    eta : float, optional
        Broadening [J] for ``solve_spectral``.  Default 0 (exact retarded limit).
    grid : GridOptions
    nodes : array_like of int, optional
        Evaluate only these nodes (the rest are NaN).

    Returns
    -------
    ConductivityProfile

    Warns
    -----
    RuntimeWarning
        If the energy knots next to a minigap edge do not resolve where it turns over from its
        BCS-like form.  The turn-over narrows roughly as ``R_B^{-4/3}`` behind an opaque
        interface, and sigma at that layer is then less accurate than ~1e-7 (see
        ``GridOptions.edge_first``).

    Notes
    -----
    See the module docstring for the integrals, the symmetry at negative energy and the
    quadrature.  The integrals run over ``[-E_max, E_max - hbar omega]`` with ``E_max =
    far_factor Delta_max``; for the size of the omitted tails see :class:`GridOptions`.  Any
    ``omega`` is allowed, including the pair-breaking regime ``hbar omega > 2 E_g``.
    """
    t0 = time.perf_counter()
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    if np.any(omega <= 0):
        raise ValueError("omega must be positive")
    sys = gap.sys
    Nz = sys.Nz
    T = gap.T
    sig_n = sys.sigma.copy()
    S = _stiffness(gap)
    no = omega.size
    if not np.max(gap.Delta) > 0:  # normal state
        return ConductivityProfile(
            omega,
            T,
            gap.z.copy(),
            gap.layer.copy(),
            sig_n,
            np.ones((no, Nz)),
            np.zeros((no, Nz)),
            S,
            [],
            np.zeros(0),
            spectral,
            gap,
            time.perf_counter() - t0,
        )
    anchors = conductivity_anchors(gap, peaks=peaks, eta=eta)
    Dmax = float(np.max(gap.Delta))
    E = conductivity_energies(anchors, Dmax, grid)
    if spectral is None:
        spectral = solve_spectral(gap, E, eta=eta)
    else:
        E = spectral.E
        missing = [a for a, _ in anchors if not np.any(a == E)]
        if missing:
            raise ValueError(
                "spectral was not computed on conductivity_energies(...): "
                f"anchors {missing} are not knots"
            )
    t1 = time.perf_counter()
    E_max = float(E[-1])
    # parts and their edges
    if spectral.mode == "hard_gap":
        parts = [(f.nodes, f.E_g, f.kind) for f in spectral.folds]
        _warn_unresolved_crossover(spectral.folds, E)
    else:
        parts = [(idx, 0.0, "broadened") for idx in sys.components()]
    want = np.ones(Nz, dtype=bool) if nodes is None else np.isin(np.arange(Nz), nodes)
    sig1 = np.full((no, Nz), np.nan)
    sig2 = np.full((no, Nz), np.nan)
    kT = K_B * T
    E_g_min = min([Ee for _, Ee, k in parts if k in ("fold", "degenerate")] or [0.0])
    n_all, p_all = spectral.coherence()
    for idx, E_e, kind in parts:
        sel = idx[want[idx]]
        if sel.size == 0:
            continue
        table = _PartTable(E, n_all[:, sel], p_all[:, sel], E_e, kind)
        for io, om in enumerate(omega):
            w = HBAR * om
            s1v, s2v = _nam_integrals(table, E, E_e, w, kT, E_max, E_g_min)
            sig1[io, sel] = s1v
            sig2[io, sel] = s2v
    return ConductivityProfile(
        omega,
        T,
        gap.z.copy(),
        gap.layer.copy(),
        sig_n,
        sig1,
        sig2,
        S,
        anchors,
        E,
        spectral,
        gap,
        time.perf_counter() - t1,
    )


def _nam_integrals(
    table: _PartTable, E: NDArray, E_e: float, w: float, kT: float, E_max: float, E_g_min: float
) -> tuple[NDArray, NDArray]:
    """``sigma_1/sigma_n`` and ``sigma_2/sigma_n`` for one part and one ``w = hbar omega`` [J]."""
    lo, hi = -E_max, E_max - w
    cuts = np.concatenate([E, -E, E - w, -E - w, [lo, hi]])
    cuts = np.unique(cuts[(cuts >= lo) & (cuts <= hi)])
    if table.mode == "sqrt":
        img = [(E_e, 1, 1), (-E_e, 1, -1), (E_e - w, 2, 1), (-E_e - w, 2, -1)]
        img.sort(key=lambda t: t[0])
        images = np.array([t[0] for t in img])
        info = [(t[1], t[2]) for t in img]
    else:
        images, info = np.zeros(0), []
    if kT > 0:
        W = _THERMAL_CUT * kT
        windows = [(-W, W), (-w - W, -w + W)]
        for Ee in {E_g_min, E_e if table.mode == "sqrt" else 0.0}:
            windows += [(Ee, Ee + W), (-Ee - w - W, -Ee - w)]
        width = 2.0 * kT
    else:
        windows, width = [], math.inf
    e, wts, ex1, ex2 = _quadrature(cuts, images, info, windows, width)
    m = table.m
    acc1 = np.zeros(m)
    acc2 = np.zeros(m)
    expit = scipy.special.expit
    for k0 in range(0, e.size, _BLOCK):
        sl = slice(k0, k0 + _BLOCK)
        eb, wb = e[sl], wts[sl]
        sq = table.mode == "sqrt"
        rn1, in1, rp1, ip1 = table.values(eb, (ex1[0][sl], ex1[1][sl]) if sq else None)
        rn2, rp2 = table.values(eb + w, (ex2[0][sl], ex2[1][sl]) if sq else None, which="real")
        c1 = rn1 * rn2 + rp1 * rp2
        c2 = in1 * rn2 + ip1 * rp2
        if kT > 0:
            th1 = expit(-eb / kT) * expit((eb + w) / kT) * (-math.expm1(-w / kT))
            th2 = np.tanh((eb + w) / (2.0 * kT))
        else:
            th1 = ((eb > -w) & (eb < 0.0)).astype(float)
            th2 = np.sign(eb + w)
        acc1 += (wb * th1) @ c1
        acc2 += (wb * th2) @ c2
    return acc1 / w, -acc2 / w


# ----------------------------------------------------------------------------------------
# Sheet impedance: thin-film limit and the exact slab
# ----------------------------------------------------------------------------------------
@functools.cache
def _cumint(n_nodes: int) -> NDArray[np.float64]:
    """Spectral cumulative-integration matrix on the ascending Chebyshev--Lobatto nodes.

    ``(S f)_j = int_{-1}^{x_j} p(x) dx`` with ``p`` the interpolant of ``f``.
    """
    x, _ = _cheb(n_nodes)
    cheb = np.polynomial.chebyshev
    V = cheb.chebvander(x, n_nodes - 1)
    Vinv = np.linalg.inv(V)
    out = np.empty((n_nodes, n_nodes))
    for k in range(n_nodes):
        c = np.zeros(n_nodes)
        c[k] = 1.0
        out[:, k] = cheb.chebval(x, cheb.chebint(c, lbnd=-1.0))
    return out @ Vinv


@dataclasses.dataclass
class SheetImpedance:
    """Sheet and surface impedances of a stack at one frequency (``e^{+j omega t}``).

    Attributes
    ----------
    omega : float
        [rad/s].
    Z_thin : complex
        Thin-film sheet impedance ``1/int sigma dz`` [Ohm per square].
    L_thin, R_thin : float
        ``Im Z_thin/omega`` [H] and ``Re Z_thin`` [Ohm].
    M : ndarray (2, 2)
        Exact transfer matrix of the film, ``[E; H'](top) = M [E; H'](bottom)``, ``H' = -H_y``
        (``E_x/H'`` is the impedance looking down).
    Z_shunt : complex
        ``1/M_21``: the exact shunt element of the film's T-equivalent [Ohm].
    Z_series_top, Z_series_bottom : complex
        Series elements of the T-equivalent, ``(M_11 - 1)/M_21`` and ``(M_22 - 1)/M_21``
        [Ohm]; ``~ j omega mu_0 x`` with ``x`` the film's internal magnetic length on each side.
    Z_sym : complex
        ``E_avg/J`` for an antisymmetric magnetic field (``H' = -+J/2`` below/above, an isolated
        strip) [Ohm].
    Z_top : complex
        Surface impedance seen from the vacuum side with the substrate as load (Zhao 2018).
    Z_bottom : complex
        Seen from the substrate with vacuum above.
    Z_top_thin, Z_bottom_thin : complex
        The same with the thin-film shunt ``M = [[1, 0], [1/Z_thin, 1]]``.
    eps_substrate : float
    z : ndarray
        Node positions [m].
    E_sym, j_sym : ndarray (complex)
        ``E(z)`` [V/m] and ``j(z) = sigma E`` [A/m^2] for the antisymmetric case at unit sheet
        current ``J = 1 A/m``.
    E_top_inc, j_top_inc : ndarray (complex)
        The same for incidence from the vacuum side, normalised to ``J = int j dz = 1 A/m``.
    """

    omega: float
    Z_thin: complex
    L_thin: float
    R_thin: float
    M: NDArray[np.complex128]
    Z_shunt: complex
    Z_series_top: complex
    Z_series_bottom: complex
    Z_sym: complex
    Z_top: complex
    Z_bottom: complex
    Z_top_thin: complex
    Z_bottom_thin: complex
    eps_substrate: float
    z: NDArray[np.float64]
    E_sym: NDArray[np.complex128]
    j_sym: NDArray[np.complex128]
    E_top_inc: NDArray[np.complex128]
    j_top_inc: NDArray[np.complex128]

    @property
    def L_shunt(self) -> float:
        """``Im Z_shunt/omega`` [H]."""
        return self.Z_shunt.imag / self.omega

    @property
    def L_sym(self) -> float:
        """``Im Z_sym/omega`` [H]."""
        return self.Z_sym.imag / self.omega

    @property
    def L_top(self) -> float:
        """``Im Z_top/omega`` [H]."""
        return self.Z_top.imag / self.omega


def _layer_transfer(z_nodes: NDArray, sigma: NDArray, d: float, omega: float):
    """Exact transfer of ``y' = A(z) y`` across one layer, and the solution operator at nodes.

    ``A = [[0, j omega mu0], [sigma + j omega eps0, 0]]`` with ``sigma`` the layer polynomial on
    its Chebyshev nodes.  Solved as ``y = y0 + S A y`` (spectral cumulative integration), which
    is exact for the polynomial representation to rounding.  Returns ``Phi`` with shape
    ``(n, 2, 2)``: ``y(z_j) = Phi_j y(z_0)``.
    """
    n = z_nodes.size
    Sm = _cumint(n) * (0.5 * d)
    a12 = 1j * omega * MU0
    a21 = sigma + 1j * omega * EPS0
    # unknown vector [E_0..E_{n-1}, H_0..H_{n-1}]
    Mat = np.eye(2 * n, dtype=complex)
    Mat[:n, n:] -= Sm * a12
    Mat[n:, :n] -= Sm * a21[None, :]
    rhs = np.zeros((2 * n, 2), dtype=complex)
    rhs[:n, 0] = 1.0
    rhs[n:, 1] = 1.0
    sol = np.linalg.solve(Mat, rhs)
    Phi = np.empty((n, 2, 2), dtype=complex)
    Phi[:, 0, :] = sol[:n]
    Phi[:, 1, :] = sol[n:]
    return Phi


def sheet_impedance(
    cond: ConductivityProfile, k: int = 0, *, eps_substrate: float = 9.3
) -> SheetImpedance:
    """Thin-film and exact slab impedances of a stack from its conductivity profile.

    Parameters
    ----------
    cond : ConductivityProfile
        From :func:`conductivity_profile` (all nodes).
    k : int, optional
        Index of the frequency in ``cond.omega``.
    eps_substrate : float, optional
        Relative permittivity of the substrate below the bottom layer.  Default 9.3 (sapphire,
        field perpendicular to the c axis).

    Returns
    -------
    SheetImpedance

    Notes
    -----
    *Thin film.*  ``Z_thin = 1/int sigma(z) dz`` (Clenshaw--Curtis per layer).

    *Exact slab.*  With ``E = E_x``, ``H' = -H_y`` and ``e^{+j omega t}``::

        dE/dz = j omega mu_0 H',      dH'/dz = (sigma(z) + j omega eps_0) E,

    integrated across each layer spectrally (:func:`_layer_transfer`) and cascaded,
    ``M = M_top ... M_bottom``.  ``E`` and ``H`` are continuous at every interface (the
    Kupriyanov--Lukichev barrier has no thickness), and each layer integrates only over its
    own thickness, so no interface is counted twice.  For a uniform film this reproduces
    ``M = [[cosh kd, eta sinh kd], [sinh(kd)/eta, cosh kd]]``.  ``Z_shunt = 1/M_21`` differs from
    ``Z_thin`` by ``O((d/lambda)^2)`` (``-d^2/6 lambda^2`` for a uniform film), and the series
    elements add the film's internal magnetic inductance (``mu_0 d/2`` each for a uniform film),
    so the one-sided surface inductance is ``L_thin (1 + d^2/3 lambda^2)`` and the antisymmetric
    one ``L_thin (1 + d^2/12 lambda^2)``
    (``docs/derivations/usadel_multilayer_d7_nam_kk_and_slab.py``).
    """
    if np.any(np.isnan(cond.sigma1[k])):
        raise ValueError("cond must be evaluated at every node")
    omega = float(cond.omega[k])
    gap = cond.gap
    sys = gap.sys
    sig = cond.sigma(k)
    Y = complex(np.sum(sys.wz * sig))
    Z_thin = 1.0 / Y
    M = np.eye(2, dtype=complex)
    Phis = []
    for i, lay in enumerate(gap.stack.layers):
        sl = gap.layer_nodes(i)
        Phi = _layer_transfer(sys.z[sl], sig[sl], lay.d, omega)
        Phis.append(Phi)
        M = Phi[-1] @ M
    Z_sub = ETA0 / math.sqrt(eps_substrate)
    Z_vac = ETA0

    def profile(y0):
        Es, Hs = [], []
        y = np.asarray(y0, dtype=complex)
        for Phi in Phis:
            ys = Phi @ y
            Es.append(ys[:, 0])
            Hs.append(ys[:, 1])
            y = ys[-1]
        return np.concatenate(Es), np.concatenate(Hs)

    # antisymmetric field: H'(0) = -1/2, H'(d) = +1/2 (unit sheet current)
    E0 = (1.0 + M[1, 1]) / (2.0 * M[1, 0])
    E_sym, _ = profile([E0, -0.5])
    Ed = M[0, 0] * E0 - 0.5 * M[0, 1]
    Z_sym = 0.5 * (E0 + Ed)
    # incidence from the top: substrate load at the bottom, y(0) = [Z_sub, 1]
    yb = np.array([Z_sub, 1.0], dtype=complex)
    yt = M @ yb
    Z_top = yt[0] / yt[1]
    E_ti, H_ti = profile(yb)
    J_ti = yt[1] - yb[1]
    # incidence from the bottom: vacuum load at the top, y(d) = [Z_vac, -1]
    yb2 = np.linalg.solve(M, np.array([Z_vac, -1.0], dtype=complex))
    Z_bottom = -yb2[0] / yb2[1]
    Mt = np.array([[1.0, 0.0], [Y, 1.0]], dtype=complex)
    yt_thin = Mt @ yb
    Z_top_thin = yt_thin[0] / yt_thin[1]
    yb2t = np.linalg.solve(Mt, np.array([Z_vac, -1.0], dtype=complex))
    Z_bottom_thin = -yb2t[0] / yb2t[1]
    return SheetImpedance(
        omega=omega,
        Z_thin=Z_thin,
        L_thin=Z_thin.imag / omega,
        R_thin=Z_thin.real,
        M=M,
        Z_shunt=1.0 / M[1, 0],
        Z_series_top=(M[0, 0] - 1.0) / M[1, 0],
        Z_series_bottom=(M[1, 1] - 1.0) / M[1, 0],
        Z_sym=Z_sym,
        Z_top=Z_top,
        Z_bottom=Z_bottom,
        Z_top_thin=Z_top_thin,
        Z_bottom_thin=Z_bottom_thin,
        eps_substrate=eps_substrate,
        z=sys.z.copy(),
        E_sym=E_sym,
        j_sym=sig * E_sym,
        E_top_inc=E_ti / J_ti,
        j_top_inc=sig * E_ti / J_ti,
    )


def rf_current_fractions(cond: ConductivityProfile, k: int = 0) -> NDArray[np.float64]:
    """Fraction of the thin-film RF sheet current carried by each layer.

    Parameters
    ----------
    cond : ConductivityProfile
    k : int
        Frequency index.

    Returns
    -------
    ndarray (n_layers,)
        ``Re`` of ``int_layer sigma dz / int sigma dz`` (uniform ``E``, the thin-film limit).
        Compare ``supercurrent(gap).layer_fraction`` for the static current.
    """
    gap = cond.gap
    sys = gap.sys
    sig = cond.sigma(k)
    tot = np.sum(sys.wz * sig)
    return np.array(
        [
            np.real(np.sum(sys.wz[gap.layer_nodes(i)] * sig[gap.layer_nodes(i)]) / tot)
            for i in range(sys.n_layers)
        ]
    )


__all__ = [
    "DEFAULT_GRID",
    "ConductivityProfile",
    "GridOptions",
    "SheetImpedance",
    "conductivity_anchors",
    "conductivity_energies",
    "conductivity_profile",
    "rf_current_fractions",
    "sheet_impedance",
]
