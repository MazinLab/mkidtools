"""Layouts, film materials, and the map from layout layers to materials.

A :class:`Layout` holds polygons by layer name, in metres, plus named marker points (for example
a point on the resonator and one on the feedline, used to classify conductors). It can be built
from polygons in code (see :mod:`mkidtools.em.shapes`) or read from a GDSII file with
:meth:`Layout.from_gds`, which needs the optional ``gdstk`` package
(``pip install "mkidtools[em]"``).

A :class:`Material` is a thin superconducting film described by its sheet kinetic inductance
``L_s`` [H per square] and, optionally, its sheet resistance at the resonance frequency. A
:class:`MaterialMap` assigns materials to regions of the layout with boolean expressions over layer
names, evaluated in order (first match wins). For example, a hybrid resonator whose low-gap strips
overlap the high-gap metal at via pads::

    MaterialMap(
        [("HfTa", "HfTa"), ("NbN", "NbN")],
        {"HfTa": Material(18e-12), "NbN": Material(1.5e-12)},
    )

assigns the overlap to HfTa, because its rule comes first.

A :class:`Bridge` is a strap of metal suspended above the plane (an airbridge or crossover) that
joins two contact regions of the ground without touching the metal it passes over. It is not
drawn on a metal layer; :func:`find_bridges` builds bridges from strap and contact polygons.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.constants as _const
from numpy.typing import ArrayLike, NDArray

__all__ = ["Bridge", "Layout", "Material", "MaterialMap", "find_bridges"]

MU0: float = _const.mu_0
HBAR: float = _const.hbar
K_B: float = _const.k

Polygon = NDArray[np.float64]
LayerSpec = int | tuple[int, int] | Sequence[tuple[int, int]]


def _as_polygon(p: ArrayLike) -> Polygon:
    a = np.asarray(p, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] < 3:
        raise ValueError(f"a polygon must be an (N >= 3, 2) array of vertices, got shape {a.shape}")
    if np.allclose(a[0], a[-1]) and a.shape[0] > 3:
        a = a[:-1]
    return np.ascontiguousarray(a)


def _signed_area(p: Polygon) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _import_gdstk():
    try:
        import gdstk
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "reading or writing GDSII needs gdstk: pip install 'mkidtools[em]'"
        ) from exc
    return gdstk


def _layer_pairs(spec: LayerSpec) -> list[tuple[int, int]]:
    if isinstance(spec, (int, np.integer)):
        return [(int(spec), 0)]
    if len(spec) == 2 and all(isinstance(v, (int, np.integer)) for v in spec):
        return [(int(spec[0]), int(spec[1]))]
    return [(int(a), int(b)) for a, b in spec]


def _rectangle_bounds(p: Polygon) -> tuple[float, float, float, float] | None:
    """``(xmin, ymin, xmax, ymax)`` if the polygon is an axis-aligned rectangle, else None."""
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    box = (x1 - x0) * (y1 - y0)
    if box <= 0 or not np.isclose(abs(_signed_area(p)), box, rtol=1e-9, atol=0.0):
        return None
    return float(x0), float(y0), float(x1), float(y1)


@dataclass(frozen=True, eq=False)
class Bridge:
    """A metal strap above the plane joining two contact regions (an airbridge or crossover).

    The strap carries a single current from ``contact_a`` to ``contact_b``. It enters and leaves
    the planar metal uniformly over the contact regions, and does not touch the metal it passes
    over. In the inductance solve its kinetic inductance is a lumped series element, and its
    magnetic interaction is that of a uniform sheet current along the strap's footprint at
    ``height`` above the plane (see ``docs/background/em-solver.md``). Bridges are ignored by the
    electrostatics.

    Parameters
    ----------
    contact_a, contact_b : array_like, shape (N, 2)
        Contact regions [m], for example the via openings on the landing pads. They must lie on
        ground metal; the landing pads themselves belong on a metal layer.
    strap : array_like, shape (N, 2)
        Footprint of the strap [m]: an axis-aligned rectangle. Its current runs along the axis
        joining the two contacts, between their centres, uniformly across the strap's width.
    height : float
        Height of the strap above the plane [m] (for example the sacrificial resist thickness).
        Zero puts it in the plane.
    material : str, optional
        Name of the strap's material in the :class:`MaterialMap`. With ``n_squares``, the kinetic
        inductance is ``n_squares·L_s`` and follows changes of that material's ``L_s`` (and counts
        in its kinetic-inductance fraction α).
    n_squares : float, optional
        Number of squares of the strap between the contacts (see :func:`find_bridges`).
    L_kinetic : float, optional
        Instead of ``material``/``n_squares``, a fixed kinetic inductance [H]; zero for a strap
        whose kinetic inductance is negligible (a thick aluminium airbridge).

    Notes
    -----
    Exactly one of ``L_kinetic`` and the pair ``material``, ``n_squares`` must be given.
    """

    contact_a: Polygon
    contact_b: Polygon
    strap: Polygon
    height: float
    material: str | None = None
    n_squares: float | None = None
    L_kinetic: float | None = None

    def __post_init__(self) -> None:
        for name in ("contact_a", "contact_b", "strap"):
            object.__setattr__(self, name, _as_polygon(getattr(self, name)))
        if _rectangle_bounds(self.strap) is None:
            raise ValueError("the strap must be an axis-aligned rectangle")
        if not np.isfinite(self.height) or self.height < 0:
            raise ValueError(f"height must be finite and non-negative, got {self.height}")
        by_material = self.material is not None or self.n_squares is not None
        if by_material == (self.L_kinetic is not None):
            raise ValueError("give either L_kinetic or both material and n_squares")
        if by_material:
            if self.material is None or self.n_squares is None:
                raise ValueError("material and n_squares go together")
            if not np.isfinite(self.n_squares) or self.n_squares < 0:
                raise ValueError(f"n_squares must be finite and non-negative, got {self.n_squares}")
        elif not np.isfinite(self.L_kinetic) or self.L_kinetic < 0:
            raise ValueError(f"L_kinetic must be finite and non-negative, got {self.L_kinetic}")

    def translated(self, dx: float, dy: float) -> Bridge:
        """A copy shifted by ``(dx, dy)`` [m]."""
        d = np.array([dx, dy], dtype=float)
        return Bridge(self.contact_a + d, self.contact_b + d, self.strap + d, self.height,
                      self.material, self.n_squares, self.L_kinetic)

    def with_kinetic_inductance(self, L_kinetic: float) -> Bridge:
        """The same strap with a fixed kinetic inductance [H] (e.g. 0 for an aluminium bridge)."""
        return Bridge(self.contact_a, self.contact_b, self.strap, self.height,
                      L_kinetic=float(L_kinetic))


def find_bridges(
    straps: Iterable[ArrayLike],
    contacts: Iterable[ArrayLike],
    *,
    height: float,
    material: str | None = None,
    L_kinetic: float | None = None,
) -> list[Bridge]:
    """Pair each strap with the two contact regions it lands on.

    Parameters
    ----------
    straps : iterable of array_like
        Strap footprints [m], axis-aligned rectangles.
    contacts : iterable of array_like
        Contact regions [m] (e.g. via openings); each strap must overlap exactly two of them.
    height : float
        Height of the straps above the plane [m].
    material : str, optional
        Material of the straps (see :class:`Bridge`); the number of squares is the distance
        between the facing edges of the two contacts along the strap, over the strap's width.
    L_kinetic : float, optional
        Instead, a fixed kinetic inductance for every strap [H].

    Returns
    -------
    list of Bridge

    Raises
    ------
    ValueError
        If a strap is not an axis-aligned rectangle, does not overlap exactly two contacts, or
        its contacts overlap along it.
    """
    if (material is None) == (L_kinetic is None):
        raise ValueError("give either material or L_kinetic")
    cs = [_as_polygon(c) for c in contacts]
    cbox = np.array([[*c.min(axis=0), *c.max(axis=0)] for c in cs]).reshape(-1, 4)
    out = []
    for k, sp in enumerate(straps):
        sp = _as_polygon(sp)
        b = _rectangle_bounds(sp)
        if b is None:
            raise ValueError(f"strap {k} is not an axis-aligned rectangle")
        hit = np.flatnonzero(
            (cbox[:, 0] < b[2]) & (cbox[:, 2] > b[0]) & (cbox[:, 1] < b[3]) & (cbox[:, 3] > b[1])
        )
        if hit.size != 2:
            raise ValueError(f"strap {k} at {b} overlaps {hit.size} contacts, expected 2")
        axis = 0 if (b[2] - b[0]) >= (b[3] - b[1]) else 1
        width = (b[3] - b[1]) if axis == 0 else (b[2] - b[0])
        i, j = sorted(hit, key=lambda n: cbox[n, axis] + cbox[n, axis + 2])
        gap = cbox[j, axis] - cbox[i, axis + 2]
        if gap <= 0:
            raise ValueError(f"the contacts of strap {k} overlap along it")
        if L_kinetic is None:
            out.append(Bridge(cs[i], cs[j], sp, height, material=material, n_squares=gap / width))
        else:
            out.append(Bridge(cs[i], cs[j], sp, height, L_kinetic=L_kinetic))
    return out


class Layout:
    """Polygons by layer name, in metres, with named marker points.

    Parameters
    ----------
    layers : mapping of str to iterable of array_like, optional
        Polygons per layer name; each polygon is an ``(N, 2)`` array of vertices [m]. Polygons on
        one layer should not overlap (merge them first, e.g. with :meth:`from_gds`'s ``merge``).
    markers : mapping of str to (x, y), optional
        Named points [m], for example ``{"island": (x, y), "feedline": (x, y)}``.
    bridges : iterable of Bridge, optional
        Straps above the plane joining ground contacts (airbridges, crossovers).

    Notes
    -----
    Vertices are stored as float64 arrays; holes are not supported directly (GDSII represents
    them with keyhole cuts, which work as is).
    """

    def __init__(
        self,
        layers: Mapping[str, Iterable[ArrayLike]] | None = None,
        *,
        markers: Mapping[str, tuple[float, float]] | None = None,
        bridges: Iterable[Bridge] | None = None,
    ) -> None:
        self._layers: dict[str, list[Polygon]] = {}
        self.bridges: list[Bridge] = []
        for b in bridges or ():
            self.add_bridge(b)
        for name, polys in (layers or {}).items():
            for p in polys:
                self.add(name, p)
        self.markers: dict[str, tuple[float, float]] = {
            k: (float(v[0]), float(v[1])) for k, v in (markers or {}).items()
        }

    # -- construction -------------------------------------------------------------------------

    def add(self, layer: str, polygon: ArrayLike) -> None:
        """Append a polygon (vertices in metres) to ``layer``."""
        p = _as_polygon(polygon)
        if abs(_signed_area(p)) == 0.0:
            raise ValueError("degenerate polygon with zero area")
        self._layers.setdefault(str(layer), []).append(p)

    def add_bridge(self, bridge: Bridge) -> None:
        """Append a :class:`Bridge`."""
        if not isinstance(bridge, Bridge):
            raise TypeError("expected a Bridge")
        self.bridges.append(bridge)

    @classmethod
    def from_gds(
        cls,
        path: str | Path,
        layer_map: Mapping[str, LayerSpec],
        *,
        cell: str | None = None,
        window: tuple[float, float, float, float] | None = None,
        unit: float | None = None,
        merge: bool = True,
        markers: Mapping[str, tuple[float, float]] | None = None,
    ) -> Layout:
        """Read polygons from a GDSII file.

        Parameters
        ----------
        path : str or Path
            GDSII file.
        layer_map : mapping of str to layer spec
            Layer name to GDS ``layer`` (datatype 0), ``(layer, datatype)``, or a list of such
            pairs to merge into one name. GDS layers not listed are ignored.
        cell : str, optional
            Cell to read; by default the single top-level cell. References are flattened.
        window : (xmin, ymin, xmax, ymax), optional
            Clip all polygons to this box [m].
        unit : float, optional
            Size of one GDS user unit [m]; by default the file's own unit (usually 1e-6).
        merge : bool, optional
            Union the polygons of each layer (default), so overlapping or touching polygons
            become one.
        markers : mapping, optional
            Named marker points [m].

        Returns
        -------
        Layout
        """
        gdstk = _import_gdstk()
        lib = gdstk.read_gds(str(path))
        scale = float(lib.unit if unit is None else unit)
        if cell is None:
            tops = lib.top_level()
            if len(tops) != 1:
                names = [c.name for c in tops]
                raise ValueError(f"file has {len(tops)} top-level cells {names}; pass cell=")
            top = tops[0]
        else:
            matches = [c for c in lib.cells if c.name == cell]
            if not matches:
                raise ValueError(f"no cell named {cell!r} in {path}")
            top = matches[0]
        clip = None
        if window is not None:
            x0, y0, x1, y1 = (v / scale for v in window)
            clip = gdstk.rectangle((x0, y0), (x1, y1))
        layers: dict[str, list[Polygon]] = {}
        for name, spec in layer_map.items():
            polys = []
            for layer, datatype in _layer_pairs(spec):
                polys.extend(top.get_polygons(layer=layer, datatype=datatype))
            if clip is not None and polys:
                polys = gdstk.boolean(polys, clip, "and")
            if merge and polys:
                polys = gdstk.boolean(polys, [], "or")
            layers[name] = [np.asarray(p.points, dtype=float) * scale for p in polys]
        return cls(layers, markers=markers)

    def to_gds(
        self,
        path: str | Path,
        layer_map: Mapping[str, LayerSpec],
        *,
        cell_name: str = "TOP",
        unit: float = 1e-6,
        precision: float = 1e-9,
        merge: bool = True,
    ) -> None:
        """Write the layout to a GDSII file (for example to import it into Sonnet).

        Parameters
        ----------
        path : str or Path
            Output file.
        layer_map : mapping of str to int or (layer, datatype)
            GDS layer for each layout layer to write; layers not listed are skipped.
        cell_name : str, optional
            Name of the single cell written.
        unit, precision : float, optional
            GDS user unit and database precision [m].
        merge : bool, optional
            Union each layer's polygons before writing (default).
        """
        gdstk = _import_gdstk()
        lib = gdstk.Library(unit=unit, precision=precision)
        top = lib.new_cell(cell_name)
        for name, spec in layer_map.items():
            layer, datatype = _layer_pairs(spec)[0]
            polys = [
                gdstk.Polygon(p / unit, layer=layer, datatype=datatype)
                for p in self._layers.get(name, [])
            ]
            if merge and polys:
                polys = gdstk.boolean(polys, [], "or", layer=layer, datatype=datatype)
            top.add(*polys)
        lib.write_gds(str(path))

    # -- queries ------------------------------------------------------------------------------

    @property
    def layer_names(self) -> list[str]:
        """Names of the layers that hold polygons."""
        return list(self._layers)

    def polygons(self, layer: str) -> list[Polygon]:
        """Polygons of ``layer`` (empty list if absent)."""
        return list(self._layers.get(layer, []))

    def bbox(self, layers: Iterable[str] | None = None) -> tuple[float, float, float, float]:
        """Bounding box ``(xmin, ymin, xmax, ymax)`` [m] of the given (default: all) layers."""
        names = self.layer_names if layers is None else list(layers)
        pts = [p for n in names for p in self._layers.get(n, [])]
        if not pts:
            raise ValueError("no polygons on the requested layers")
        allp = np.concatenate(pts)
        return (
            float(allp[:, 0].min()),
            float(allp[:, 1].min()),
            float(allp[:, 0].max()),
            float(allp[:, 1].max()),
        )

    def area(self, layer: str) -> float:
        """Total polygon area of ``layer`` [m²], assuming its polygons do not overlap."""
        return float(sum(abs(_signed_area(p)) for p in self._layers.get(layer, [])))

    def vertices(self, layers: Iterable[str] | None = None) -> NDArray[np.float64]:
        """All vertices of the given (default: all) layers, shape ``(N, 2)`` [m]."""
        names = self.layer_names if layers is None else list(layers)
        pts = [p for n in names for p in self._layers.get(n, [])]
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    # -- transformations ----------------------------------------------------------------------

    def translated(self, dx: float, dy: float) -> Layout:
        """A copy shifted by ``(dx, dy)`` [m], markers and bridges included."""
        shift = np.array([dx, dy], dtype=float)
        out = Layout(markers={k: (v[0] + dx, v[1] + dy) for k, v in self.markers.items()},
                     bridges=[b.translated(dx, dy) for b in self.bridges])
        for name, polys in self._layers.items():
            for p in polys:
                out.add(name, p + shift)
        return out

    def merged(self, other: Layout) -> Layout:
        """A new layout with the polygons, markers and bridges of both (``other`` wins on marker
        names)."""
        out = Layout(markers={**self.markers, **other.markers},
                     bridges=self.bridges + other.bridges)
        for src in (self, other):
            for name, polys in src._layers.items():
                for p in polys:
                    out.add(name, p)
        return out

    def __repr__(self) -> str:
        parts = ", ".join(f"{n}: {len(p)}" for n, p in self._layers.items())
        br = f", bridges={len(self.bridges)}" if self.bridges else ""
        return f"Layout({{{parts}}}, markers={list(self.markers)}{br})"


@dataclass(frozen=True)
class Material:
    """A thin superconducting film, described by its sheet impedance.

    Parameters
    ----------
    L_s : float
        Sheet kinetic inductance [H per square].
    R_s : float, optional
        Sheet resistance at the resonance frequency [Ω per square]; zero for a lossless film.
        Only used for loss estimates.
    name : str, optional
        Label for reports.

    Notes
    -----
    For a film of thickness ``d`` much smaller than the London depth λ, ``L_s = μ₀λ²/d`` and the
    Pearl length is ``Λ = 2λ²/d = 2L_s/μ₀``.
    """

    L_s: float
    R_s: float = 0.0
    name: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not np.isfinite(self.L_s) or self.L_s < 0:
            raise ValueError(f"L_s must be finite and non-negative, got {self.L_s}")
        if not np.isfinite(self.R_s) or self.R_s < 0:
            raise ValueError(f"R_s must be finite and non-negative, got {self.R_s}")

    @property
    def pearl_length(self) -> float:
        """Pearl length ``2 L_s/μ₀`` [m]."""
        return 2.0 * self.L_s / MU0

    @classmethod
    def from_normal_state(
        cls, R_sq: float, Delta: float, T: float = 0.0, *, name: str = ""
    ) -> Material:
        """Sheet kinetic inductance of a dirty BCS film from its normal-state sheet resistance.

        Parameters
        ----------
        R_sq : float
            Normal-state sheet resistance just above T_c [Ω per square].
        Delta : float
            Superconducting gap at temperature ``T`` [J].
        T : float, optional
            Temperature [K].
        name : str, optional
            Label.

        Returns
        -------
        Material
            With ``L_s = ħR_sq/(πΔ tanh(Δ/2k_BT))`` and ``R_s = 0``.

        Notes
        -----
        The low-frequency (ħω ≪ Δ) local-limit result; see the multilayer Usadel derivation D3 in
        ``docs/derivations``. For the frequency dependence and loss use
        :meth:`from_mattis_bardeen`.
        """
        th = 1.0 if T <= 0 else float(np.tanh(Delta / (2.0 * K_B * T)))
        return cls(L_s=HBAR * R_sq / (np.pi * Delta * th), name=name)

    @classmethod
    def from_mattis_bardeen(
        cls,
        R_sq: float,
        T: float,
        T_c: float,
        f: float,
        *,
        bcs_ratio: float | None = None,
        gamma_ratio: float = 0.0,
        name: str = "",
    ) -> Material:
        """Thin-film sheet impedance from Dynes-broadened Mattis–Bardeen conductivity.

        Parameters
        ----------
        R_sq : float
            Normal-state sheet resistance [Ω per square].
        T : float
            Temperature [K].
        T_c : float
            Critical temperature [K].
        f : float
            Frequency [Hz].
        bcs_ratio : float, optional
            Δ₀/(k_B T_c); default the BCS value 1.764.
        gamma_ratio : float, optional
            Dynes parameter Γ/Δ₀.
        name : str, optional
            Label.

        Returns
        -------
        Material
            With ``Z = R_sq/(σ₁/σ_n − jσ₂/σ_n)``, ``L_s = Im Z/ω`` and ``R_s = Re Z``.

        Notes
        -----
        Uses :func:`mkidtools.models.conductivity.complex_conductivity_from_physical`, whose σ₂ is
        positive (inductive), with the engineering convention σ = σ₁ − jσ₂.
        """
        from mkidtools.models.conductivity import complex_conductivity_from_physical
        from mkidtools.models.gap import BCS_RATIO

        ratio = BCS_RATIO if bcs_ratio is None else bcs_ratio
        s1, s2 = complex_conductivity_from_physical(T, T_c, ratio, gamma_ratio, f)
        Z = R_sq / complex(s1, -s2)
        return cls(L_s=Z.imag / (2.0 * np.pi * f), R_s=Z.real, name=name)

    @classmethod
    def from_sheet_impedance(cls, sheet: Any, *, which: str = "thin", name: str = "") -> Material:
        """Material from a multilayer sheet impedance.

        Parameters
        ----------
        sheet : SheetImpedance
            A :class:`~mkidtools.models.multilayer_conductivity.SheetImpedance`, from
            :func:`mkidtools.models.multilayer_conductivity.sheet_impedance`.
        which : {"thin", "sym", "shunt"}
            Which impedance to use: ``Z_thin`` (thin-film limit), ``Z_sym`` (isolated strip with an
            antisymmetric field) or ``Z_shunt`` (exact shunt element).
        name : str, optional
            Label.

        Returns
        -------
        Material
        """
        Z = {"thin": sheet.Z_thin, "sym": sheet.Z_sym, "shunt": sheet.Z_shunt}[which]
        return cls(L_s=Z.imag / sheet.omega, R_s=max(Z.real, 0.0), name=name)


_ALLOWED_BINOPS = {ast.BitAnd: "and", ast.BitOr: "or", ast.Sub: "sub", ast.BitXor: "xor"}


def _compile_expression(expr: str) -> tuple[Callable[[Mapping[str, NDArray]], NDArray], set[str]]:
    tree = ast.parse(expr, mode="eval")
    names: set[str] = set()

    def check(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            check(node.body)
        elif isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            check(node.operand)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        else:
            raise ValueError(
                f"unsupported syntax in layer expression {expr!r}: only layer names, "
                "&, |, ^, - and ~ are allowed"
            )

    check(tree)

    def evaluate(masks: Mapping[str, NDArray], node: ast.AST = tree.body) -> NDArray:
        if isinstance(node, ast.Name):
            if node.id not in masks:
                raise KeyError(f"layer {node.id!r} is not in the layout")
            return masks[node.id]
        if isinstance(node, ast.UnaryOp):
            return ~evaluate(masks, node.operand)
        a, b = evaluate(masks, node.left), evaluate(masks, node.right)
        op = _ALLOWED_BINOPS[type(node.op)]
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "xor":
            return a ^ b
        return a & ~b

    return (lambda masks: evaluate(masks)), names


class MaterialMap:
    """Ordered rules assigning materials to regions of a layout.

    Parameters
    ----------
    rules : sequence of (material name, expression)
        Evaluated in order; the first rule that matches a cell sets its material. An expression
        is a string over layer names with ``&`` (and), ``|`` (or), ``-`` (and not), ``^`` (xor),
        ``~`` (not) and parentheses, or a callable taking a mapping of layer name to boolean mask
        and returning a boolean mask.
    materials : mapping of str to Material
        The material of each name used in ``rules``.

    Examples
    --------
    >>> m = MaterialMap([("Hf", "inductor"), ("Nb", "metal - inductor")],
    ...                 {"Hf": Material(20e-12), "Nb": Material(0.1e-12)})
    >>> m.names
    ('Hf', 'Nb')
    """

    def __init__(
        self,
        rules: Sequence[tuple[str, str | Callable[[Mapping[str, NDArray]], NDArray]]],
        materials: Mapping[str, Material],
    ) -> None:
        if not rules:
            raise ValueError("at least one rule is required")
        names: list[str] = []
        self._rules: list[tuple[int, Callable]] = []
        self._layers: set[str] = set()
        for mat_name, expr in rules:
            if mat_name not in materials:
                raise KeyError(f"no Material given for {mat_name!r}")
            if mat_name not in names:
                names.append(mat_name)
            if isinstance(expr, str):
                fn, used = _compile_expression(expr)
                self._layers |= used
            elif callable(expr):
                fn = expr
            else:
                raise TypeError("a rule expression must be a string or a callable")
            self._rules.append((names.index(mat_name), fn))
        self.names: tuple[str, ...] = tuple(names)
        self.materials: tuple[Material, ...] = tuple(materials[n] for n in names)

    @classmethod
    def uniform(cls, material: Material, layers: Iterable[str]) -> MaterialMap:
        """One material on the union of ``layers``."""
        layers = list(layers)
        if not layers:
            raise ValueError("at least one layer is required")
        name = material.name or "metal"
        return cls([(name, " | ".join(layers))], {name: material})

    @property
    def layers(self) -> set[str]:
        """Layer names referenced by string rules (callable rules are not inspected)."""
        return set(self._layers)

    def evaluate(self, masks: Mapping[str, NDArray]) -> NDArray[np.int16]:
        """Material index of every cell (``-1`` where no rule matches).

        Parameters
        ----------
        masks : mapping of str to ndarray of bool
            Metal mask of each layer, all of one shape.

        Returns
        -------
        ndarray of int16
            Index into :attr:`materials`.
        """
        shape = next(iter(masks.values())).shape
        out = np.full(shape, -1, dtype=np.int16)
        for idx, fn in self._rules:
            sel = np.asarray(fn(masks), dtype=bool) & (out < 0)
            out[sel] = idx
        return out
