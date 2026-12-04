"""Parametric layouts: test structures, design starting points and validation cases.

Every generator returns a :class:`~mkidtools.em.layout.Layout` in metres, built from rectangles
that do not overlap within a layer. Each layout carries marker points (``"island"`` on the
resonator, ``"feedline"`` on the feedline centre conductor where there is one) to pass to
:func:`~mkidtools.em.grid.classify`. If all parameters are multiples of a common lattice spacing,
so are all vertices, and :func:`~mkidtools.em.grid.detect_lattice` recovers it.

Generators
----------
- :func:`strip`, :func:`square_plate`, :func:`washer`: elementary conductors with known
  capacitance, kinetic squares or inductance.
- :func:`cpw_line`: a straight coplanar waveguide.
- :func:`quarter_wave_cpw`: a straight quarter-wave CPW resonator, shorted at one end.
- :func:`lekid`: a lumped-element resonator (meander inductor plus interdigitated capacitor)
  capacitively coupled to a CPW feedline, with an option for a separate inductor layer (hybrid
  resonators).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from mkidtools.em.layout import Layout

__all__ = [
    "cpw_line",
    "lekid",
    "quarter_wave_cpw",
    "rectangle",
    "square_plate",
    "strip",
    "washer",
]


def rectangle(x0: float, y0: float, x1: float, y1: float) -> NDArray[np.float64]:
    """Counter-clockwise vertices of the rectangle with corners ``(x0, y0)``, ``(x1, y1)`` [m]."""
    xa, xb = sorted((float(x0), float(x1)))
    ya, yb = sorted((float(y0), float(y1)))
    if xb <= xa or yb <= ya:
        raise ValueError("rectangle has zero width or height")
    return np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]])


def _positive(**kwargs: float) -> None:
    for k, v in kwargs.items():
        if not v > 0:
            raise ValueError(f"{k} must be positive, got {v}")


def strip(length: float, width: float, *, layer: str = "metal") -> Layout:
    """A straight strip along x, centred on the origin.

    Parameters
    ----------
    length, width : float
        Dimensions [m]. Its kinetic inductance is ``L_s·length/width`` for current along x.
    layer : str, optional
        Layer name.
    """
    _positive(length=length, width=width)
    return Layout(
        {layer: [rectangle(-length / 2, -width / 2, length / 2, width / 2)]},
        markers={"island": (0.0, 0.0)},
    )


def square_plate(side: float, *, layer: str = "metal") -> Layout:
    """A square plate of side ``side`` [m], centred on the origin.

    An isolated zero-thickness square plate is a standard benchmark for capacitance solvers.
    """
    _positive(side=side)
    return Layout(
        {layer: [rectangle(-side / 2, -side / 2, side / 2, side / 2)]},
        markers={"island": (0.0, 0.0)},
    )


def washer(inner: float, outer: float, *, slit: float = 0.0, layer: str = "metal") -> Layout:
    """A square washer (square ring) centred on the origin, optionally with a slit.

    Parameters
    ----------
    inner, outer : float
        Side of the hole and outer side [m].
    slit : float, optional
        Width of a slit cut through the ring on the +x side [m]; zero for a closed ring.
    layer : str, optional
        Layer name.

    Notes
    -----
    A closed thin-film washer with a hole of side ``a`` much larger than the Pearl length has
    hole inductance ≈ 1.25 μ₀a (Jaycox & Ketchen 1981).
    """
    _positive(inner=inner, outer=outer)
    if outer <= inner:
        raise ValueError("outer must exceed inner")
    if slit < 0 or slit >= inner:
        raise ValueError("slit must be in [0, inner)")
    o, i = outer / 2, inner / 2
    rects = [
        rectangle(-o, -o, o, -i),
        rectangle(-o, i, o, o),
        rectangle(-o, -i, -i, i),
    ]
    if slit > 0:
        rects += [rectangle(i, -i, o, -slit / 2), rectangle(i, slit / 2, o, i)]
    else:
        rects.append(rectangle(i, -i, o, i))
    return Layout({layer: rects}, markers={"island": (0.0, -0.5 * (o + i))})


def cpw_line(
    length: float,
    center_width: float,
    gap: float,
    ground_width: float,
    *,
    layer: str = "metal",
) -> Layout:
    """A straight coplanar waveguide along x, centred on the origin.

    Parameters
    ----------
    length : float
        Length [m].
    center_width, gap, ground_width : float
        Centre-strip width, slot width and width of each ground strip [m].
    layer : str, optional
        Layer name.

    Returns
    -------
    Layout
        Markers ``"island"`` and ``"feedline"`` both on the centre strip.
    """
    _positive(length=length, center_width=center_width, gap=gap, ground_width=ground_width)
    L, a = length / 2, center_width / 2
    b = a + gap
    c = b + ground_width
    return Layout(
        {layer: [rectangle(-L, -a, L, a), rectangle(-L, b, L, c), rectangle(-L, -c, L, -b)]},
        markers={"island": (0.0, 0.0), "feedline": (0.0, 0.0)},
    )


def quarter_wave_cpw(
    length: float,
    center_width: float,
    gap: float,
    ground_width: float,
    *,
    end_gap: float | None = None,
    end_ground: float | None = None,
    resonator_layer: str = "resonator",
    ground_layer: str = "ground",
) -> Layout:
    """A straight quarter-wave CPW resonator: shorted to ground at x = 0, open at x = length.

    Parameters
    ----------
    length : float
        Length of the centre strip [m].
    center_width, gap, ground_width : float
        Centre-strip width, slot width and side-ground width [m].
    end_gap : float, optional
        Gap between the open end and the ground [m]; default ``gap``.
    end_ground : float, optional
        Length of the ground bars closing the two ends [m]; default ``ground_width``.
    resonator_layer, ground_layer : str, optional
        Layer names. The centre strip is on its own layer because it touches the ground at the
        short; classify it with ``island_layers=[resonator_layer]``.

    Returns
    -------
    Layout
        Marker ``"island"`` at the middle of the centre strip.

    Notes
    -----
    The fundamental is near ``1/(4ℓ√(L′C′))``. The open end adds a small fringing capacitance and
    the short a small inductance; the difference between two lengths cancels both.
    """
    _positive(length=length, center_width=center_width, gap=gap, ground_width=ground_width)
    e = gap if end_gap is None else end_gap
    ge = ground_width if end_ground is None else end_ground
    _positive(end_gap=e, end_ground=ge)
    a = center_width / 2
    b = a + gap
    c = b + ground_width
    x_end = length + e
    ground = [
        rectangle(-ge, b, x_end + ge, c),
        rectangle(-ge, -c, x_end + ge, -b),
        rectangle(-ge, -b, 0.0, b),
        rectangle(x_end, -b, x_end + ge, b),
    ]
    return Layout(
        {resonator_layer: [rectangle(0.0, -a, length, a)], ground_layer: ground},
        markers={"island": (length / 2, 0.0)},
    )


def _bifilar_meander(
    x_start: float,
    y_bus: float,
    n_legs: int,
    leg_length: float,
    width: float,
    strand_gap: float,
    leg_gap: float,
    stub: float,
) -> tuple[list[NDArray], float, float, float]:
    """A doubled (bifilar) meander hanging below a bus whose bottom edge is at ``y_bus``.

    Two strands of ``width``, ``strand_gap`` apart, leave the bus side by side at
    ``x_start`` (strand A) and ``x_start + width + strand_gap`` (strand B), turn into the first
    leg, and wind as a pair through ``n_legs`` horizontal legs of length ``leg_length`` (pitch
    ``2 width + strand_gap + leg_gap``), swapping sides at every turn; at the far end of the last
    leg they are joined. Every leg therefore carries equal and opposite currents ``strand_gap``
    apart.

    Returns
    -------
    polygons : list of ndarray
    split_lo, split_hi : float
        x range of the cut the bus needs between the two terminals [m].
    y_bottom : float
        Lowest y of the meander [m].
    """
    w, sg = width, strand_gap
    pitch = 2 * w + sg + leg_gap
    xl, xr = x_start, x_start + leg_length
    pair = 2 * w + sg
    # local coordinates: u measured downward from the bus edge
    u0 = stub
    polys: list[NDArray] = []

    def rect_u(x0: float, u0_: float, x1: float, u1: float) -> None:
        polys.append(rectangle(x0, y_bus - u1, x1, y_bus - u0_))

    # terminal stubs: strand A (outer at the first turn) and strand B
    rect_u(xl, 0.0, xl + w, u0 + pair)
    rect_u(xl + w + sg, 0.0, xl + pair, u0 + w)
    for k in range(n_legs):
        uk = u0 + k * pitch                      # near (bus-side) strand: [uk, uk + w]
        far = (uk + w + sg, uk + pair)           # far strand
        near = (uk, uk + w)
        # ends of the leg: the start end is where it came from (k = 0: the terminals)
        start_x, end_x = (xl, xr) if k % 2 == 0 else (xr, xl)
        sgn = 1.0 if end_x > start_x else -1.0
        # rectangles abut without overlapping: at the start end, the far strand begins after the
        # outer connector (or terminal A) and the near strand after the inner one (or terminal B)
        far_x0 = start_x + sgn * w
        near_x0 = start_x + sgn * (2 * w + sg)
        if k < n_legs - 1:
            # turn at the end: near strand outer (connector at the extreme), far strand inner
            near_x1, far_x1 = end_x - sgn * w, end_x - sgn * (2 * w + sg)
            ul = u0 + (k + 1) * pitch
            ox = sorted((end_x - sgn * w, end_x))
            ix = sorted((end_x - sgn * (2 * w + sg), end_x - sgn * (w + sg)))
            rect_u(ox[0], near[0], ox[1], ul + pair)        # outer: near(k) -> far(k + 1)
            rect_u(ix[0], far[0], ix[1], ul + w)            # inner: far(k) -> near(k + 1)
        else:
            near_x1 = far_x1 = end_x - sgn * w
            jx = sorted((end_x - sgn * w, end_x))
            rect_u(jx[0], near[0], jx[1], far[1])           # the two strands joined
        for (a, b), (x0, x1) in ((near, (near_x0, near_x1)), (far, (far_x0, far_x1))):
            lo, hi = sorted((x0, x1))
            rect_u(lo, a, hi, b)
    y_bottom = y_bus - (u0 + (n_legs - 1) * pitch + pair)
    return polys, xl + w, xl + w + sg, y_bottom


def lekid(
    *,
    n_legs: int = 9,
    line_width: float = 2e-6,
    line_gap: float = 2e-6,
    n_fingers: int = 16,
    finger_length: float = 100e-6,
    finger_width: float = 2e-6,
    finger_gap: float = 2e-6,
    bus_width: float = 6e-6,
    separation: float = 4e-6,
    coupler_length: float = 60e-6,
    coupler_width: float = 4e-6,
    coupler_gap: float = 4e-6,
    margin: float = 20e-6,
    feedline_width: float = 10e-6,
    feedline_gap: float = 6e-6,
    ground_width: float = 40e-6,
    layer: str = "metal",
    inductor_layer: str | None = None,
    overlap: float = 0.0,
    closed_cutout: bool = False,
    closing_width: float = 4e-6,
    double_meander: bool = False,
    strand_gap: float | None = None,
    leg_length: float | None = None,
) -> Layout:
    """A lumped-element resonator capacitively coupled to a CPW feedline.

    The resonator sits in a cutout of the ground plane, below a CPW feedline that runs along x
    across the whole window. From bottom to top:

    - a meander inductor of ``n_legs`` horizontal legs between the two capacitor buses, the bottom
      leg connected to the left bus and the top leg to the right bus;
    - an interdigitated capacitor with ``n_fingers`` horizontal fingers, alternately from the left
      and the right bus;
    - a coupling bar on top of the left bus. By default it faces the feedline centre strip across
      ``coupler_gap``: over the width of the cutout the ground below the feedline is absent and
      the cutout opens into the feedline's slot (a strongly coupled, low-Q_c design), so the ground
      around the resonator is U-shaped. With ``closed_cutout=True`` a ground strip of width
      ``closing_width`` closes the cutout between the bar and the feedline's slot: the resonator
      is then fully enclosed by a ground ring, which can carry a circulating current.

    Parameters
    ----------
    n_legs : int
        Number of inductor legs (odd, so that the two ends are on opposite sides).
    line_width, line_gap : float
        Inductor line width and the gap between legs (also the gap to the buses) [m].
    n_fingers : int
        Number of capacitor fingers.
    finger_length, finger_width, finger_gap : float
        Finger dimensions; ``finger_gap`` is also the gap at the finger tips [m].
    bus_width : float
        Width of the two vertical capacitor buses [m].
    separation : float
        Gap between the top inductor leg and the lowest finger [m].
    coupler_length, coupler_width, coupler_gap : float
        Coupling bar length (at most the capacitor width), width, and gap to the feedline centre
        strip (or, with ``closed_cutout``, to the closing ground strip) [m].
    margin : float
        Gap between the resonator and the ground plane on the sides and bottom [m].
    feedline_width, feedline_gap : float
        Feedline centre-strip width and slot width [m].
    ground_width : float
        Width of the ground plane around the cutout and above the feedline [m].
    layer : str
        Layer of the capacitor, buses, inductor connectors and ground.
    inductor_layer : str, optional
        If given (and different from ``layer``), the inductor legs are drawn on this layer: a
        hybrid resonator with a separate inductor material.
    overlap : float
        Hybrid only: the ``layer`` metal at each leg end (connectors and bus taps) also covers the
        last ``overlap`` metres of the leg, modelling contact pads [m].
    closed_cutout : bool
        Close the cutout with a ground strip below the feedline's slot, so that the ground
        surrounds the resonator.
    closing_width : float
        Width of that strip [m].
    double_meander : bool
        Draw the inductor as a doubled (bifilar) meander, as in many array designs: two strands
        ``strand_gap`` apart wind together as a pair and are joined at the far end, so that every
        leg carries equal and opposite currents and the inductor has almost no magnetic moment.
        It hangs below a bus along the bottom of the capacitor, which is cut between the two
        strands' terminals (left part on the left electrode, right part on the right one).
        ``n_legs`` then counts the legs of the pair (any number), and ``line_gap`` is the gap
        between neighbouring pairs.
    strand_gap : float, optional
        Gap between the two strands of a doubled meander [m]; default ``line_gap``.
    leg_length : float, optional
        Length of the legs of a doubled meander, centred under the capacitor [m]; default the
        full space between the buses. Array designs use compact inductors (tens of µm): a long
        doubled meander of a high-L_s film is electrically long, and its current then varies
        along it (it behaves as a shorted two-wire line).

    Returns
    -------
    Layout
        Markers ``"island"`` (middle of the bottom inductor leg; with ``double_meander``, the left
        part of the bottom bus) and ``"feedline"``.
    """
    if n_legs < 1 or (n_legs % 2 == 0 and not double_meander):
        raise ValueError(
            "n_legs must be a positive odd number (any positive number with double_meander)"
        )
    if n_fingers < 2:
        raise ValueError("n_fingers must be at least 2")
    _positive(
        line_width=line_width, line_gap=line_gap, finger_length=finger_length,
        finger_width=finger_width, finger_gap=finger_gap, bus_width=bus_width,
        separation=separation, coupler_length=coupler_length, coupler_width=coupler_width,
        coupler_gap=coupler_gap, margin=margin, feedline_width=feedline_width,
        feedline_gap=feedline_gap, ground_width=ground_width,
    )
    hybrid = inductor_layer is not None and inductor_layer != layer
    if overlap < 0 or (overlap > 0 and not hybrid):
        raise ValueError("overlap needs a separate inductor_layer and must be non-negative")
    if leg_length is not None and not double_meander:
        raise ValueError("leg_length applies to a doubled meander (double_meander=True)")
    lw, lg = line_width, line_gap
    x1 = margin + bus_width                      # inner edge of the left bus
    w_in = finger_length + finger_gap            # space between the buses
    x2 = x1 + w_in                               # inner edge of the right bus
    w_cap = 2 * bus_width + w_in
    if w_in < 2 * (lg + lw) + lw:
        raise ValueError("the capacitor is too narrow for the inductor meander")
    if coupler_length > w_cap:
        raise ValueError("coupler_length exceeds the capacitor width")
    if overlap >= w_in - 2 * lg - 2 * lw:
        raise ValueError("overlap is too large for the leg length")

    metal: list[NDArray] = []
    legs: list[NDArray] = []
    xa, xb = x1 + lg, x2 - lg                    # leg extent
    fpitch = finger_width + finger_gap
    if double_meander:
        sg = line_gap if strand_gap is None else strand_gap
        _positive(strand_gap=sg)
        if overlap > lg:
            raise ValueError("overlap must not exceed line_gap with double_meander")
        pair_pitch = 2 * lw + sg + lg
        y_bus0 = margin + lg + (n_legs - 1) * pair_pitch + 2 * lw + sg   # bottom bus, lower edge
        if leg_length is not None:
            _positive(leg_length=leg_length)
            if leg_length > xb - xa:
                raise ValueError("leg_length exceeds the space between the buses")
            if leg_length < 2 * (2 * lw + sg) + lw:
                raise ValueError("leg_length is too short for the turns of the doubled meander")
            xa = 0.5 * (x1 + x2) - 0.5 * leg_length
            xb = xa + leg_length
        legs, split_lo, split_hi, _ = _bifilar_meander(xa, y_bus0, n_legs, xb - xa, lw, sg, lg, lg)
        # bus along the bottom of the capacitor, cut between the two terminals
        metal.append(rectangle(x1, y_bus0, split_lo, y_bus0 + bus_width))
        metal.append(rectangle(split_hi, y_bus0, x2, y_bus0 + bus_width))
        if hybrid and overlap > 0:
            metal.append(rectangle(xa, y_bus0 - overlap, split_lo, y_bus0))
            metal.append(rectangle(split_hi, y_bus0 - overlap, split_hi + lw, y_bus0))
        y_f0 = y_bus0 + bus_width + finger_gap
        island_marker = (0.5 * (x1 + split_lo), y_bus0 + 0.5 * bus_width)
    else:
        pitch = lw + lg
        y_leg = [margin + k * pitch for k in range(n_legs)]
        for k, y in enumerate(y_leg):
            legs.append(rectangle(xa, y, xb, y + lw))
            if k < n_legs - 1:                       # connector to the next leg
                xc = xb - lw if k % 2 == 0 else xa
                metal.append(rectangle(xc, y + lw, xc + lw, y_leg[k + 1]))
        # taps from the first leg to the left bus and from the last leg to the right bus
        metal.append(rectangle(x1, y_leg[0], xa, y_leg[0] + lw))
        metal.append(rectangle(xb, y_leg[-1], x2, y_leg[-1] + lw))
        if hybrid and overlap > 0:
            # every leg is traversed end to end, so both of its ends join `layer` metal
            for y in y_leg:
                metal.append(rectangle(xa, y, xa + overlap, y + lw))
                metal.append(rectangle(xb - overlap, y, xb, y + lw))
        y_bus0 = y_leg[0]
        y_f0 = y_leg[-1] + lw + separation
        island_marker = (0.5 * (xa + xb), y_leg[0] + 0.5 * lw)

    # capacitor
    y_cap_top = y_f0 + n_fingers * fpitch - finger_gap
    for k in range(n_fingers):
        y = y_f0 + k * fpitch
        if k % 2 == 0:
            metal.append(rectangle(x1, y, x2 - finger_gap, y + finger_width))
        else:
            metal.append(rectangle(x1 + finger_gap, y, x2, y + finger_width))
    y_bar0 = y_cap_top + finger_gap
    y_bar1 = y_bar0 + coupler_width
    metal.append(rectangle(margin, y_bus0, x1, y_bar0))          # left bus, up to the bar
    metal.append(rectangle(x2, y_bus0, x2 + bus_width, y_cap_top))  # right bus
    metal.append(rectangle(margin, y_bar0, margin + coupler_length, y_bar1))  # coupling bar

    # cutout, feedline and ground
    w_cut = w_cap + 2 * margin
    if closed_cutout:
        _positive(closing_width=closing_width)
        y_cut_top = y_bar1 + coupler_gap         # top edge of the cutout: the closing strip
        y_slot_lo = y_cut_top + closing_width    # lower edge of the lower slot
        y_fl_lo = y_slot_lo + feedline_gap       # lower edge of the feedline centre strip
    else:
        y_fl_lo = y_bar1 + coupler_gap
        y_slot_lo = y_fl_lo - feedline_gap       # the cutout opens into the slot above this
        if y_slot_lo <= 0:
            raise ValueError("feedline_gap is too large for this resonator height")
    y_fl_hi = y_fl_lo + feedline_width
    xl, xr = -ground_width, w_cut + ground_width
    ground = [
        rectangle(xl, -ground_width, xr, 0.0),
        rectangle(xl, 0.0, 0.0, y_slot_lo),
        rectangle(w_cut, 0.0, xr, y_slot_lo),
        rectangle(xl, y_fl_hi + feedline_gap, xr, y_fl_hi + feedline_gap + ground_width),
    ]
    if closed_cutout:
        ground.append(rectangle(0.0, y_cut_top, w_cut, y_slot_lo))
    metal += ground
    metal.append(rectangle(xl, y_fl_lo, xr, y_fl_hi))            # feedline centre strip

    layers = {layer: metal}
    if hybrid:
        layers[inductor_layer] = legs
    else:
        layers[layer] = metal + legs
    return Layout(
        layers,
        markers={
            "island": island_marker,
            "feedline": (0.5 * xl, 0.5 * (y_fl_lo + y_fl_hi)),
        },
    )
