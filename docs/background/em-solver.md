# Electromagnetics of planar resonators

This page explains the physics and numerics behind `mkidtools.em` ([Tutorial 7](../tutorials/07_planar_resonator_em.ipynb) works through an example), a quasi-static solver for thin-film
superconducting resonators, and the coplanar-waveguide (CPW) line models in `mkidtools.models.cpw`. The solver takes a
layout (a GDSII file or polygons generated in code) and a sheet kinetic inductance for each film. Its purpose is to
replace most electromagnetic simulations in two everyday tasks: estimating a film's surface impedance from measured
resonance frequencies, and designing resonators. Its outputs are the resonance frequency, the current density, the
kinetic-inductance fraction of each material, and the coupling quality factor.

!!! note "Status"
    The solver is being added in stages. This release contains the CPW line models, the geometry layer, the mode
    solver (resonance frequency, current density, kinetic-inductance fraction per material, sheet inductance inferred
    from a measured frequency), the magnetic (geometric) inductance including the kinetic inductance of the ground
    plane, the response to quasiparticles with pulse shapes versus photon absorption position, the coupling quality
    factor (compared with full-wave simulations), and quasiparticle trapping in hybrid resonators. See the
    [changelog](../changelog.md).

## Which model to use

| Situation | Function | Outputs | Typical cost |
|---|---|---|---|
| Straight CPW, perfect screening | `cpw_capacitance_per_length`, `cpw_geometric_inductance_per_length` | $C'$, $L'_\mathrm{geo}$ (finite ground planes, finite or metal-backed substrate) | microseconds |
| Straight CPW or any set of parallel coplanar strips with kinetic inductance | `cpw_inductance_per_length`, `thin_film_line_inductance` | $L'$, its kinetic and magnetic parts, current distribution $K(x)$, for any Pearl length | ~10 ms |
| Arbitrary planar layout, kinetic inductance only | `em.solve_layout`, `em.ModeSolver` | $f_r$, $K(x,y)$, kinetic $\alpha$ per material, $L_s$ from a measured $f_r$ | ~3 s for a 250 µm resonator at $h$ = 1 and 0.5 µm; ~1 s per $L_s$ change |
| Response per quasiparticle and pulse shape versus absorption position | `em.response_map`, `em.PulseMap` | instantaneous response map, pulses for every absorption point, matched-filter amplitudes, amplitude histograms for uniform illumination | ~0.1–0.5 s after the mode solve |
| Pulses in hybrid resonators, including photons absorbed in the high-gap film | `em.TrappingPulseMap` | as above, for two films with one-way trapping and downconversion gain; quasiparticles reaching the trap per quasiparticle created | ~0.5 s after the mode solve |
| Arbitrary planar layout with geometric inductance | `em.solve_layout(..., magnetics="first-order")` | as above, plus $L_\mathrm{geo}$, ground-plane kinetic inductance, the full $\alpha$ and the active $\alpha$ of hybrids, currents on all metal | about 1 s more at $h$ = 0.5 µm |
| Coupling to a feedline | `em.coupling_q(mode)` | $Q_c$, its capacitive and inductive parts, the feedline's $Z_0$ from its cross-section | ~0.1 s after a mode solve with magnetics |

## The physical model

**Thin films as sheets.** Every film is treated as a zero-thickness sheet with a sheet impedance $Z_s = R_s + j\omega
L_s$. For a film of thickness $d$ much smaller than the London depth $\lambda$, $L_s = \mu_0\lambda^2/d$, and the field
of a current is screened over the Pearl length $\Lambda = 2\lambda^2/d = 2L_s/\mu_0$
([Pearl 1964](../references.md#pearl1964)). $L_s$ can come from a measured or design value, from
[Mattis–Bardeen theory](mattis-bardeen.md) (`Material.from_mattis_bardeen`), from the normal-state sheet resistance
($L_s = \hbar R_\square/\pi\Delta$, `Material.from_normal_state`), or from a layered stack
([proximity effect](proximity-effect.md), `Material.from_sheet_impedance`). For films comparable to or thicker than
$\lambda$, use the stack's `Z_sym` (an isolated strip with an antisymmetric field), which accounts for the current
profile through the thickness.

**Quasi-static fields.** A resonator of size $a$ at angular frequency $\omega$ is electrically small:
$k_0 a = \omega a\sqrt{\varepsilon_\mathrm{eff}}/c \approx 0.1$ for $a = 0.3$ mm at 5 GHz on silicon. The electric
field is then that of the instantaneous charges, and the magnetic field that of the instantaneous currents. A useful
fact is that, for a kinetic-inductance-dominated resonator, the leading retardation correction $(k_0a)^2$ is of the
same order as the ratio of geometric to kinetic inductance, $L_\mathrm{geo}/L_k$. A model that includes the geometric
inductance therefore has to include every magnetic-energy term of that order (the Darwin approximation), including
the field of the charging current; see below.

**Substrate.** For zero-thickness conductors on the surface of a semi-infinite substrate, the electrostatics is exactly
that of vacuum with $\varepsilon_\mathrm{eff} = (1 + \varepsilon_r)/2$. A uniaxial substrate such as c-axis-normal
sapphire ($\varepsilon_\perp = 9.3$ in plane, $\varepsilon_\parallel = 11.5$ normal) is equivalent to an isotropic
one with $\varepsilon = \sqrt{\varepsilon_\perp\varepsilon_\parallel}$ and thickness scaled by
$\sqrt{\varepsilon_\perp/\varepsilon_\parallel}$ (`uniaxial_substrate`).

### Magnetic energy of the charging current

Split a sheet current into a divergence-free (transverse) part $K_T$ and a part $K_L$ whose divergence carries the
charge, $\nabla\cdot K_L = -j\omega\rho$. For one Fourier component with in-plane wavenumber $k$, the time-averaged
magnetic energy per unit area is

$$
W = \frac{\mu_0}{8k}\left(|K_T|^2 + \gamma\,|K_L|^2\right),\qquad
\gamma = \frac{1 + \varepsilon_r^2}{(1 + \varepsilon_r)^2},
$$

so $\gamma = 1/2$ in vacuum and $\approx 0.85$ on silicon or sapphire. The longitudinal part only makes a field through
the displacement current it drives in the vacuum and the substrate. A stream-function (solenoidal-current) magnetic
solver misses this term. For an interdigitated capacitor it is small, but it is not small for pad-like electrodes or
for the charging currents that flow in the ground plane around a resonator.

??? note "Derivation (D2)"
    `docs/derivations/em_d2_darwin_gamma.py` solves for the potential of a charge sheet on the dielectric half-space,
    obtains $H_y$ from the displacement current, integrates $\mu_0|H|^2/4$, and recovers $\gamma$. In vacuum it also
    checks $\gamma = 1/2$ independently, from the 3-D transverse projection of a sheet current.

## Coplanar waveguides (`models.cpw`)

**Conformal maps.** For a zero-thickness CPW with centre width $w = 2a$, slots $s$ (outer slot edge $b = a + s$) and
ground planes of width $g$ (outer edge $c = b + g$), the modulus is

$$
k = \frac{f(a)}{f(b)}\sqrt{\frac{1 - f(b)^2/f(c)^2}{1 - f(a)^2/f(c)^2}},
$$

with $f(x) = x$ on a semi-infinite substrate, $\sinh(\pi x/2h)$ on a substrate of thickness $h$, and
$\tanh(\pi x/2h)$ on a metal-backed substrate ([Ghione & Naldi 1984](../references.md#ghione1984);
[Simons 2001](../references.md#simons2001)). The capacitance follows from partial capacitances, for example
$C' = 2\varepsilon_0(1 + \varepsilon_r)K(k)/K(k')$ on a semi-infinite substrate. The geometric inductance follows from
TEM duality, $L'_\mathrm{geo} = \mu_0\varepsilon_0/C'_\mathrm{vac}$, which gives $\mu_0K(k')/4K(k)$ without a
backplane.

**Kinetic inductance of thin-film lines.** `thin_film_line_inductance` solves the Pearl-film integral equation for
the sheet current $K(x)$ on parallel coplanar strips:

$$
L_s K(x) + A_z(x) = V_\mathrm{group},\qquad A_z(x) = -\frac{\mu_0}{2\pi}\int\ln|x - x'|\,K(x')\,\mathrm{d}x',
$$

with total current $+I$ on the signal strips and $-I$ on the return strips
([Clem 2013](../references.md#clem2013)). Then $L' = V_+ - V_-$ at unit current, and its kinetic part is $\int L_s
K^2\,\mathrm{d}x$. The panels near every edge grow geometrically from $\Lambda/20$ (from $10^{-5}$ of the narrowest
strip when some $L_s$ is zero), which resolves the edge singularity for any $\Lambda$. The tests check three things:

- **Perfect screening.** The perfect-screening limit matches the conformal map to about $10^{-5}$.
- **Large Pearl length.** For large $\Lambda$ the current becomes uniform, and $L'_k \to L_s(1/w + 1/2g)$.
- **Small Pearl length.** For $\Lambda \to 0$ the kinetic part grows as
  $L_s\,[b/(4aK(k)^2(b-a))]\ln(1/\Lambda)$, with $k = a/b$. The coefficient comes from the $1/\sqrt{\text{distance}}$
  edge singularities of the Meissner current.

Clem's closed form for the constant term (his Eqs. 47–48, with a fitted trial current) reads 7–17 % below this solver
for $10^{-3} < \Lambda/a < 0.2$ at $k \approx 0.45$, so it is not provided. Against an independent numerical
calculation the solver agrees well: [Gao (2008)](../references.md#gao2008thesis), Fig. 3.9, fits $L' = L_m + gL_s$ to
Chang's variational code for 20 nm films (centre strip : gap = 3 : 2, $L_s$ = 0–2.5 pH/sq), and this solver reproduces
his $g$ to 1–2.5 % and his $L_m$ to 0.01 µH/m for centre widths of 0.6–6 µm (a test case). Note that the fitted
intercept $L_m$ exceeds the perfect-conductor $L'_\mathrm{geo}$ by 6–23 %, because it absorbs field penetration; Gao's
$\alpha = gL_s/(L_m + gL_s)$ therefore differs slightly from the energy-based $\alpha$ used here.

## Layouts, materials and grids

**Layouts and materials.** A `Layout` holds polygons by layer name, in metres, plus named marker points.
`Layout.from_gds` reads a GDSII file (references flattened, layers merged and optionally clipped to a window) and
`Layout.to_gds` writes one, for example to check a design in Sonnet; both need the optional `gdstk` package
(`pip install "mkidtools[em]"`). A `MaterialMap` assigns a `Material` to each cell with boolean expressions over layer
names, evaluated in order, first match wins. A hybrid resonator whose low-gap strips overlap the high-gap metal at
contact pads is described by putting the rule that should win at the overlap first.

**Why edges must fall on grid lines.** The solver uses a uniform grid of rectangular cells, so its kernels are
translation-invariant and the method of moments can use FFTs. The charge density of a thin conductor diverges as
$1/\sqrt{\text{distance}}$ at its edges, and the current crowds there when $\Lambda$ is small. A resonator edge moved by
a fraction of a cell changes the line widths, and with them the frequency, by about that fraction. Designs are drawn on
a lattice (for example 0.25 µm). `detect_lattice` finds the coarsest per-axis lattice containing every vertex, and
`Lattice.grid` builds grids whose spacing divides it, so that every cell is either full metal or empty.

**Exact rasterisation.** `coverage` computes the exact area fraction of every cell covered by a set of polygons, by
signed-area accumulation. With the polygon oriented counter-clockwise, each non-horizontal edge piece in a row of cells
contributes $-\Delta v$ times the fraction of the row to its right, and a cumulative sum along the row completes the
integral. The cost is proportional to the perimeter in cells plus the number of cells, and lattice-aligned layouts give
fractions of exactly 0 or 1.

**Conductor classification.** `classify` splits the metal into three regions:

- **Island:** the resonator, which carries the mode's current. It is selected by connectivity from a marker point
  (cells sharing an edge), or by layer for resonators shorted to ground.
- **Feedline:** the feedline centre conductor.
- **Ground:** all other metal, held at zero potential.

It raises an error when island cells are only partly covered: the resonator's edges do not fall on the grid lines,
and snapping them would shift the frequency. Partly covered ground and feedline cells are snapped, and the change in
area is reported. Cells that touch only at a corner are reported too, because no current flows through a corner.

## The mode solver

**Eigenproblem.** In a kinetic-inductance-dominated film the sheet current follows the potential, $j\omega L_s K =
-\nabla\phi$. On the grid, current flows through the faces between island cells. A face crosses half of each
neighbouring cell in series, so its inductance is $L_f = (L_{s,a}d_a/2 + L_{s,b}d_b/2)/\ell$, which also holds between
two materials. Charge conservation at every cell, $j\omega q = -\sum I_\mathrm{out}$, and the island's capacitance,
$q = C\phi$, then give

$$
K\phi = \omega^2 C\phi,
$$

with $K$ a weighted graph Laplacian [1/H] and $C$ the island's Maxwell capacitance matrix, applied implicitly by the
method of moments with ground and feedline at zero potential (the island charges for a given $\phi$ are its Schur
complement). Where the island touches ground (a resonator shorted to ground, classified by layer), the face connects
to zero potential through the island's half cell; the ground itself is an ideal equipotential in this model.

**Algorithm.** `ModeSolver.solve` uses inexact block inverse iteration with Rayleigh–Ritz:

1. $Y = K^{-1}CX$, with one sparse factorisation of $K$ (COLAMD ordering, one step of iterative refinement), made
   $C$-orthogonal to the constant potential of every floating component, which enforces a neutral island;
2. $CY$ by preconditioned conjugate gradients on the method of moments, warm-started from the previous charges, with a
   tolerance of $10^{-3}$ times the current eigen-residual (the CG stops on the potential residual, and inverting the
   potential kernel amplifies it at high wavenumbers);
3. Rayleigh–Ritz in span($Y$).

It stops when the eigen-residual $\|x - \lambda K^{-1}Cx\|_K/\|x\|_K$ of every requested mode is below `tol`
(default $10^{-7}$), so the eigenvalue is accurate to about `tol`². The $K$-norms are evaluated after removing each
floating component's mean, because the pinned sparse solves leave large constant offsets that $K$ annihilates only to
rounding. A typical solve takes 4–5 iterations.

**Changing $L_s$ is cheap.** $C$ does not depend on the sheet inductances. `ModeResult.with_sheet_inductance` first
seeks the new mode by Rayleigh–Ritz in the final block of the previous solve and checks its residual with the new
$K$, without any method-of-moments solve. That is exact when a single material's $L_s$ changes (the frequency simply
scales as $L_s^{-1/2}$ when it carries all the inductance). Otherwise a few warm-started iterations follow (about 1 s for
a 250 µm resonator at $h$ = 0.5 µm). `infer_sheet_inductance` uses this with the Hellmann–Feynman derivative
$\partial\ln f/\partial\ln L_{s,m} = -\alpha_m/2$ to find the $L_s$ that reproduces a measured frequency.

**Outputs.** `ModeResult` holds $f_r$, the potential and charges, the current density $K(x,y)$ (per unit reference
current $I_\mathrm{ref} = \omega Q_\mathrm{ref}$, with $Q_\mathrm{ref} = \sum|q|/2$, the electrode charge of a
two-electrode resonator), the kinetic energy and $\alpha$ of each material, the effective squares $N_{\mathrm{sq},m}$,
$C_\mathrm{eff} = Q_\mathrm{ref}^2/\phi^\mathsf{T}C\phi$ and $L_\mathrm{eff} = 1/\omega^2C_\mathrm{eff}$, and the charges
induced on the feedline and the ground.

**Grid convergence and Richardson extrapolation.** The charge density diverges as $1/\sqrt{\text{distance}}$ at
conductor edges, so capacitances and frequencies converge at first order in the cell size (with a small
$h\ln h$ admixture). `richardson` extrapolates from two grids: for the default resonator of `shapes.lekid`,
$h$ = 1 and 0.5 µm give 7.320 GHz and $h$ = 0.5 and 0.25 µm give 7.310 GHz, while the raw values are 7.704, 7.512 and
7.411 GHz. Re-entrant corners converge more slowly for the current (order 4/3 for a right-angle bend).

**Validation.** The test suite checks:

- the iterative eigensolver against a dense generalized eigensolve of the same matrices, to $10^{-9}$ (floating,
  two-material and shorted islands);
- the method of moments against the exact capacitance of a disk, $8\varepsilon_0\varepsilon_\mathrm{eff}a$ (0.3 % at
  $h = a/80$);
- the capacitance per length of a long CPW, and a quarter-wave CPW resonator's $f_0 = 1/4\ell\sqrt{L'C'}$ with
  $L' = L_s/w$, against the conformal map (0.2 % after Richardson; the measured agreement is 0.004 %);
- $\alpha_m$ from energies against $-2\,\partial\ln f/\partial\ln L_{s,m}$ by finite differences, to $10^{-5}$.

!!! warning "Include enough ground plane"
    The method of moments puts zero potential at infinity. Field lines from the resonator that pass the edge of a
    truncated ground plane end at infinity instead of on the (omitted) outer ground. For a CPW with 20 µm ground strips
    about 8 % of the centre conductor's charge has no image charge on the ground, and the capacitance lies between the
    2-D values for 20 µm and infinite grounds; with 100 µm grounds the 2-D finite-ground value is recovered to 0.1 %.
    Choose the window so that the ground extends several resonator-to-ground gaps beyond the resonator, and check by
    enlarging it.

## Magnetic inductance

**Currents on all metal.** With `magnetics=` the solver also finds the currents in the ground plane and the feedline.
For the mode's charges on every conductor, the physical sheet current minimises the inductive energy

$$
\tilde U = \sum_f L_{k,f} I_f^2 + \sum_{f,f'} I_f M_{ff'} I_{f'}
$$

over all currents whose divergence supplies the charges (`em.InductanceSolver`). $L_{k,f}$ is the kinetic
inductance of a face, so the ground plane's kinetic inductance is included. $M$ is the free-space partial inductance of
the face elements: the same cell integral of $1/r$ as the capacitance, scaled by $\mu_0/4\pi$ and the aspect ratio
of the element, and applied by FFT on the staggered face grids. The substrate is non-magnetic, so it does not change
$M$. The current is split as $I = I_0 + C^\mathsf{T}g$:

- **Particular part.** $I_0$ is the kinetic-only current on all metal that carries the charges. For the island this
  is the current of the kinetic-inductance mode; for the ground it is the charging current around the cutout.
- **Divergence-free part.** $C^\mathsf{T}g$ comes from a stream function $g$ on the grid nodes (cell corners). Nodes
  joined by a face that cannot carry current (vacuum, a metal edge, the window edge) share one value: the exterior has
  $g = 0$, and every hole in the metal gets one free value. Its stationarity is the zero-fluxoid condition for a
  superconducting loop cooled in zero field.

Minimising over $g$ is a symmetric positive-definite system,
$C(L_k + M)C^\mathsf{T}g = -C(L_k + M)I_0$, solved by conjugate gradients. The preconditioner is a sparse
factorisation of the kinetic part plus $M$'s self term. It takes 14 iterations at 10 pH/sq and about 30 at 1 pH/sq
(Pearl length 1.6 µm), so at $h$ = 0.5 µm the magnetics add about 1 s to a 250 µm resonator. Discrete
div·curl = 0 makes the split exact.

**Frequency and α.** With the charges of the kinetic-only mode, $\omega^2 = \phi^\mathsf{T}C\phi/\tilde U$
(`magnetics="first-order"`). That is a variational upper bound, with an error second order in how the charges
redistribute, and for a uniform line it is exact. `magnetics="self-consistent"` iterates: the island's inductive EMF
gives a new potential, whose charges give new currents, until $\omega^2$ is stationary (fundamental mode only). The
ground is treated as an electrical equipotential throughout, while its currents count in $\tilde U$. That
approximation limits the self-consistent result to about $10^{-5}$ for a shorted line, so `"first-order"` is the
recommended setting. The two agree to $10^{-5}$ for the resonators tested. The kinetic-inductance fraction of
material $m$ is $\alpha_m = E_m/\tilde U$, and the geometric fraction is $1 - \sum_m\alpha_m$. The identity
$\alpha_m = -2\,\partial\ln f/\partial\ln L_{s,m}$ holds exactly for the first-order estimate when one material
changes (the envelope theorem), and to $2\times10^{-4}$ for the self-consistent one on a hybrid resonator.

**Charging current (Darwin term).** The longitudinal part of the current drives displacement currents in the vacuum
and the substrate, which reduce its magnetic energy to $\gamma = (1 + \varepsilon_r^2)/(1 + \varepsilon_r)^2$ times
the free-space value. That part is fixed by the charges, so the correction is a constant, $(\gamma - 1)E_L$ with
$E_L = -(\mu_0/4\pi)\sum_{ij}q_iq_j|r_i - r_j|$. For interdigitated-capacitor resonators it is about
$3\times10^{-7}$ of $\tilde U$; it can matter for pad-like electrodes.

**Ground rings.** Whether the ground can carry a net current around the resonator is a question of topology. When
the cutout opens into the feedline's slot, as in strongly coupled designs (the default of `shapes.lekid`), the
cutout belongs to the exterior and no circulation is possible. When the ground encloses the resonator
(`shapes.lekid(closed_cutout=True)`), the cutout is a hole. The ring then carries a circulating current fixed by zero
fluxoid: about 5 % of the inductor current for the default resonator at 10 pH/sq. The two sides of the ring carry
equal and opposite currents, and the fluxoid around the hole vanishes to $10^{-11}$. Its effect on $\alpha$ is small
there (6×10⁻⁴), because the meander's alternating legs thread little net flux through the ring and a 10 pH/sq ring
screens weakly. It grows for grounds with a short Pearl length. Trapped flux, which would change the fluxoid, is not
modelled.

**Window edges.** By default every conductor is made neutral: the small net charge of the ground (from field lines
escaping past a truncated ground plane) and the feedline's coupling charge are removed uniformly, and window edges
are ordinary metal edges. `InductanceSolver(window_exchange=True)` instead lets metal at the window edge exchange
current with an ideal reservoir. That is wrong for metal that simply ends there, because return currents can
short-circuit outside the window at no inductive cost.

**Bridges and crossovers.** Airbridges and feedline crossovers are straps of metal above the plane that join two
ground contacts without touching what they pass over (`em.Bridge`, built from strap and contact polygons by
`em.find_bridges` and given to `Layout(bridges=...)`). The solver works in one plane, so a strap cannot be drawn on a
metal layer: there it would short the feedline or a coupling bar to ground. Instead each bridge carries one current
$I_b$, which leaves the plane uniformly over its contact $a$ and returns over contact $b$, so the planar current obeys
$\nabla\cdot I_p = q - \sum_b I_b(w_{a,b} - w_{b,b})$, with $w$ the contacts' injection weights. Its energy is

$$
\tilde U = \sum_f L_{k,f}I_f^2 + (I_p + I_o)^\mathsf{T}M(I_p + I_o) - 2I_p^\mathsf{T}\Delta_z I_o + \sum_b L_{k,b}I_b^2 .
$$

- **Kinetic inductance.** $L_{k,b}$ is a lumped series element: $n_\square L_s$ of the strap's material (counted in
  that material's α and rescaled with its $L_s$), or a fixed value, for example zero for a thick aluminium bridge.
  `find_bridges` counts the squares between the facing edges of the two contacts.
- **Magnetic interaction.** $I_o$ is the strap's current as a uniform sheet current along its footprint, between the
  two contacts' centres. With other straps at the same height, its partial inductance is the in-plane one. With the
  planar currents, it is the in-plane one minus $\Delta_z$: the cell integral of $1/\rho - 1/\sqrt{\rho^2 + z^2}$ in
  closed form, for a strap at height $z$. That correction falls off as $z^2/2\rho^3$, so it is applied on a patch
  of radius $50z$ around each strap, without another FFT.
- **Conductors and loops.** Conductors joined by bridges are made neutral together, and the bridges carry the net
  charge between them (minimum-norm solution of the conductor–bridge incidence). Every bridge whose ends are already
  connected, in the plane or through other bridges, closes a loop. Each loop adds one unknown to the stream function,
  with the kinetic-only planar current that closes it. Those completions are gradients of a potential, so they are
  orthogonal, in the kinetic inner product, to every divergence-free planar current. A block preconditioner (the
  existing factorisation plus a small dense block for the loops) therefore stays nearly exact.
- **Not modelled.** The strap's capacitance is ignored, which is about 1 fF for a 10 µm wide crossover 1 µm above a
  10 µm wide feedline. So are the vertical current in its legs, and quasiparticle response or trapping in the strap.

The checks: the current divides between a strip and a bridge as their kinetic inductances; a bridge of huge
inductance reproduces no bridge; a bridge in the plane reproduces a drawn strip of the same footprint to 2 %; the
operator is symmetric and the solution minimises the energy; and without bridges the results are unchanged. A strap
across the open cutout of `shapes.lekid()` (its broken lower ground) raises the inductive $Q_c$ with the grounds
free from 40 000 to 75 000 at 1 nH, 460 000 at 100 pH, and 2 000 000 at zero kinetic inductance.

**Validation.** The test suite checks:

- **Quarter-wave CPW resonator** with ground kinetic inductance and screening, against the 1-D thin-film line
  $L' = L'_k + L'_\mathrm{geo}$. The agreement after Richardson is 0.13 % at 10 pH/sq ($\alpha$ = 0.68) and 0.3 % at
  1 pH/sq ($\alpha$ = 0.23).
- **Long strip with uniform current** against the zero-thickness formula $(\mu_0\ell/2\pi)(\ln(2\ell/w) + 1/2)$:
  0.4 %, 0.16 % and 0.09 % at $h$ = 1, 0.5 and 0.25 µm.
- **Closed ground ring:** zero fluxoid and a balanced circulating current.
- **Charge dipole:** the analytic Darwin energy.
- **Energy split** between two materials in series.
- **Hellmann–Feynman** identities above.

For the default lumped-element resonator of `shapes.lekid` at 10 pH/sq, the geometric inductance is 9 % of the
kinetic and lowers the frequency by 4 %.

## Response to quasiparticles and pulse maps

**Where a photon counts.** Quasiparticles change the sheet impedance locally. To first order, the resonance shifts by
the inductive energy each cell carries:

$$
\frac{\delta f}{f} = -\frac12\sum_r \frac{\delta L_s}{L_s}(r)\,w(r),\qquad
\delta\!\left(\frac1Q\right) = \sum_r \frac{\delta R_s}{\omega L_s}(r)\,w(r),
$$

with $w(r) = e_\mathrm{kin}(r)/\tilde U$ the cell's kinetic energy over the mode's total inductive energy, so that
$\sum_r w = \alpha$ of the responding films. In the local thin-film limit $\delta L_s/L_s = S_2x_\mathrm{qp}$ and
$\delta R_s/\omega L_s = S_1x_\mathrm{qp}$, with $x_\mathrm{qp} = n_\mathrm{qp}/2N_0\Delta_0$ and $S_1$, $S_2$ from
[`mb_response`](mattis-bardeen.md) ([Gao et al. 2008](../references.md#gao2008thesis)). One quasiparticle in a cell
of area $A$ and film thickness $t$ therefore shifts the resonance by

$$
\frac{d(\delta f/f)}{dN} = -\frac{S_2\,w}{4N_0\Delta_0At},\qquad
\frac{d(\delta(1/Q))}{dN} = \frac{S_1\,w}{2N_0\Delta_0At}.
$$

Spread uniformly over the film, these sum to the standard $\delta f/f = -\tfrac12\alpha S_2x_\mathrm{qp}$ (a test).
`em.response_map(mode, films)` returns these maps for the films listed in `films`. For a hybrid resonator, list only
the low-gap film: its weights add up to the active kinetic-inductance fraction. A `FilmResponse` holds a film's
thickness, $N_0$, $\Delta_0$, $S_1$ and $S_2$, and `FilmResponse.from_temperature` evaluates $S_1$ and $S_2$ for
thermal-shaped quasiparticles.

**Pulse shapes for every absorption point.** A photon of energy $E$ absorbed at $r_0$ creates $N = \eta E/\Delta_0$
quasiparticles ($\eta\approx0.57$), which diffuse in the film (diffusion constant $D$, no flux through its edges) and
are lost at a uniform rate $1/\tau$. With $q$ the per-cell responsivity above and $L$ the finite-volume Laplacian of the
film,

$$
R(t;r_0) = N e^{-t/\tau}\,q^\mathsf{T}e^{-DtL}\delta_{r_0} = N e^{-t/\tau}\,\big[e^{-DtL}q\big](r_0).
$$

$L$ is symmetric, so evolving the responsivity map once (the adjoint problem) gives the pulse for every absorption
point. `em.PulseMap` computes $e^{-sL}q$ with the shift-and-invert Lanczos method
([van den Eshof & Hochbruck 2006](../references.md#eshof2006)):

- **Basis.** One sparse factorisation of $I + \gamma L$ builds an orthonormal basis of 100–250 vectors and a small
  tridiagonal matrix. The exponential is then evaluated in it for any $s = Dt$.
- **Accuracy.** It is uniform over several decades of time and independent of the mesh, and is checked a posteriori
  by enlarging the basis.
- **Cost of the outputs.** The pulse at a point, a snapshot of all points at one time, the matched-filter amplitude
  of every point, and the amplitude histogram for uniform illumination (`amplitude_histogram`, the prediction for a
  device illuminated without a microlens) are then small matrix products.

Building the map takes 0.1–0.3 s for a 250 µm resonator at $h$ = 1–0.5 µm.

By default the diffusion domain is the part of the responding films that touches the island. A ground plane of the
same film around a floating resonator cannot exchange quasiparticles with it, and its own response is small. The
tests check the Krylov exponential against a dense matrix exponential, the adjoint pulse against forward diffusion
from a point, a strip against the exact Neumann series for 1-D diffusion, and conservation: at late times the
response tends to the island average.

**The current along an inductor is not quite uniform.** The inductor's own capacitance draws charging current along
it, so it behaves as a short transmission line, and the current, and with it the response, varies from one end to
the other. For a doubled meander, a two-wire line shorted at its far end, the current falls from the joined end to
the terminals roughly as $\cos\beta\ell$, with $\beta\ell \propto f\ell\sqrt{L'C'}$: high sheet inductance, close strands
and long lines make it grow. Typical array inductors (a 40 µm doubled meander at 10 pH/sq and 4.4 GHz) vary by about
4 % in current; a 0.5 mm doubled meander at 18 pH/sq and 5 GHz by 13 %. Corners add local crowding. Both set a floor on
the energy resolution of devices illuminated over the whole inductor.

The model is linear. Not included yet: energy-dependent diffusion during relaxation (Kaplan et al.),
density-dependent recombination near the hot spot, and the readout's own response time (the resonator ring-down,
about $Q_r/\pi f_r$).

### Trapping in hybrid resonators

A hybrid resonator joins a low-gap film L (the inductor) to a high-gap film H (capacitor, contacts). A photon
absorbed in H makes $N_H = \eta E/\Delta_H$ quasiparticles there; if they reach the inductor, they produce a pulse
from a photon that hit the "insensitive" metal. This is the physics of position-sensitive strip detectors, a Ta
absorber between Al resonators ([Mazin et al. 2006](../references.md#mazin2006)). `em.TrappingPulseMap` follows the
quasiparticles:

- **Two populations.** Quasiparticles in H and in L, counted per cell, diffuse in their own film ($D_H$, $D_L$) and
  are lost at their own rates ($1/\tau_H$, $1/\tau_L$). In an overlap both films are present (`layers=`), and both
  populations live there.
- **Contacts.** Where the films touch, an H quasiparticle crosses into L at the rate $1/(t_H/v_t + t_H^2/2D_H)$, with
  $v_t$ the interface transmission velocity (infinite by default, a clean contact) and $t_H$ the H thickness. In L it
  relaxes and comes out as $g$ quasiparticles. The contacts are the overlaps, or only the cells of a via layer
  (`contacts="via"`) when the process opens the resist between the films in vias; an overlap without a via, such as
  an air bridge, passes nothing. Films drawn side by side touch across their common edge, at the rate
  $1/(h(h/2D_H + 1/v_t))$: diffusion to the face in series with the interface.
- **Confinement.** Quasiparticles in L sit below $\Delta_H$ and cannot cross back
  ([Booth 1987](../references.md#booth1987)). They are reflected at L|H boundaries and stay in their segment of L.
- **Gain.** A quasiparticle that enters L near $\Delta_H$ relaxes to $\Delta_L$. Its phonons can break further pairs
  only if $\Delta_H > 3\Delta_L$, and energy conservation bounds the gain by $\Delta_H/\Delta_L$ (Booth 1987); phonons
  that escape into the substrate during the cascade lower it ([Kozorezov et al. 2000](../references.md#kozorezov2000)).
  So $1 \le g \le \Delta_H/\Delta_L$, and $g$ is best fitted, like $D$ and $\tau$.
- **Response.** Each population responds with its film's $S_2/4N_0\Delta_0At$ times its share of the cell's inductive
  energy. In an overlap the two films carry the current in parallel, film f holding $L_\mathrm{other}/(L_H + L_L)$ of
  it.

The populations obey $dN/dt = -BN$ with a sparse rate matrix that is not symmetric, because transfer runs one way. The
pulse from every absorption point again follows from one adjoint solve, $e^{-B^\mathsf{T}t}q$, computed by
shift-and-invert Arnoldi (one factorisation of $I + \gamma B^\mathsf{T}$, checked a posteriori by enlarging the basis;
about 0.5 s for a 250 µm resonator at 1 µm). `trapped_quasiparticles()` gives, from one steady-state solve, the
number of L quasiparticles produced per quasiparticle created in each cell. A photon makes $\eta E/\Delta$
quasiparticles of the film that absorbs it, so pass `photon_energy` to `pulse`, `filtered_amplitude` or
`amplitude_histogram` to compare absorptions in the two films.

**Scales.** Near the gap edge, quasiparticles diffuse at roughly 0.1–0.3 of the normal-state
$D_N = 1/(2e^2N_0\rho_n)$, which is about 0.5–1 cm²/s for NbN, NbTiN or TiN. With a lifetime of 1 µs in such a film,
the diffusion length $\sqrt{D_H\tau_H}$ is a few µm: only metal within a few µm of a contact feeds the trap, and the
bulk of a capacitor stays dark. Lifetimes in high-gap films are poorly known, so $\tau_H$ is a fit parameter.

**Tests.** The steady-state trapping probability of a strip of length $\ell$ with the contact at one end,
$\cosh((\ell - x)/\lambda)/[\cosh(\ell/\lambda) + (D/\lambda v_t)\sinh(\ell/\lambda)]$ with $\lambda = \sqrt{D\tau}$, for a
transparent and a resistive interface (to 0.2 % at $h = \lambda/30$); conservation of quasiparticles at $g = 1$
without loss; the adjoint pulses against a dense forward exponential, for absorptions in either film, with and
without vias; the transfer rate in a uniform overlap; and the plain pulse map when only one film is present.

**Limits of the model.**

- It is linear. Recombination is quadratic in density, which matters near the hot spot of an optical photon in a
  small volume and when a small trap concentrates quasiparticles.
- One-way transfer assumes that a quasiparticle entering L relaxes below $\Delta_H$ before it can diffuse back into H.
  That holds for large gap ratios and L features wider than the relaxation length; it is doubtful for gap ratios near
  3 (TiN/Al) or narrow L lines bounded by H on both sides.
- Overlaps are two separate films. The proximity effect gives a bilayer an intermediate gap, which weakens the trap;
  it is a later refinement, as is energy-dependent diffusion.
- Thermal release from L back into H is left out; it matters only when $\Delta_H - \Delta_L$ is within 10–20 $k_BT$.

## Kinetic-inductance fractions

Let the mode's branch currents be $I$, its inductive energy $U_L = I^\mathsf{T}(L_k + M)I$ (kinetic plus magnetic) and
the kinetic energy carried by material $m$ be $E_m = I^\mathsf{T}L_{k,m}I$. The kinetic-inductance fraction of
material $m$ is

$$
\alpha_m = \frac{E_m}{U_L} = -2\,\frac{\partial\ln f_r}{\partial\ln L_{s,m}}.
$$

The second equality follows from the Hellmann–Feynman theorem applied to the generalized eigenproblem of the
resonance. It holds exactly with the magnetic inductance included, because $M$ does not depend on $L_s$. The total
fraction is $\alpha = \sum_m\alpha_m$, and $1 - \alpha$ is the geometric fraction. With magnetics the sum runs over
every material that carries current, the ground's included. In a hybrid resonator, the **active** fraction is
$\alpha_m$ of the low-gap material alone. Quasiparticles in that material change its $L_s$,
while the high-gap metal only dilutes the response. On the grid, a face between cells of different materials carries
the two half-cells in series, $G = \ell/(L_a d_a/2 + L_b d_b/2)$, and its kinetic energy splits between the materials
in proportion to $L_a d_a$ and $L_b d_b$.

??? note "Derivation (D3)"
    `docs/derivations/em_d3_face_conductance_hellmann_feynman.py` checks the face conductance and its energy split, the
    Hellmann–Feynman derivative for a symmetric generalized eigenproblem, and $\alpha_m = -2\,\partial\ln f/\partial\ln
    L_{s,m}$ by finite differences on a random two-material network with magnetic coupling, to $10^{-15}$.

## Coupling quality factor

A resonator couples to a feedline of impedance $Z_0$, matched in both directions, through two mechanisms:

- **Capacitive:** the charge $q_\mathrm{fl}$ its mode induces on the grounded feedline centre conductor. This injects
  a shunt current $j\omega q_\mathrm{fl}$.
- **Inductive:** the flux $\Phi_\mathrm{fl}$ its current links into the feedline circuit (the centre conductor and its
  return in the ground). This adds a series EMF $j\omega\Phi_\mathrm{fl}$.

With the mode normalised so that $c = \phi^\mathsf{T}C\phi$ is twice its peak electric energy,

$$
\frac{1}{Q_c} = \frac{\omega}{2c}\left(Z_0\,q_\mathrm{fl}^2 + \frac{\Phi_\mathrm{fl}^2}{Z_0}\right).
$$

The powers radiated by the two sources add for any relative phase. In a resonator mode the induced charge follows the
voltage and the linked flux follows the current, 90° apart, so the emission into the two directions is equal. This is
the "effective coupling capacitance" idea made exact, together with its magnetic dual. For a lumped resonator the
formula reduces to the familiar $Q_c = 2(C + C_c)/\omega C_c^2Z_0$ and $Q_c = 2LZ_0/\omega M^2$.

**Is a quasi-static calculation enough?** The coupling region is a few hundred micrometres long, while the wavelength
on the feedline is centimetres, so the fields that couple the resonator to the line are near fields. They are
quasi-static to order $(ka)^2$, about 1 %. The line's wave nature enters only through $Z_0$, analytically.

**How it is computed.** `em.coupling_q(mode)` takes a mode solved on a layout whose feedline crosses the window from
one edge to the opposite one (`classify(..., feedline_seed=...)`):

- $q_\mathrm{fl}$ is the feedline charge from the method of moments, with the feedline held at zero potential.
- $\Phi_\mathrm{fl}$ follows by reciprocity. A 1 A line current is driven along the feedline: it enters at one window
  edge and leaves at the other, with the cross-section profile of a uniform line, and returns in the ground. The flux is
  then $\Phi_\mathrm{fl} = \omega\,I_\mathrm{mode}^\mathsf{T}(L_k + M)\,i_\mathrm{line}$, with the mode's currents on
  all metal ($L_k$ the kinetic and $M$ the partial magnetic inductances). The mode's currents minimise the energy for
  the mode's charges, so this does not depend on how the line current is completed inside the window: only its
  profile where it enters and leaves matters (checked to $10^{-11}$ in the tests).
- $Z_0$, the profile, and the phase velocity come from the feedline's cross-section at the window edge, with the thin-film
  line solver of `models.cpw` for $L'$ and $C' = \varepsilon_\mathrm{eff}\mu_0\varepsilon_0/L'_\mathrm{geo}$ (exact for
  a TEM line on a semi-infinite substrate). Pass `Z0=` to use a known line impedance instead, for example the port
  impedance of a simulation whose box is much shorter than a wavelength.

Use a mode solved with `magnetics`: its currents on the ground and the feedline are part of the flux. For a
kinetic-only mode, `coupling_q` computes those currents for the mode's charges.

**Where the return current flows.** The inductive part depends on where the feedline's return current can flow, and
that is partly set outside the window. `coupling_q` offers two cases:

- **Grounds tied** (`ground="tied"`, the default). The grounds on the two sides of the feedline are shorted to each
  other at the window edge by an ideal conductor, as by the walls of an electromagnetic simulator's box when both
  grounds touch them, or by crossovers over the feedline on a chip. The return current takes whatever path costs
  least, and the mode's own ground currents can circulate through the tie. The mode's currents are computed with the
  ground joined at the window edge (`window_exchange="ground"`, recomputed by `coupling_q` if the mode was solved
  otherwise); they are then stationary for any return path (checked to $10^{-9}$), and the line current is driven on
  the centre strip alone.
- **Grounds free** (`ground="free"`). Each piece of ground carries the share of the return current that the uniform
  line's cross-section gives it at the window edge, and the pieces cannot exchange current. This describes a single
  resonator on a long line whose grounds are joined only far away. If the coupler cuts one of the feedline's grounds,
  or a narrow ground strip separates the resonator from the feedline, that ground's share of the return detours
  around the resonator and the inductive coupling becomes very strong.

With the grounds tied, the window edge is where they are shorted, so choose the window to match: the simulator's box,
or the spacing of the crossovers. With the grounds free, include ground at least as wide as the resonator on every
side and check by enlarging it. As the window grows, the two converge: for `em.shapes.lekid()` the inductive $Q_c$
is 120 000 (tied) and 40 000 (free) with 40 µm of ground around the cutout, and 61 000 and 54 000 with 640 µm. The
capacitive part does not depend on the ground treatment, and converges at first order in the cell size like the
frequency (9 % between $h$ = 2 and 1 µm for a 4 µm coupling gap). The length of feedline beyond the resonator matters
little (2 %).

**Crossovers and straps in arrays.** Rather than tying the grounds at the window edge, an array's crossovers and
the straps that bridge a ground strip over a coupling bar can be put in the layout as bridges
(see [Bridges and crossovers](#magnetic-inductance)). The ground pieces they join then count as one conductor for the
line's return current, and the return can pass through them at the cost of their kinetic and geometric inductance.
With the grounds free and the crossovers in the window, the remaining assumption is only where the return enters and
leaves at the window edge.

**The inductive coupling is often the larger one.** In `em.shapes.lekid()` (10 pH/sq, a 4 µm gap between the
coupling bar and the feedline, 40 µm of ground) the capacitive part alone gives $Q_c \approx 2.4\times10^5$, but the
total is $8.0\times10^4$ with the grounds tied and $3.4\times10^4$ with them free. All fingers of an interdigitated
capacitor carry current in the same direction, so the capacitor as a whole carries the resonator's full current,
opposite to the inductor's net current (a doubled meander, `lekid(double_meander=True)`, has no net current, but the
capacitor's loop remains). When the cutout opens into the feedline's slot and the grounds are free, the return current
in the near ground also has to run around the bottom of the cutout: the resonator then sits inside the feedline
circuit. Closing the cutout with a 4 µm ground strip (`lekid(closed_cutout=True)`) weakens the inductive coupling
three to five times. Leaving out the inductive term can therefore overestimate $Q_c$ several times.

The same physics limits what any single-resonator calculation can predict. Measured $Q_c$ in an array is also changed
by hybridisation with neighbouring resonators on the same feedline, and by standing waves from impedance mismatches
along it. The calculation predicts the bare, single-resonator value, as a single-resonator electromagnetic simulation
does.

**Comparison with full-wave simulations.** Two families of Sonnet simulations, both with the ground shorted to the
box walls and 50 Ω ports, were compared with the grounds tied, the simulation box as the window and $Z_0$ = 50 Ω:

| Family | Designs | Sonnet $Q_c$ | Computed / Sonnet |
|---|---|---|---|
| Hybrid lumped-element resonators: TiN capacitor, feedline and ground at 1.5 pH/sq, Hf meander at 18 pH/sq, on sapphire | 13: capacitor size, length, gap and shape of the coupling bar | 12 000–86 000 | 0.78–1.26 |
| Single-film array resonators at 10 pH/sq on sapphire: doubled meanders, a 1 µm ground strip between the resonator and the feedline's slot | 6 lumped-element, coupling plates of three lengths | 19 000–1 100 000 | 0.92–1.24 |
| The same array, quarter-wave CPW resonator shorted at one end | 1 | 20 000 | 0.74–0.76 |

Strongly coupled lumped-element designs, where the capacitive part dominates, come out 10–25 % high. The
resonance frequencies agreed to 0.1–0.2 % for the first family once both were extrapolated to zero cell size. For the
second, the simulations' mesh is not known; on a 0.5 µm grid the computed frequencies are within 0.4 % of Sonnet's
for six of the seven designs (3 % for the seventh). A calculation takes 5–50 s.

With the grounds free, the computed $Q_c$ of the array resonators is 2–5 times lower than Sonnet's: the 1 µm strip
is too inductive to carry its share of the return current, which then runs around each resonator. On a chip the
tied result is the better guide for such arrays, whose grounds are tied by crossovers: along a row of cells, the
return current then avoids a ground whose path detours through every cell.

!!! warning "Accuracy"
    Treat $Q_c$ as accurate to about 30 % for geometries like those compared, with the grounds tied. The free
    treatment has not been confirmed by a full-wave simulation or a measurement; it is meant for a single resonator
    on a long uniform line, where the return current's split between the grounds is fixed far away.

??? note "Derivation (D1)"
    `docs/derivations/em_d1_qc.py` solves the matched line driven by a shunt current and a series EMF, checks that the
    radiated powers add and when the emission is symmetric, derives $1/Q_c$ from energy balance, and recovers both
    lumped limits from the exact circuits.

## Loaded feedlines

A feedline that runs past an array of resonators is a loaded line: coupling bars, floating resonator islands, ground
strips and crossovers change its inductance and capacitance per length from period to period. Away from the
resonances these changes set the line's impedance and phase velocity, and an uneven loading along the line gives
standing waves (ripple in $|S_{21}|$) and impedance steps at the ends of the array.
`em.loaded_line_parameters(regions, substrate, period)` splits a window that the feedline crosses into periods along
the line and returns, for each period, a series inductance $L$ and a shunt capacitance $C$. From them it gives
$Z = \sqrt{L/C}$ and $v = p/\sqrt{LC}$, with $p$ the period.

**Capacitance.** The feedline is held at 1 V and the ground at 0. The charge on the feedline cells, summed over a
period, is $C$. Resonator islands are floating conductors. Below their resonances they carry no net charge and take
the potential that this requires. One solve with the islands grounded gives the surface charge $\sigma_0$, and one
solve per island at 1 V gives $\sigma_i$. The island charges $Q_{ij}$ then fix the floating potentials
$x = -Q^{-1}Q_0$, and $\sigma = \sigma_0 + \sum_i x_i\sigma_i$. The capacitance with the islands grounded is returned
as well (`C_grounded`). Islands that touch the ground or the feedline are not floating.

**Inductance.** A 1 A current enters at one window edge with the thin-film profile of the feedline's cross-section
(as for $Q_c$, with each ground piece carrying its share of the return) and leaves at the other edge.
`InductanceSolver.complete` adds the divergence-free current that minimises the energy, including the current in
the bridges' straps. `InductanceSolver.energy_map` then splits the energy between the cells and the bridges. Each
cell gets its kinetic energy and half the magnetic energy $I_f(MI)_f$ of each of its faces, and each bridge gets its
own kinetic and magnetic energy. A bridge's energy is counted in the period that holds its strap's centre. The energy
summed over a period is $L$ (in the solver's convention $U = LI^2$). Because each face's magnetic term includes its
interaction with all other currents, the per-period values add up to the total energy, and a uniform line gives
$L'p$ in every period.

**Approximations.**

- The fields are quasi-static: the period must be much shorter than a wavelength.
- The resonators are off resonance. Near a resonance a resonator is a frequency-dependent shunt load, which this
  calculation does not include.
- Floating and grounded islands bracket the loading. Floating is the off-resonance case; grounded is the limit of
  large island capacitance.
- Grounds joined only inside the window exchange current only through their bridges.
- The window edges cut the line. The first and last periods see the open ends of the feedline in the electrostatics
  and the imposed current profile in the magnetics, so they are flagged as not `interior`.

**Practical points.**

- The grid lines must follow the layout's lattice, including a half-cell origin offset when edges sit at half-integer
  coordinates. Otherwise edge cells are half covered and dropped, and narrow fingers can short.
- Put the window edges where the line is uniform, between bridges. A strap cut by the edge is dropped, which can leave
  a piece of ground that enters the window and does not leave it.
- Each window edge needs a run of ground beside the feedline, for the cross-section.
- The cost is one capacitance solve per floating island, plus one inductance solve.

**Validation** (unit tests, `tests/unit/test_em_line.py`):

- **Uniform CPW:** interior periods reproduce the cross-section's $L'p$ to 0.2 %, 0.05 % and 0.02 % at
  $h$ = 2, 1 and 0.5 µm. The method-of-moments $C$ is 4.2 %, 1.6 % and 0.3 % below the cross-section's.
- **Line along y:** gives the same numbers as the same line along x.
- **Islands:** floating islands give a $C$ between the bare line and the grounded islands, and the loading is the
  same in every interior period.
- **Crossovers:** crossovers between grounds that a set-back section makes unequal lower $L$ monotonically as their
  kinetic inductance falls to zero. With a very large kinetic inductance they change nothing. The slope
  $\mathrm{d}L/\mathrm{d}L_b$ equals $\sum I_b^2$, as stationarity requires.

In a prototype study of a lumped-element array, three things held:

- The per-period $C$ was linear in the coupling bar's outline and area, with a residual rms of 0.05–0.3 fF.
- $L$ did not depend on the coupler.
- A period with a crossover could not be told apart from one without.

**Transmission.** `models.cascade_s_parameters(f, line.Z, line.period, line.phase_velocity)` multiplies the lossless
ABCD matrices of the periods and returns the S-parameters between real port impedances. For an array, build the
per-period $Z$ and $v$ along the feedline route, for example from a fit of $C$ to the coupler dimensions, and cascade
them. The mean loading sets one impedance step at each end of the array; the ordering of the loads along the line
sets the ripple in between. Tutorial 9 works through an example.

**Screening a placement.** To first order (single reflections) the line reflects
$\Gamma_1(f) = \sum_k r_k e^{-2j\omega\tau_k}$, where $r_k = (Z_{k+1} - Z_k)/(Z_{k+1} + Z_k)$ is the reflection of
the step between rows $k$ and $k+1$ and $\tau_k$ is its delay from the input. This is a Fourier transform of the
steps along the line, so a variation of $\ln Z$ with period $\Lambda$ reflects at its Bragg frequency $v/2\Lambda$.

`models.reflection_screen(f, Z, length, v)` compares $|\Gamma_1|^2$ of a placement with its average over all orders
of the same rows. That average has a closed form (`models.random_order_reflection`):

$$
\langle|\Gamma_1|^2\rangle = \frac1n\sum_b q_b + \frac{2}{n(n-1)}\sum_b \left(q_b - C_b^2\right)\cos 2\omega d_b,
$$

with $g(a,b) = \tanh\tfrac12(\ln Z_b - \ln Z_a)$ the reflection of a step from row $a$ to row $b$,
$q_b = \sum_a g(a,b)^2$, $C_b = \sum_a g(a,b)$, and $d_b$ the delay of row $b$.

- The first term is the steps on their own.
- The second is pairs of neighbouring steps, which share a row.
- Steps with no row in common average to zero, because exchanging the two rows of one step flips its sign.

The result is exact for rows of equal delay. It is within about 2 % of a Monte Carlo average when the velocity varies
by ±11 % with the loading. It depends only on the set of rows, so a frequency plan needs it once for all its
placements. Its `ratio(f_min, f_max)` is the reflected power in a band relative to a random order: one number
per candidate layout, at a fraction of a second each. `contributions(f0)` gives every step's share of $\Gamma_1$
at one frequency, with its position along the line, to find the sections behind a dip.

- **Accuracy:** a path back to the input has an odd number of reflections, so $\Gamma_1$ differs from $S_{11}$ only
  at third order. The relative error is about $|\Gamma_1|^2$: a few per cent up to $|\Gamma_1| \approx 0.3$.
  Beyond that it still locates a dip but overstates its depth.
- **What the ratio measures:** reflected power integrated over the band, not the depth of the worst dip. A dip at
  the band edge can score low and still ripple. Screen to rule placements out, and cascade the ones that remain.

## Limitations

- Films are zero-thickness sheets. Thickness enters only through the sheet impedance (and, later, a first-order
  sidewall-capacitance correction).
- The grid is uniform. Resonator edges must fall on grid lines; layouts drawn off-lattice need a finer grid or
  snapping, with the frequency shift that snapping implies.
- Fields are quasi-static to Darwin order: radiation and box modes are not modelled.
- Not yet included: finite substrate thickness and the sample box (the substrate is semi-infinite and the magnetic
  field unbounded); film thickness in the capacitance (sidewall fringing).
- With magnetics, the ground is an electrical equipotential: its currents and their energy are included, but not the
  small potential differences they produce along it.
- Bridges are single lumped currents with the field of a uniform strap; their capacitance and the current in their
  legs are neglected.
- $Q_c$ assumes a coupling region much shorter than the wavelength on the feedline (the phase of the line wave across
  it is neglected) and a uniform, matched line beyond the window.
- Loaded-line parameters are quasi-static and off resonance: the resonators are not frequency-dependent loads in the
  cascade yet.

## In the code

| Module | Contents |
|---|---|
| `mkidtools.models.cpw` | Conformal-map CPW $C'$ and $L'_\mathrm{geo}$, thin-film line inductance, uniaxial substrates, $Z_0$, phase velocity, quarter-wave frequency |
| `mkidtools.em.layout` | `Layout` (GDSII input/output), `Material`, `MaterialMap`, `Bridge` and `find_bridges` (straps above the plane) |
| `mkidtools.em.grid` | `Grid`, `detect_lattice`, `coverage`, `rasterize`, `classify` and `Regions` |
| `mkidtools.em.shapes` | Parametric layouts: strip, plate, washer, CPW line, quarter-wave CPW resonator, lumped-element resonator (single-material or hybrid, single or doubled meander, open or closed cutout) |
| `mkidtools.em.kinetic` | `kinetic_operator` (finite-volume stiffness $K$), `terminal_inductance` (squares between two terminals) |
| `mkidtools.em.electrostatics` | `Substrate`, `CapacitanceSolver` (FFT method of moments) |
| `mkidtools.em.magnetostatics` | `InductanceSolver` (energy-minimising currents on all metal, partial inductances by FFT, Darwin term, bridges), `CurrentSolution` |
| `mkidtools.em._bridges` | Bridge bookkeeping for the inductance solve: conductor groups, transfer currents, loops, strap overlays and their height correction |
| `mkidtools.em.response` | `FilmResponse`, `response_map`, `ResponseMap` (response per quasiparticle in each cell) |
| `mkidtools.em.diffusion` | `PulseMap` (pulses, snapshots, filter amplitudes, amplitude histograms), `diffusion_laplacian`, `normal_state_diffusion` |
| `mkidtools.em.trapping` | `TrappingPulseMap` (pulses in hybrid resonators with trapping), `FilmTransport`, `trapping_rates` |
| `mkidtools.em.mode` | `ModeSolver`, `ModeResult`, `solve_layout`, `infer_sheet_inductance`, `richardson` |
| `mkidtools.em.coupling` | `coupling_q` and `CouplingResult` (coupling quality factor), `feedline_cross_section` (feedline $Z_0$ and current profile) |
| `mkidtools.em.line` | `loaded_line_parameters` and `LoadedLine` (per-period $L$, $C$, $Z$ and $v$ of a loaded feedline) |
| `mkidtools.models.transmission_line` | Lossless ABCD cascades and S-parameters between real port impedances; first-order reflection, the placement screen (`reflection_screen`) and the random-order average (`random_order_reflection`) |
| `mkidtools.em._kernels` | Cell integral of 1/r (exact near, multipole far) and the preconditioner symbol |
| `mkidtools.em._ops` | FFT convolution and preconditioned conjugate gradients behind the backend boundary (multithreaded FFTs; a GPU backend can replace this module) |
| `docs/derivations/em_d1..d3` | Computer-algebra checks of the coupling quality factor, the charging-current magnetic energy and the kinetic-inductance fractions |

## References

[Pearl 1964](../references.md#pearl1964), [Ghione & Naldi 1984](../references.md#ghione1984),
[Simons 2001](../references.md#simons2001), [Clem 2013](../references.md#clem2013),
[Jaycox & Ketchen 1981](../references.md#jaycox1981), [Saad 2003](../references.md#saad2003),
[Gao 2008](../references.md#gao2008thesis), [Zmuidzinas 2012](../references.md#zmuidzinas2012),
[Pozar 2011](../references.md#pozar2011), [Frickey 1994](../references.md#frickey1994),
[van den Eshof & Hochbruck 2006](../references.md#eshof2006), [Kaplan 1976](../references.md#kaplan1976).
