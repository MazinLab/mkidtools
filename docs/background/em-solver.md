# Electromagnetics of planar resonators

This page explains the physics and numerics behind `mkidtools.em`, a quasi-static solver for thin-film
superconducting resonators, and the coplanar-waveguide (CPW) line models in `mkidtools.models.cpw`. The solver takes a
layout (a GDSII file or polygons generated in code) and a sheet kinetic inductance for each film. Its purpose is to
replace most electromagnetic simulations in two everyday tasks: estimating a film's surface impedance from measured
resonance frequencies, and designing resonators. Its outputs are the resonance frequency, the current density, the
kinetic-inductance fraction of each material, and the coupling quality factor.

!!! note "Status"
    The solver is being added in stages. This release contains the CPW line models, the geometry layer (layouts,
    materials, exact rasterisation, conductor classification, parametric test layouts) and the verified theory below.
    The mode solver (resonance frequency, current density and α), the magnetic (geometric) inductance, response and
    pulse maps versus photon absorption position, and the coupling quality factor follow in later releases; see the
    [changelog](../changelog.md).

## Which model to use

| Situation | Function | Outputs | Typical cost |
|---|---|---|---|
| Straight CPW, perfect screening | `cpw_capacitance_per_length`, `cpw_geometric_inductance_per_length` | $C'$, $L'_\mathrm{geo}$ (finite ground planes, finite or metal-backed substrate) | microseconds |
| Straight CPW or any set of parallel coplanar strips with kinetic inductance | `cpw_inductance_per_length`, `thin_film_line_inductance` | $L'$, its kinetic and magnetic parts, current distribution $K(x)$, for any Pearl length | ~10 ms |
| Arbitrary planar layout | `mkidtools.em` (geometry layer now; solver in later releases) | $f_r$, $K(x,y)$, $\alpha$ per material, $Q_c$ | seconds to minutes |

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
for $10^{-3} < \Lambda/a < 0.2$ at $k \approx 0.45$, so it is not provided.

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

## Kinetic-inductance fractions

Let the mode's branch currents be $I$, its inductive energy $U_L = I^\mathsf{T}(L_k + M)I$ (kinetic plus magnetic) and
the kinetic energy carried by material $m$ be $E_m = I^\mathsf{T}L_{k,m}I$. The kinetic-inductance fraction of
material $m$ is

$$
\alpha_m = \frac{E_m}{U_L} = -2\,\frac{\partial\ln f_r}{\partial\ln L_{s,m}}.
$$

The second equality follows from the Hellmann–Feynman theorem applied to the generalized eigenproblem of the
resonance. It holds exactly with the magnetic inductance included, because $M$ does not depend on $L_s$. The total
fraction is $\alpha = \sum_m\alpha_m$, and $1 - \alpha$ is the geometric fraction. In a hybrid resonator, the
**active** fraction is $\alpha_m$ of the low-gap material alone. Quasiparticles in that material change its $L_s$,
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
- **Inductive:** the flux $\Phi_\mathrm{fl}$ its current links into the feedline circuit. This adds a series EMF
  $j\omega\Phi_\mathrm{fl}$.

With the mode normalised so that $c = \phi^\mathsf{T}C\phi$ is twice its peak electric energy,

$$
\frac{1}{Q_c} = \frac{\omega}{2c}\left(Z_0\,q_\mathrm{fl}^2 + \frac{\Phi_\mathrm{fl}^2}{Z_0}\right).
$$

The powers radiated by the two sources add for any relative phase. In a resonator mode the induced charge follows the
voltage and the linked flux follows the current, 90° apart, so the emission into the two directions is equal. This is
the "effective coupling capacitance" idea made exact, together with its magnetic dual. Leaving out the inductive term
can overestimate $Q_c$ substantially even for a capacitively coupled design. For a lumped resonator the formula reduces
to the familiar $Q_c = 2(C + C_c)/\omega C_c^2Z_0$ and $Q_c = 2LZ_0/\omega M^2$.

The same physics limits what any single-resonator calculation can predict. Measured $Q_c$ in an array is also changed
by hybridisation with neighbouring resonators on the same feedline, and by standing waves from impedance mismatches
along it. The calculation predicts the bare, single-resonator value, as a single-resonator electromagnetic simulation
does.

??? note "Derivation (D1)"
    `docs/derivations/em_d1_qc.py` solves the matched line driven by a shunt current and a series EMF, checks that the
    radiated powers add and when the emission is symmetric, derives $1/Q_c$ from energy balance, and recovers both
    lumped limits from the exact circuits.

## Limitations

- Films are zero-thickness sheets. Thickness enters only through the sheet impedance (and, later, a first-order
  sidewall-capacitance correction).
- The grid is uniform. Resonator edges must fall on grid lines; layouts drawn off-lattice need a finer grid or
  snapping, with the frequency shift that snapping implies.
- Fields are quasi-static to Darwin order: radiation and box modes are not modelled.

## In the code

| Module | Contents |
|---|---|
| `mkidtools.models.cpw` | Conformal-map CPW $C'$ and $L'_\mathrm{geo}$, thin-film line inductance, uniaxial substrates, $Z_0$, phase velocity, quarter-wave frequency |
| `mkidtools.em.layout` | `Layout` (GDSII input/output), `Material`, `MaterialMap` |
| `mkidtools.em.grid` | `Grid`, `detect_lattice`, `coverage`, `rasterize`, `classify` and `Regions` |
| `mkidtools.em.shapes` | Parametric layouts: strip, plate, washer, CPW line, quarter-wave CPW resonator, lumped-element resonator (single-material or hybrid) |
| `mkidtools.em._ops` | FFT convolution and preconditioned conjugate gradients behind the backend boundary (multithreaded FFTs; a GPU backend can replace this module) |
| `docs/derivations/em_d1..d3` | Computer-algebra checks of the coupling quality factor, the charging-current magnetic energy and the kinetic-inductance fractions |

## References

[Pearl 1964](../references.md#pearl1964), [Ghione & Naldi 1984](../references.md#ghione1984),
[Simons 2001](../references.md#simons2001), [Clem 2013](../references.md#clem2013),
[Jaycox & Ketchen 1981](../references.md#jaycox1981), [Saad 2003](../references.md#saad2003),
[Zmuidzinas 2012](../references.md#zmuidzinas2012).
