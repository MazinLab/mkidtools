# Proximity effect and the Usadel equation

This page explains the physics and numerics behind the layered-film models (`mkidtools.models.usadel_multilayer`, `multilayer_conductivity` and `multilayer_kinetic_inductance`) and the single-film pair-breaking models (`usadel` and `usadel_conductivity`). Read it if you model a bilayer such as Al/Ti or a thin superconductor on a normal metal, if you want a gap edge that pair breaking has moved rather than a Dynes tail, or if you need the kinetic inductance and its current dependence from first principles. [Tutorial 6](../tutorials/06_proximity_bilayer.ipynb) works through an example.

## Which model to use

| Situation | Module | Outputs | Typical cost |
|---|---|---|---|
| Uniform film, BCS or Dynes broadening | `conductivity` ([Mattis–Bardeen](mattis-bardeen.md)) | $\sigma_1$, $\sigma_2$ | milliseconds |
| Uniform film with pair breaking $\alpha$ (displaced hard gap) | `usadel`, `usadel_conductivity` | $\Delta(T)$, $\Omega_\mathrm{g}$, DOS, $\sigma_1$, $\sigma_2$ | ~25 ms per $\sigma$, plus ~0.5 s per new $\alpha/\Delta$ |
| Layers coupled through interfaces; anything that varies through the thickness | `usadel_multilayer` | stack $T_\mathrm{c}$, $\Delta(z,T)$, minigap $E_\mathrm{g}$, DOS$(E,z)$, supercurrent, $L_\mathrm{k}$ | ~0.2 s per gap solve, 1–2 s per spectral solve |
| Conductivity and impedance of a stack | `multilayer_conductivity` | $\sigma(z,\omega)$, sheet and surface impedance, RF current profile | a few seconds per temperature |
| Current-dependent inductance of a stack | `multilayer_kinetic_inductance` | $J(Q)$, depairing current, $L(J)$, $n_\mathrm{KI}$ | several seconds |

A one-layer stack in `usadel_multilayer` reproduces `usadel` to $10^{-9}$ or better, so the multilayer solver contains the single-film model. The single-film modules exist because they are much faster inside a temperature-sweep fit.

## What the proximity effect is

Where a superconductor (S) touches a normal metal (N), an electron arriving from N with energy below the gap cannot enter S as a quasiparticle. It is Andreev-reflected as a hole, and a Cooper pair enters S. This correlates electrons and holes in N, so pair correlations leak into N over a few coherence lengths. In the other direction, S loses some pairing near the interface (the inverse proximity effect). Two quantities have to be kept apart:

- the **pair amplitude** $F$, the correlation itself, which is nonzero in N near the interface;
- the **pair potential** $\Delta = \lambda \times$ (pair amplitude), which needs an attractive coupling $\lambda$. In a normal metal $\lambda = 0$, so $\Delta = 0$ there even though $F \neq 0$.

Because the correlations are shared, the whole coupled stack has one quasiparticle spectrum with a hard **minigap** $E_\mathrm{g}$. It is smaller than the largest local $\Delta$, and below it the density of states (DOS) vanishes in every layer, including the normal one. A stack much thinner than the coherence length behaves like a single superconductor with an intermediate $T_\mathrm{c}$ (the Cooper limit). That is how bilayers are used to tune $T_\mathrm{c}$ for detectors. For an MKID the stack matters in three ways: the thermal quasiparticle response is activated at $E_\mathrm{g}$, not at a bulk gap; the kinetic inductance comes from the superfluid stiffness of all layers together; and the current is shared unevenly between layers.

## The Usadel equation

In the dirty limit (mean free path much shorter than the coherence length, the usual case for MKID films) electrons diffuse with diffusion constant $D$. The quasiclassical Green's function is then isotropic and obeys the Usadel equation, a nonlinear diffusion equation for the pair correlations. The code uses the **pair-angle** parametrization: the normal and anomalous Green's functions are $G = \cos\theta$ and $F = \sin\theta$, so the normalization $G^2 + F^2 = 1$ holds automatically. A normal metal far from any superconductor has $\theta = 0$; a BCS superconductor at $E = 0$ has $\theta = \pi/2$. The coordinate $z$ runs through the thickness, and each layer is uniform in its plane.

On the real energy axis the retarded pair angle $\theta(z; E)$ solves, in layer $i$,

$$\frac{\hbar D_i}{2}\,\theta'' + i\,(E + i\Gamma_i + i\eta)\sin\theta + \Delta(z)\cos\theta - (\alpha_i + \Gamma_{\mathrm{dep},i})\sin\theta\cos\theta = 0 .$$

On the imaginary axis ($E = i\varepsilon$, with Matsubara energies $\varepsilon_n = (2n+1)\pi k_\mathrm{B} T$) $\theta$ is real and

$$\frac{\hbar D_i}{2}\,\theta'' - (\varepsilon + \Gamma_i)\sin\theta + \Delta(z)\cos\theta - (\alpha_i + \Gamma_{\mathrm{dep},i})\sin\theta\cos\theta = 0 .$$

The terms:

- $(\hbar D/2)\,\theta''$: diffusion. It is the only term that couples different depths, and so it carries the proximity effect.
- $iE\sin\theta$ and $\Delta\cos\theta$: the energy and the local pair potential, which compete as in BCS theory.
- $\alpha_i$ (`Layer.alpha`, J): pair breaking by spin-flip scattering on magnetic impurities (Abrikosov–Gor'kov). It is zero for a clean BCS layer.
- $\Gamma_{\mathrm{dep},i} = \hbar D_i Q^2/2$: depairing by a uniform in-plane supercurrent (see [Supercurrent](#supercurrent-and-kinetic-inductance)).
- $\Gamma_i$ (`Layer.Gamma`, J): Dynes broadening, $E \to E + i\Gamma$. On the Matsubara axis it is $\varepsilon \to \varepsilon + \Gamma$, so it also enters the gap equation. $\eta$ is an optional extra broadening used only for the real-energy spectra (the `eta` argument of `solve_spectral` and `conductivity_profile`; default 0, the exact retarded limit).

Without gradients and with $\alpha = \Gamma = 0$, the equation gives $\tan\theta = i\Delta/E$, i.e. the BCS result $\cos\theta = E/\sqrt{E^2 - \Delta^2}$. The DOS is $N(E,z)/N_0 = \mathrm{Re}\cos\theta$.

Conjugating the equation shows that $\theta^*$ solves it at $-E$, so the retarded functions obey $\theta(-E) = \theta(E)^*$ ([D5](../derivations/usadel_multilayer_d5_fold_and_symmetry.py)). Only $E \geq 0$ is computed; negative energies follow from this symmetry.

## Layers, stacks and units

All quantities are SI, with energies in joules. A `Layer` is described by:

| Field | Symbol | Unit | Meaning | Typical value |
|---|---|---|---|---|
| `d` | $d_i$ | m | thickness | 10–200 nm |
| `rho` | $\rho_i$ | Ω m | normal-state resistivity | $10^{-8}$–$10^{-6}$ |
| `T_c` | $T_{\mathrm{c},i}$ | K | bare critical temperature of the material, without pair breaking; 0 for a normal metal | Al 1.2, Ti 0.4 |
| `Theta_D` | $\Theta_{\mathrm{D},i}$ | K | Debye temperature; sets the BCS cutoff $\varepsilon_{\mathrm{D},i} = k_\mathrm{B}\Theta_{\mathrm{D},i} = \hbar\omega_{\mathrm{D},i}$ (default 252) | 200–450 |
| `N0` | $N_{0,i}$ | 1/(J m³) | **single-spin** DOS at the Fermi level | ~$10^{47}$ |
| `D` | $D_i$ | m²/s | diffusion constant (give exactly one of `N0` and `D`) | $10^{-4}$–$10^{-2}$ |
| `alpha` | $\alpha_i$ | J | spin-flip pair-breaking rate (default 0) | 0–0.2 $\Delta$ |
| `Gamma` | $\Gamma_i$ | J | Dynes broadening (default 0) | 0–$10^{-2}\,\Delta$ |
| `name` | | | label | |

The diffusion constant and the DOS are tied by the Einstein relation, $\sigma = e^2 \nu D$ with the two-spin DOS $\nu = 2N_0$:

$$D_i = \frac{1}{2 e^2 N_{0,i}\,\rho_i} .$$

`N0` enters only through this relation. The interface conditions need $\rho$, and the Usadel equation needs $D$. DOS values are usually tabulated in 1/(eV µm³); `n0_from_ev_um3(n0)` divides by $e \times 10^{-18}$ to give 1/(J m³). Aluminium's $1.7\times10^{10}$ eV⁻¹ µm⁻³ becomes $1.06\times10^{47}$ J⁻¹ m⁻³. With $\rho = 2\times10^{-8}$ Ω m that gives $D \approx 9\times10^{-3}$ m²/s and a dirty-limit coherence length `coherence_length()` $= \sqrt{\hbar D/\Delta_\mathrm{BCS}} \approx 180$ nm, where $\Delta_\mathrm{BCS} = 1.764\,k_\mathrm{B}T_\mathrm{c}$ (`delta_bcs0`). A `Layer` warns if `N0` is below $10^{40}$, which suggests the value was left in eV µm units.

!!! warning "Single-spin versus two-spin DOS"
    Some codes and papers write $D = 1/(e^2 N_0 \rho)$ with a two-spin $N_0$. If you take a DOS value from such a source, or compare with such a code, check which convention is used: mixing them changes $D$ by a factor of 2.

A `Stack` holds `layers` (bottom, $z = 0$, to top) and `R_B`, one specific boundary resistance per interface in Ω m² (`0` fully transparent, `numpy.inf` decoupled). `replace_layer` and `with_R_B` return modified copies, convenient in a fit. Numerical controls are in `UsadelOptions` (see [Numerical method and accuracy](#numerical-method-and-accuracy)).

## Boundary conditions and the interface resistance

At a free surface no spectral current leaves the film, so $\theta' = 0$. At an interface between layer L (below) and layer R (above), the code uses the Kupriyanov–Lukichev (KL) conditions:

$$\frac{\theta'_L}{\rho_L} = \frac{\theta'_R}{\rho_R}, \qquad R_\mathrm{B}\,\frac{\theta'_L}{\rho_L} = \sin(\theta_R - \theta_L) .$$

The first equation conserves the spectral current $\sigma\theta'$ across the interface. The second says that this current passes the barrier in proportion to the sine of the jump in $\theta$, much as a tunnel-junction supercurrent depends on the phase difference. At $R_\mathrm{B} = 0$ the pair angle is continuous; as $R_\mathrm{B} \to \infty$ both sides see a free surface, and the solver then treats the parts as independent stacks.

Two scales help to judge the coupling. $R_\mathrm{B}/\rho$ is a length, to be compared with the coherence length. For a layer thin compared with its coherence length, integrating the Usadel equation across it gives the McMillan coupling energy

$$\Gamma_i = \frac{\hbar}{4 e^2 N_{0,i}\, d_i\, R_\mathrm{B}} = \frac{\hbar D_i}{2 d_i R_\mathrm{B}\sigma_i}$$

([D4](../derivations/usadel_multilayer_d4_mcmillan_minigap.py), single-spin $N_0$). The layers are strongly coupled if $\Gamma_i \gg \Delta$ and weakly coupled if $\Gamma_i \ll \Delta$. An example, computed with the default options for 50 nm Ti ($\rho = 4\times10^{-7}$ Ω m, $N_0 = 1.5\times10^{10}$ eV⁻¹ µm⁻³, $T_\mathrm{c} = 0.4$ K) under 50 nm Al ($\rho = 2\times10^{-8}$ Ω m, $T_\mathrm{c} = 1.2$ K), both with $\Theta_\mathrm{D} = 420$ K, at 50 mK:

| $R_\mathrm{B}$ [Ω m²] | stack $T_\mathrm{c}$ [K] | $E_\mathrm{g}$ [µeV] | max $\Delta$ [µeV] | $\Gamma_\mathrm{Ti}$ [µeV] |
|---|---|---|---|---|
| 0 | 0.82 | 108 | 147 | ∞ |
| $10^{-14}$ | 0.90 | 99 | 160 | 137 |
| $10^{-13}$ | 1.11 | 75 | 177 | 14 |
| $10^{-12}$ | 1.19 | 63 | 182 | 1.4 |

The bare gaps are 182 µeV (Al) and 61 µeV (Ti). As $R_\mathrm{B}$ grows, the Al recovers its own gap, the stack $T_\mathrm{c}$ approaches that of Al, and the minigap falls towards the Ti gap.

The KL conditions describe a tunnel barrier. Strictly they require $R_\mathrm{B}$ well above the Sharvin resistance of the contact, roughly $10^{-16}$–$10^{-15}$ Ω m² for metals. $R_\mathrm{B} \to 0$ is a formal limit (a nearly transparent interface would need Nazarov's generalized conditions, which are not implemented). In practice $R_\mathrm{B}$ is usually a fit parameter, constrained for example by the measured stack $T_\mathrm{c}$.

??? note "Derivation (D1)"
    [D1](../derivations/usadel_multilayer_d1_boundary_conditions.py) obtains both conditions from the matrix KL condition $\sigma\,\hat n\cdot(\check G\nabla\check G) = [\check G, \check G_\mathrm{other}]/(2R_\mathrm{B})$, with outward normals on each side. The same conditions are the natural boundary conditions of the Usadel free-energy functional with interface energy $(\hbar/4e^2R_\mathrm{B})\,(1 - \cos(\theta_R - \theta_L))$ per Matsubara term, because $N_0\,\hbar D/2 = \hbar\sigma/4e^2$. With these conditions the linearized operator is self-adjoint in the $N_0$-weighted inner product, which is why the eigenvalues used for the stack $T_\mathrm{c}$ are real.

## The self-consistent pair potential

### Gap equation

By default (`gap_form="bcs"`) each layer has its own BCS coupling and a smooth Debye cutoff. With $h_T = 2\pi k_\mathrm{B} T$,

$$\Delta_i(z) = \lambda_i P_i(z), \qquad P_i(z) = h_T \sum_{n \geq 0} \sin\theta_n(z) - \int_{\varepsilon_{\mathrm{D},i}}^{\infty} \sin\theta(\varepsilon, z)\,d\varepsilon, \qquad \frac{1}{\lambda_i} = \ln\frac{2 e^{\gamma}\varepsilon_{\mathrm{D},i}}{\pi k_\mathrm{B} T_{\mathrm{c},i}},$$

where $\gamma$ is Euler's constant and $\theta_n$ is the Matsubara pair angle at $\varepsilon_n$. The two divergent pieces of $P_i$ are taken as one limit. The coupling $\lambda_i$ follows from the layer's `T_c` and `Theta_D`; a normal metal (`T_c = 0`) has $\lambda = 0$ and so $\Delta = 0$. The integral term replaces a hard cutoff after the last Matsubara term below $\varepsilon_\mathrm{D}$: it is that cutoff averaged over the position of the last term. A hard cutoff makes $\Delta$ a sawtooth in $T$ (the number of terms jumps by one), which a fit sees as noise; the smooth form is a smooth function of $T$, $\alpha$ and $\Theta_\mathrm{D}$.

For a uniform layer this is identical to the equation solved by `usadel.gap_self_consistent` ([D2](../derivations/usadel_multilayer_d2_gap_equation.py)),

$$\Delta \ln\frac{T}{T_\mathrm{c}} = h_T \sum_{n\geq0}\left(\sin\theta_n - \frac{\Delta}{\varepsilon_n}\right) - \int_{\varepsilon_\mathrm{D}}^{\infty}\left(\sin\theta - \frac{\Delta}{\varepsilon}\right) d\varepsilon ,$$

and at $T = 0$ it gives $\Delta_0 = 1.764\,k_\mathrm{B}T_\mathrm{c}$ up to $O((\Delta/\varepsilon_\mathrm{D})^2) \sim 10^{-6}$. `T_c` is therefore the bare, pair-breaking-free value. With $\alpha > 0$ the layer's own $T_\mathrm{c}$ is lower (`usadel.suppressed_tc`).

The option `gap_form="cutoff_free"` uses one common cutoff `eps_c` (default $100\,\pi k_\mathrm{B}\Theta_{\mathrm{D},\max}$) in every layer. It is the cutoff-free equation $\Delta\ln(T_\mathrm{c}/T) = h_T\sum(\Delta/\varepsilon_n - \sin\theta_n)$, truncated smoothly. Inside a layer it converges as $\varepsilon_c \to \infty$, but at an interface node it does not. At $R_\mathrm{B} = 0$, $\theta$ is continuous while $\lambda$ jumps, so $\sin\theta_n - \Delta/\varepsilon_n$ has a $1/\varepsilon$ tail and the sum diverges logarithmically. At $R_\mathrm{B} > 0$ the interface value converges only as $\varepsilon_c^{-1/2}$. Free-surface values and $E_\mathrm{g}$ converge either way. The default per-layer Debye form gives finite interface values that converge with the node count; even so, $\Delta$ exactly at an interface node describes sub-nanometre physics and should not be over-interpreted.

### Solving it: `solve_gap` and `fixed_gap`

`solve_gap(stack, T, Q=0)` solves the Matsubara equations for all energies and the gap equation together, by Newton iteration on $(\theta_f, \Delta)$. Each step solves the batched linear systems of all energies and eliminates $\delta\theta$ into a Schur complement for $\delta\Delta$, so the update at fixed $\theta$ is the closed form $\Delta = \lambda P$. The iteration converges quadratically in a handful of steps, including near $T_\mathrm{c}$, where a fixed-point iteration slows down. Details that matter in practice:

- **Physical branch.** For real $\Delta \geq 0$ and $\varepsilon > 0$ the physical solution has $0 \leq \theta \leq \pi/2$. Once the local pair breaking $\alpha + \hbar D Q^2/2$ exceeds the local $\Delta$ (a gapless layer, strong depairing), the equation also has spurious real roots outside that range. Every trial point is projected into $\theta \in [0, \pi/2]$, $\Delta \geq 0$; the start is the local (gradient-free) root on $[0, \pi/2]$, found by bisection; and the result is checked to lie on the branch.
- **Starts.** Above the stack $T_\mathrm{c}$ the result is $\Delta = 0$. Below $0.8\,T_\mathrm{c}$ the start is each layer's bulk gap. Above $0.8\,T_\mathrm{c}$ two starts are tried: the critical mode of `stack_tc` scaled to $3.06\,k_\mathrm{B}T_\mathrm{c}(1 - T/T_\mathrm{c})^{1/2}$, and the same raised to each layer's bulk gap (for a weakly coupled second superconductor). If they converge to different solutions, the one with the lower `free_energy` is kept and a warning is issued. At $Q > 0$ without `Delta_init`, the solution is continued from $Q = 0$ in $u = Q^2$.
- **Failure policy.** `solve_gap` and `fixed_gap` raise `RuntimeError` on non-convergence (`on_fail="warn"` or `"ignore"` to override). `supercurrent`, `minigap` and `solve_spectral` refuse an unconverged result.
- **Precision near $T_\mathrm{c}$.** The Jacobian has an eigenvalue $\propto 1 - T/T_\mathrm{c}$, so the attainable relative accuracy of $\Delta$ is about $10^{-16}(1 - T/T_\mathrm{c})^{-3/2}$: $10^{-7}$ at $1 - T/T_\mathrm{c} = 10^{-6}$. Newton stops when the residual has stayed at its rounding floor for four steps, and `GapResult.precision` reports the last relative step.

`fixed_gap(stack, T, Delta)` solves only the Matsubara equations for a prescribed profile (an array on the nodes, one constant per layer, or a callable of $z$). It is used for rigid-gap calculations and model checks. Both return a `GapResult` with `Delta` on the nodes, `theta`, the couplings `lam`, the stack `T_c` and the convergence record. `Delta_at(z)` evaluates $\Delta$ anywhere by the layer polynomials.

??? note "The free-energy functional"
    `free_energy(gap)` returns $\Omega_\mathrm{s} - \Omega_\mathrm{n}$ per unit area (J/m², negative for a stable superconducting state):

    $$\Omega = \sum_i \int_i dz\, N_0\Big[\frac{\Delta^2}{\lambda} + 2\sum_f W_{i,f}\,F_f(z)\Big] + \sum_\mathrm{interfaces} 2\sum_f w_f\,\frac{\hbar}{4e^2R_\mathrm{B}}\big(1 - \cos(\theta_R - \theta_L)\big),$$

    $$F = \frac{\hbar D}{4}\big(\theta'^2 + Q^2\sin^2\theta\big) + 2(\varepsilon + \Gamma)\sin^2\frac{\theta}{2} - \Delta\sin\theta + \frac{\alpha}{2}\sin^2\theta ,$$

    with $W_{i,f}$ the gap weights of layer $i$ (the sum minus the integral above $\varepsilon_{\mathrm{D},i}$) and $w_f$ the plain Matsubara weights. Its stationarity conditions are the Matsubara Usadel equation, the gap equation and the KL conditions. For a uniform BCS film at $T \to 0$ it is the condensation energy $-N_0\Delta^2 d/2$. It is used only to choose between distinct solutions.

## Critical temperature of the stack

Near $T_\mathrm{c}$, $\theta$ is small and the Matsubara equation becomes linear: $(K + \varepsilon_n)\,\theta_n = \Delta$ on the interior nodes, with $K = -(\hbar D/2)\,\partial_z^2 + \alpha + \Gamma_\mathrm{dep} + \Gamma$ and the boundary rows eliminated. Diagonalizing $K = V\mu V^{-1}$ turns every smooth-cutoff Matsubara sum into the closed form

$$h_T\sum_{n\geq0}\frac{1}{\varepsilon_n + \mu} - \int_{\varepsilon_\mathrm{cut}}^{\infty}\frac{d\varepsilon}{\varepsilon + \mu} = \ln\frac{\varepsilon_\mathrm{cut} + \mu}{h_T} - \psi\!\left(\frac12 + \frac{\mu}{h_T}\right),$$

with $\psi$ the digamma function. The gap equation becomes the eigenproblem $\Delta = M(T)\,\Delta$, and `stack_tc` finds where the largest eigenvalue of $M(T)$ equals 1 by root finding in $\ln T$, between $10^{-4}$ of the largest bare $T_\mathrm{c}$ and that $T_\mathrm{c}$. There is no truncation or quadrature error, and the nonlinear solver is never involved. It returns 0, with a warning, if there is no transition in that range. `return_mode=True` also returns the normalized critical profile $\Delta(z)$. At $Q > 0$ it gives $T_\mathrm{c}(Q)$; for a uniform film this is the Abrikosov–Gor'kov result with pair-breaking energy $\hbar D Q^2/2$.

In the **Cooper limit** (thin layers, transparent interface) $\theta$ is uniform through the stack, and $T_\mathrm{c}$ follows from the $N_0 d$-weighted average of the couplings. This holds only while the layers stay coupled up to the Debye cutoff, $\hbar D/d^2 \gg k_\mathrm{B}\Theta_\mathrm{D}$, which real films of tens of nanometres do not satisfy. Use `stack_tc` rather than the weighted-coupling estimate.

## Density of states and the minigap

`solve_spectral(gap)` returns the retarded $\cos\theta(E, z)$ and $\sin\theta(E, z)$ on a real-energy grid at every node. `SpectralResult.dos` is $\mathrm{Re}\cos\theta$, `coherence()` returns the factors $n = \cos\theta$ and $p = -i\sin\theta$ used in the conductivity, and `dos_at(z)` interpolates to any depth. `minigap(gap)` returns $E_\mathrm{g}$, the lowest energy at which the DOS is nonzero anywhere in a coupled part of the stack. It requires $\Gamma_i = 0$ in every layer, because a Dynes layer has no hard gap.

Three limits, all reproduced by the solver, give a feel for $E_\mathrm{g}$:

- **Thin normal layer behind a barrier on a rigid superconductor** (McMillan): $E_\mathrm{g}\left(\sqrt{\Delta^2 - E_\mathrm{g}^2} + \Gamma_N\right) = \Gamma_N\Delta$, with $\Gamma_N$ the McMillan coupling above. Weak coupling gives $E_\mathrm{g} \approx \Gamma_N$.
- **Thick normal layer, transparent interface, rigid superconductor**: $E_\mathrm{g} = 0.7804\,\hbar D_N/d_N^2$, set by the Thouless energy of the normal layer. This is $3.122/4$ of the classic SNS result for a junction of length $2d_N$ ([D4](../derivations/usadel_multilayer_d4_mcmillan_minigap.py)).
- **Uniform film with pair breaking** (Abrikosov–Gor'kov): $E_\mathrm{g} = \Omega_\mathrm{g} = \Delta\,[1 - (\alpha/\Delta)^{2/3}]^{3/2}$, gapless for $\alpha \geq \Delta$.

### How the spectra are computed

- **Below the gap**, $\theta = \pi/2 + i\psi$ with $\psi$ real, and the equation is real:

    $$\frac{\hbar D}{2}\psi'' + E\cosh\psi - \Delta\sinh\psi + a\sinh\psi\cosh\psi = 0, \qquad R_\mathrm{B}\,\frac{\psi'_L}{\rho_L} = \sinh(\psi_R - \psi_L),$$

    with $a = \alpha + \Gamma_\mathrm{dep}$. Its branch from $\psi = 0$ at $E = 0$ is followed by pseudo-arclength continuation until $dE/ds$ changes sign. The fold is then solved directly as the augmented (Moore–Spence) system $R = 0$, $Jv = 0$, $l\cdot v = 1$, which Newton converges quadratically. $E_\mathrm{g}$ is exact to rounding and a smooth function of every parameter.
- **Weak coupling.** When a layer is nearly decoupled, its sub-gap branch runs almost to its own BCS edge, where $\psi$ diverges, so the fold sits at large $\psi$ (about 14 for TiN/Hf at $R_\mathrm{B} = 10^{-5}\,\Omega\,\mathrm{m}^2$). The fold system then has a condition number of order $e^{2\psi_\mathrm{max}}$, about $3\times10^{12}$ in that example. $\psi_\mathrm{max}$ rises by 1.53 per decade of $R_\mathrm{B}$, so the condition number grows roughly as $R_\mathrm{B}^{4/3}$ (measured for TiN/Hf). After its quadratic phase, Newton reaches a rounding floor and stalls there: $E_\mathrm{g}$ no longer changes, but $\psi$ keeps moving along the null vector $v$, by up to $10^{-4}$. A thin, stiff layer gives a second kind of floor. A nanometre-thin layer has huge collocation terms that cancel, so its residual is only known to about $\varepsilon\lvert L\rvert\lvert\psi\rvert$, and $E_\mathrm{g}$ itself jitters by about $10^{-10}$ relative (the 1 nm N layer of the McMillan tests). Whether a noise step then happened to pass the fixed step test depended on the BLAS library. The refinement therefore also stops when $E$ changes by less than $\varepsilon^{1/2}$ relative and the componentwise backward error ([Oettli & Prager 1964](../references.md#oettli1964); [Higham 2002](../references.md#higham2002)) is at most $n\varepsilon$, with $n$ the number of nodes. Each row's residual is then no larger than the rounding error made in evaluating it, and the point is the exact fold of the equations with every term perturbed by about $10^{-14}$ relative. This tolerance does not limit the result: because $\psi - \psi_\mathrm{g} \propto (E - E_\mathrm{g})^{1/2}$, a one-ulp change in $E$ already moves $\psi_\mathrm{g}$ along $v$ by $\sim\lvert c\rvert(\varepsilon E_\mathrm{g})^{1/2}$, which is larger than the Newton noise.
- **At the fold** $\psi = \psi_\mathrm{g} + c\,v\sqrt{E - E_\mathrm{g}} + \dots$ with $c^2 < 0$ ([D5](../derivations/usadel_multilayer_d5_fold_and_symmetry.py)), so $\theta$ is analytic in $u = (E - E_\mathrm{g})^{1/2}$. Two special cases are flagged in `FoldPoint.kind`: `"degenerate"`, a BCS-like logarithmic edge with no fold (a uniform layer with $\alpha = 0$; $E_\mathrm{g}$ is taken where $\psi$ reaches 15, within $e^{-30}$), and `"gapless"`, when the $E = 0$ state is unstable.
- **Above the gap**, complex Newton (tolerance $10^{-12}$) is continued *downwards* in $u$ from $\max(E_\mathrm{max}, 20\Delta_\mathrm{max})$, where the retarded root $\theta \approx i\Delta/E$ is unambiguous, so no sign choice is needed at the fold. Each step uses a quadratic predictor and bisection substeps; a step is rejected if Newton fails, $\mathrm{Re}\cos\theta < 0$, or the solution jumps more than 0.5 rad from the predictor. Near a nearly singular peak (a weakly coupled layer's own edge) a step whose bisection stalls is taken along a detour through the upper half plane, $E(t) = E_a + (E_b - E_a)t + i\,(\lvert E_b - E_a\rvert/2)\sin\pi t$, where the retarded functions are analytic.
- **Broadened mode** ($\eta > 0$ or any $\Gamma_i > 0$): one continuation in $E$ from the top down.
- **Grid.** `spectral_grid` puts 200 knots below $E_\mathrm{g}$ at $E = E_\mathrm{g}(1 - y^2)$, 1500 on $(E_\mathrm{g}, 3\Delta_\mathrm{max}]$ at $E = E_\mathrm{g} + (3\Delta_\mathrm{max} - E_\mathrm{g})\,x^2(1+b)/(x+b)$ with $b = 0.1$, and 300 uniform knots up to $20\Delta_\mathrm{max}$ ($x$, $y$ uniform). Both maps are quadratic at the edge, so $\theta$ is smooth in the knot index across the fold. The number and order of knots never change; each knot moves continuously with $E_\mathrm{g}$ and $\Delta_\mathrm{max}$.

## Supercurrent and kinetic inductance

A uniform in-plane supercurrent is described by $Q = \partial_x\varphi - 2eA_x/\hbar$ [1/m], the gauge-invariant gradient of the phase of the *pair potential*, taken to be the same in every layer. This is valid for films thinner than the penetration depth, $d \ll \lambda$. $Q$ enters the Usadel equation only through the depairing energy $\Gamma_\mathrm{dep} = \hbar D Q^2/2$ (Anthore et al. 2003). The current density and sheet current are

$$j(z) = \frac{\sigma_\mathrm{n}(z)\,Q}{e}\; 2\pi k_\mathrm{B}T\sum_{n\geq0}\sin^2\theta_n(z), \qquad J = \sum_i\int_i j\,dz, \qquad L_\mathrm{k} = \frac{\hbar/2e}{dJ/dQ},$$

with $J$ in A/m and $L_\mathrm{k}$ in H per square. For a uniform BCS film, $2\pi k_\mathrm{B}T\sum\Delta^2/(\varepsilon_n^2 + \Delta^2) = (\pi/2)\Delta\tanh(\Delta/2k_\mathrm{B}T)$ gives the familiar

$$L_\mathrm{k} = \frac{\hbar R_\square}{\pi\Delta\tanh(\Delta/2k_\mathrm{B}T)} .$$

`supercurrent(gap)` returns `j_over_Q` ($j(z)/Q$, the stiffness profile: where the current flows), `J_over_Q`, `J`, `L_k` $= (\hbar/2e)/(J/Q)$ (the linear inductance when `gap.Q = 0`), and `layer_fraction`, the share of the supercurrent in each layer. The Matsubara sum converges as $\varepsilon^{-2}$ and is evaluated to rounding. The equivalent real-axis form is $\int_0^\infty\tanh(E/2k_\mathrm{B}T)\,\mathrm{Im}\sin^2\theta^R\,dE$ (Anthore et al., Eq. 4), which the tests use to check the retarded solution end to end. With the single-electron phase gradient instead of the pair phase, the prefactor would be $\hbar/e$ rather than $\hbar/2e$.

??? note "Derivation (D3)"
    With $G = \cos\theta\,\tau_3 + \sin\theta(\tau_1\cos\chi - \tau_2\sin\chi)$ and $\chi = Qx$, $\mathrm{Tr}[(\nabla G)^2]/2 = \theta'^2 + Q^2\sin^2\theta$. The in-plane phase gradient therefore enters the functional as $(\hbar D/4)(\theta'^2 + Q^2\sin^2\theta)$ per Matsubara term. Stationarity gives the depairing term $-(\hbar DQ^2/2)\sin\theta\cos\theta$, and $J = (2e/\hbar)\,\partial\Omega/\partial Q$ with $N_0 D = \sigma_\mathrm{n}/2e^2$ gives the current above. [D3](../derivations/usadel_multilayer_d3_supercurrent.py) checks each step and the London limit.

### Nonlinear kinetic inductance and depairing

Write $J = K(u)\,Q$ with $u = Q^2$ and the stiffness $K = J/Q$ [A]. Then $L_\mathrm{sec} = (\hbar/2e)/K$ is the secant inductance and $L_\mathrm{diff} = (\hbar/2e)/(dJ/dQ)$, with $dJ/dQ = K + 2uK'$, the differential one. `stiffness(gap)` returns $K$ and the exact $K' = dK/du$, from implicit differentiation of the converged Newton system: one extra linear solve per Matsubara energy through the same Schur complement. $\Delta$ either follows the current (self-consistent) or is held fixed (`rigid=True`). To lowest order,

$$\frac{L}{L_0} - 1 = C\left(\frac{J}{J_\mathrm{dep}}\right)^2, \qquad C_\mathrm{sec} = -\frac{K'J_\mathrm{dep}^2}{K_0^3}, \qquad C_\mathrm{diff} = 3\,C_\mathrm{sec} .$$

For a uniform dirty film at $T \to 0$ the solver gives Clem and Kogan's values, $C_\mathrm{diff} \approx 0.409$ (their "slow" response, in which $\Delta$ follows) and $C_\mathrm{sec} \approx 0.136$ (their "fast" one). With $\Delta$ strictly frozen the differential coefficient is 0.144, not 0.136, because $\theta$ still follows $Q$ at fixed $\Delta$.

- `depairing_current` raises $Q$, continuing $\Delta$ and $\theta$ from step to step, until $dJ/dQ$ changes sign: the first maximum of $J(Q)$, beyond which the current-carrying state is unstable. For a uniform film it reproduces the dirty-limit depairing current $j_\mathrm{dep} = 1.491\,e N_0\Delta_0^{3/2}(D/\hbar)^{1/2}$ (single-spin $N_0$; Kupriyanov–Lukichev, as quoted by Clem & Kogan). In a bilayer whose low-gap layer goes gapless before the other is depaired, $J(Q)$ can rise again after a shallow first maximum. The first maximum is reported, and the later branch is not followed.
- `minigap_threshold` finds the current at which $E_\mathrm{g}(Q)$ reaches a target, e.g. $2E_\mathrm{g} = \hbar\omega$, where readout photons can break pairs, or $E_\mathrm{g} \to 0$. For a positive target it uses root finding on $E_\mathrm{g}(Q) - E_\mathrm{target}$. Because $E_\mathrm{g}$ closes as $(Q_\mathrm{gl} - Q)^{3/2}$, the gapless point ($E_\mathrm{target} = 0$) is instead found by bisection on whether a gap exists.
- **RF response.** A resonator driven at $J(t) = J_p\cos\omega t$ sees the fundamental-harmonic inductance $L_\mathrm{rf} = (\hbar/2e)\,Q_1/J_p$, $Q_1 = (2/\pi)\int_0^\pi Q(J_p\cos\phi)\cos\phi\,d\phi$ ([D6](../derivations/usadel_multilayer_d6_rf_kinetic_inductance.py)). Its coefficient is $C_\mathrm{rf} = \tfrac34 C_\mathrm{sec} = \tfrac14 C_\mathrm{diff}$ if $\Delta$ and the spectra follow the current adiabatically, as expected for $k_\mathrm{B}T \ll E_\mathrm{g}$ and $\hbar\omega \ll 2E_\mathrm{g}$. It is $C_\mathrm{sec}/2 + C_{\mathrm{sec,rigid}}/4$ if $\Delta$ sits at its time average, and $C_\mathrm{sec}/2$ if all pairing is frozen. `nonlinear_kinetic_inductance` returns all of these, together with $L_\mathrm{sec}$, $L_\mathrm{diff}$ and $L_\mathrm{rf}$ (the full nonlinearity, not only the $J^2$ term) at requested currents.
- **Resonator scale.** For a lumped inductor of area $A = N_\mathrm{sq}w^2$ carrying the resonator current, with kinetic-inductance fraction $\alpha_\mathrm{k}$ (see the [MKID primer](mkid-primer.md)) and stored energy $\bar n\hbar\omega$, the fractional detuning is $\delta x = -\bar n/n_\mathrm{KI}$ with $n_\mathrm{KI} = L_\mathrm{s}AJ_\mathrm{dep}^2/(\hbar\omega\alpha_\mathrm{k}^2C_\mathrm{rf})$ (`NonlinearKI.n_KI`, `ki_photon_scale`). `photon_number_at_current` converts a peak sheet current to $\bar n$. The Swenson nonlinearity parameter is $a = Q_\mathrm{t}n_\mathrm{peak}/n_\mathrm{KI}$ (`mkidtools.models.energy.swenson_a_from_ki_scale`). For a λ/4 line of the same film the shift at equal stored energy is 3/2 of the lumped one.

## Conductivity through the thickness

### Nam conductivity

In the dirty limit the conductivity is local, so each node has its own $\sigma(z, \omega)$, built from that node's coherence factors $n = \cos\theta$ and $p = -i\sin\theta$. With $w = \hbar\omega$, the Fermi function $f$, and primes denoting evaluation at $E + w$,

$$\begin{aligned}
\frac{\sigma_1}{\sigma_\mathrm{n}} &= \frac{1}{w}\int_{-\infty}^{\infty} dE\,[f(E) - f(E+w)]\,\big[\mathrm{Re}\,n\,\mathrm{Re}\,n' + \mathrm{Re}\,p\,\mathrm{Re}\,p'\big],\\
\frac{\sigma_2}{\sigma_\mathrm{n}} &= -\frac{1}{w}\int_{-\infty}^{\infty} dE\,[1 - 2f(E+w)]\,\big[\mathrm{Im}\,n\,\mathrm{Re}\,n' + \mathrm{Im}\,p\,\mathrm{Re}\,p'\big].
\end{aligned}$$

These are Nam's generalization of Mattis–Bardeen to an arbitrary DOS, written in the same Li et al. form as `conductivity.py`, with $\sigma_2$ returned positive. For a uniform BCS layer they reduce to [Mattis–Bardeen](mattis-bardeen.md) (checked to $\sim10^{-8}$). Negative energies follow from $\theta(-E) = \theta(E)^*$: $n(-E) = n(E)^*$ and $p(-E) = -p(E)^*$, so $\mathrm{Re}\,n$ and $\mathrm{Im}\,p$ are even and $\mathrm{Im}\,n$ and $\mathrm{Re}\,p$ are odd. This is the symmetry of the Dynes factors.

!!! warning "The negative-energy symmetry"
    Taking $n$ even and $p$ odd as *complex* functions looks natural but is wrong. The real parts, and hence $\sigma_1$, are unaffected; $\mathrm{Im}\,n$ and $\mathrm{Im}\,p$, which only $\sigma_2$ uses, get the wrong sign at $E < 0$. In BCS that half of the integrand vanishes, so the error is zero at $\alpha = 0$ and grows with pair breaking. For a pair-breaking film at 6.5 GHz it gives $\sigma_2(a)/\sigma_2(0) - 1 \approx -3.0\,a$ instead of the correct $-0.43\,a$ ($a = \alpha/\Delta$), and $\sigma_2$ 30 % low at $a = 0.09$. Both conductivity modules use the correct symmetry.

`conductivity_profile(gap, omega)` returns $\sigma_1(z)/\sigma_\mathrm{n}$ and $\sigma_2(z)/\sigma_\mathrm{n}$ at every node, for one or several angular frequencies (the spectral functions do not depend on $\omega$, so extra frequencies are cheap). Any $\omega$ is allowed, including $\hbar\omega > 2E_\mathrm{g}$. The result also carries the Matsubara stiffness $S(z) = 2\pi k_\mathrm{B}T\sum\sin^2\theta_n$. As $\omega \to 0$, $\sigma_2\hbar\omega/\sigma_\mathrm{n} \to 2S$, which ties the conductivity to `supercurrent`. `static_ratio` $= \sigma_2\hbar\omega/(2S\sigma_\mathrm{n}) = 1 - c_2(\hbar\omega)^2 - \dots$ with $c_2 > 0$ by Kramers–Kronig. For BCS at $T = 0$, $c_2 = 1/(16\Delta^2)$ exactly ([D7](../derivations/usadel_multilayer_d7_nam_kk_and_slab.py)): 0.997 at 5 GHz and $\Delta = 100$ µeV.

??? note "Grid, interpolation and quadrature"
    - **Grid** (`conductivity_energies`, `GridOptions`). Knots sit on segments between *anchors*: the gap edge of every decoupled part, and the local gap peak of every high-gap layer (bare gap at least twice the smallest; `conductivity_anchors`). Every knot is a fixed fraction of its segment, so the knot count is fixed by the anchor kinds and each knot moves linearly with its anchors. At an edge the knots are uniform in $(E - E_\mathrm{e})^{1/2}$ after a geometric start at $5\times10^{-9}$ of the segment. At a peak they are geometric from $10^{-12}$ of the segment. Behind an opaque interface the high-gap layer's peak is only about its McMillan coupling energy $\Gamma_i = \hbar/(4e^2N_{0,i}d_iR_\mathrm{B})$ wide (see [Boundary conditions](#boundary-conditions-and-the-interface-resistance)): 26 peV for 13 nm TiN at $R_\mathrm{B} = 10^{-7}\,\Omega\,\mathrm{m}^2$. The peak start resolves this out to $R_\mathrm{B} \approx 10^{-5}$ for TiN/Hf. The edge start cannot move closer in the same way: just above a BCS-like edge $\theta$ is ill-conditioned, so knots placed nearer carry rounding noise into $\sigma$. For a uniform layer, the agreement of $\sigma_2$ with Mattis–Bardeen falls from $6\times10^{-9}$ to $1.5\times10^{-6}$ when the edge start moves 10⁴ times closer. Above $3\Delta_\mathrm{max}$ come 400 uniform knots to $40\Delta_\mathrm{max}$ and 360 geometric ones to $10^5\Delta_\mathrm{max}$, the end of the integrals. In a fit where the default peak list could change length, pass `peaks` explicitly.
    - **Interpolant.** Per decoupled part, a not-a-knot cubic spline of $s\,n$ and $s\,p$ in $s = \lvert E - E_\mathrm{e}\rvert^{1/2}$ on each side of the edge $E_\mathrm{e}$. $\theta$ is analytic in $s$ at a fold, and $s\,n$ also stays analytic at a BCS $1/\sqrt{E - \Delta}$ edge, so one form covers folds, nearly decoupled layers and decoupled BCS layers. Parts without a hard gap use a spline in $E$.
    - **Quadrature.** Gauss–Legendre (8 points) on the panels between every knot image $\pm E_k$ and $\pm E_k - w$, so each factor is one polynomial in its own variable on every panel. Panels within four of their own lengths of an edge image are integrated in $s$ ($E = c \pm s^2$), so the $1/s$ of a BCS edge cancels the Jacobian $2s$ exactly. Panels wider than $2k_\mathrm{B}T$ inside the thermal windows are split. Every panel is integrated to rounding, with no tolerance and no adaptive steps, so moving cut positions do not change the result.
    - **Tail.** Inside a layer $\mathrm{Im}\sin^2\theta$ falls as $E^{-3}$, but within $(\hbar D/2E)^{1/2}$ of a jump in $\Delta$ (a transparent interface between different couplings) only as $E^{-2}$. There the node-wise $\sigma_2$ converges as $1/E_\mathrm{max}$, about $3\times10^{-8}$ at the default $10^5\Delta_\mathrm{max}$; sheet integrals converge much faster.

### Sheet impedance and current distribution

The impedance functions use the engineering convention $e^{+j\omega t}$: $\sigma = \sigma_\mathrm{n}(\sigma_1 - j\sigma_2)$ and $Z = R + j\omega L$. `sheet_impedance(cond)` returns:

- the **thin-film** sheet impedance $Z_\mathrm{thin} = 1/\int\sigma\,dz$ (Clenshaw–Curtis per layer), with $L_\mathrm{thin} = \mathrm{Im}\,Z/\omega$ and $R_\mathrm{thin} = \mathrm{Re}\,Z$. As $\omega \to 0$, $L_\mathrm{thin}$ equals `supercurrent(gap).L_k`.
- the **exact slab**: with $E = E_x$ and $H' = -H_y$, $dE/dz = j\omega\mu_0H'$ and $dH'/dz = (\sigma(z) + j\omega\epsilon_0)E$, integrated across each layer on its Chebyshev nodes and cascaded into a transfer matrix $M$. $E$ and $H$ are continuous at the interfaces (the barrier has no thickness), and each layer integrates only its own thickness. For a uniform film this reproduces $M = [[\cosh kd, \eta\sinh kd], [\sinh(kd)/\eta, \cosh kd]]$ to $10^{-12}$. From $M$ come the T-equivalent shunt $Z_\mathrm{shunt} = 1/M_{21}$ and series elements, the antisymmetric-field (isolated strip) impedance `Z_sym`, the surface impedances `Z_top` (vacuum side, substrate as load, Zhao et al. 2018; `eps_substrate` default 9.3 for sapphire) and `Z_bottom`, and the field and current profiles.
- **Thin-film corrections** ([D7](../derivations/usadel_multilayer_d7_nam_kk_and_slab.py)). To first order in $j\omega\mu_0$ the slab adds the film's internal magnetic inductance. For a uniform film with $x = d^2/\lambda^2$: $L_\mathrm{shunt} \approx L_\mathrm{thin}(1 - x/6)$, one-sided $L_\mathrm{thin}(1 + x/3)$, antisymmetric $L_\mathrm{thin}(1 + x/12)$. For a stack, with $\Sigma(z) = \int_0^z\sigma$, the one-sided correction from the top is $j\omega\mu_0\int_0^d(\Sigma/\Sigma_d)^2dz$.

!!! warning "Use $Z_\mathrm{thin}$ or $Z_\mathrm{shunt}$ for resonator loss"
    With a vacuum or dielectric load, $\mathrm{Re}\,Z_\mathrm{top}$ of a thin film is dominated by radiation into the load, $\approx X^2/Z_\mathrm{load}$, not by the film's own loss: microohms against a material $R_\mathrm{s}$ that can be many orders of magnitude smaller at low temperature. A quality factor $\mathrm{Im}\,Z_\mathrm{top}/\mathrm{Re}\,Z_\mathrm{top}$ then measures radiation.

`rf_current_fractions(cond)` gives each layer's share $\mathrm{Re}\int_\mathrm{layer}\sigma\,dz/\int\sigma\,dz$ of the thin-film RF current. Compare it with the static `supercurrent(gap).layer_fraction`: the two differ by the local finite-frequency factor `static_ratio`, typically a few $10^{-3}$.

## Numerical method and accuracy

**Discretization.** Each layer is one Chebyshev–Lobatto block (`UsadelOptions.nodes`, default 40 per layer, ends included; differentiation matrix after Baltensperger & Trummer 2003). Interior rows carry the Usadel equation and end rows the boundary conditions. Interface nodes appear twice in `GapResult.z`, once per side, and fields are polynomials per layer (`Delta_at`, `dos_at`, `at_depth` interpolate barycentrically; `side` picks the layer at an interface). The KL barrier row is written with the flux of the side with the smaller $\sigma/d$, which keeps it from becoming nearly parallel to the flux row when the conductivities differ widely. Node counts never change with the parameters. A `RuntimeWarning` asks for more nodes when the first node is farther from an interface than the Debye-cutoff core $(\hbar D_i/2\varepsilon_{\mathrm{D},i})^{1/2}$, or the mid-layer spacing exceeds $(\hbar D_i/\Delta_\mathrm{max})^{1/2}$. A single uniform layer is exact at any node count.

**Matsubara sums** (`matsubara_set`). The first `n_explicit` = 48 terms are summed explicitly. The rest is written as the integral from $a = 48\,h_T$ plus the midpoint Euler–Maclaurin corrections $\frac{h^2}{24}f'(a) - \frac{7h^4}{5760}f'''(a) + \frac{31h^6}{967680}f^{(5)}(a)$, with the derivatives from a 14-point (`em_stencil`) finite-difference stencil on the explicit terms, so the whole sum is one weight vector. The integral uses Gauss–Legendre on 10 panels × 8 nodes in $\ln\varepsilon$ (`n_panels`, `panel_order`) on each segment $[a, \varepsilon_{\mathrm{cut},i}]$; the current adds a mapped tail panel on $[\varepsilon_{\mathrm{cut,max}}, \infty)$ (`tail_order` = 10). The panel count is fixed, so the rule is smooth in $T$. Because $\sin\theta(i\varepsilon)$ is analytic for $\mathrm{Re}\,\varepsilon > 0$, the error is $O((h/a)^8)$ for any minigap; the sum matches a brute-force sum of thousands of explicit terms to better than $10^{-10}$ (typically $\sim10^{-13}$).

**Validation** (unit tests in the repository and the [derivation scripts](../derivations/usadel_multilayer_d1_boundary_conditions.py)):

| Check | Tested agreement (upper bound) |
|---|---|
| Decoupled layers ($R_\mathrm{B} = \infty$) against `usadel`: $\Delta$, $T_\mathrm{c}$, $E_\mathrm{g}$, DOS | $10^{-9}$–$10^{-11}$ |
| Two identical layers at $R_\mathrm{B} = 0$ against one layer | $\leq 10^{-11}$ |
| McMillan thin-layer minigap; thick-N minigap $0.7804\,\hbar D/d^2$ | $6\times10^{-4}$; $2\times10^{-5}$ in the coefficient |
| London $L_\mathrm{k}$ of a BCS film; $T_\mathrm{c}(Q)$ against Abrikosov–Gor'kov | $10^{-12}$; $10^{-9}$ |
| Clem–Kogan coefficients and depairing current | $10^{-3}$ |
| Exact $dK/du$ against finite differences | $10^{-8}$ |
| Nam conductivity of a BCS layer against Mattis–Bardeen | $2\times10^{-8}$ |
| Static limit $\sigma_2\hbar\omega/2S\sigma_\mathrm{n} \to 1$ at every node | $3\times10^{-7}$ |
| Real-axis current kernel against the Matsubara sum | $10^{-6}$ (free surface), $10^{-4}$ (all nodes) |
| 40 nodes per layer against a much finer grid (max over $\Delta$, $E_\mathrm{g}$, $J/Q$, $T_\mathrm{c}$) | $\lesssim 3\times10^{-8}$ |

The solver was also compared with the independent multilayer solver in N. Zobrist's [`superconductivity`](../references.md#superconductivity) package, after matching its conventions (two-spin DOS in $D$, its form of the interface parameter, and a hard Matsubara cutoff).

**Smoothness, for fitting.** Nothing in the chain is adaptive. Node and panel counts are fixed, energy knots move continuously with $E_\mathrm{g}$ and the anchors, and no knot ever crosses another, so every output is a smooth function of every parameter. This matters because a fitter's finite-difference gradient samples whatever kinks or steps the model has. When a moving knot crosses a fixed one, the interpolant gets a kink (a jump in slope); when a table cache key is rounded, the model becomes a staircase. Either makes $\chi^2$ gradients depend on the step size, worst where the model fits badly. Use finite-difference steps of at least $10^{-6}$ relative: below that, the rounding floor ($\sim10^{-13}$ relative) divided by the step dominates, and lmfit's default (about $1.5\times10^{-8}$) is too small for these observables.

**Checking convergence yourself.** Re-run with `UsadelOptions(nodes=56)` or `72`, and pass `GridOptions().scaled(2)` to `conductivity_profile`. Doubling the conductivity grid changes $\sigma_2$ by $\lesssim10^{-7}$ and $\sigma_1$ by $\lesssim10^{-6}$ in the tested cases. `scaled` also halves the peak start, but it keeps the edge start (see above), so it cannot reveal an unresolved edge turn-over. `conductivity_profile` warns about that case itself (see Limitations).

### Limitations

- $Q$ is uniform through the thickness ($d \ll \lambda$). There is no spin-orbit scattering, no magnetic field, and no phase difference across interfaces.
- Extreme parameter disparity makes the fold ill-conditioned, but the refinement copes. It was tested on 144 S/N stacks: conductivity ratios $10^3$–$10^8$, N layers 0.2–2 nm thick, $R_\mathrm{B} = 10^{-13}$–$10^{-11}\,\Omega\,\mathrm{m}^2$. Before the backward-error stop, 4 of them (OpenBLAS) or 7 (Accelerate) raised `RuntimeError`. Now all converge, and $E_\mathrm{g}$ agrees between the two BLAS builds to $5\times10^{-9}$ (median $10^{-12}$). It can still raise `RuntimeError` if the backward error never reaches the rounding level.
- At opaque interfaces the high-gap layer's own edge becomes a nearly singular peak only µeV to sub-peV wide. The continuation then needs substeps or detours, and the conductivity grid anchors the peak and resolves it down to $10^{-12}$ of its segment.
- At opaque interfaces the low-gap layer's minigap edge also sharpens. Below $E_\mathrm{g}$ its sub-gap branch follows the BCS form almost to the edge, and turns over into the fold only within a width that falls roughly as $R_\mathrm{B}^{-4/3}$ (measured for TiN/Hf). Once that width is below about 20 times the spacing of the knots next to the edge, $\sigma$ at that layer loses accuracy, and `conductivity_profile` issues a `RuntimeWarning`. For 13 nm TiN on 80 nm Hf at 20 mK, the warning starts at $R_\mathrm{B} \approx 3\times10^{-9}\,\Omega\,\mathrm{m}^2$. Against the Matsubara stiffness, $\sigma_2$ at the Hf nodes is then off by $9\times10^{-6}$ at $10^{-8}$ and $2.5\times10^{-4}$ at $10^{-7}$, while the TiN nodes stay within $10^{-7}$. The same edge sets $\sigma_1$ at 20 mK, at both layers. Interfaces in sputtered bilayers ($10^{-14}$–$10^{-12}$) are far from this regime.
- An exactly uniform part with $\alpha = 0$ has a logarithmic (BCS) edge, handled by the $\psi = 15$ threshold rather than a fold.
- Real-energy continuation is sequential Python: of order a second per 2000 energies.

## Uniform films with pair breaking: `usadel` and `usadel_conductivity`

For a spatially uniform film with spin-flip pair breaking, the Usadel equation loses its gradient term (Zobrist 2022, Eq. 2.6):

$$\Delta\cos\theta + iE\sin\theta - \alpha\sin\theta\cos\theta = 0 .$$

Unlike the Dynes form, which fills the gap with a Lorentzian tail down to $E = 0$ without moving the edge, Abrikosov–Gor'kov pair breaking keeps a **hard** gap and moves it down to $\Omega_\mathrm{g} = \Delta[1 - (\alpha/\Delta)^{2/3}]^{3/2}$ (`spectral_gap`). A displaced hard edge predicts no residual sub-gap loss as $T \to 0$ and shifts the temperature at which the thermal quasiparticle response switches on. This is one way to model films whose measured activation energy lies below $1.764\,k_\mathrm{B}T_\mathrm{c}$. Pair breaking raises the thermodynamic ratio $\Delta_0/k_\mathrm{B}T_\mathrm{c}$ above 1.764 while lowering $\Omega_\mathrm{g}$ (Herman & Hlubina 2018), so quote the two separately. Unlike a fitted Dynes gap ratio, the gap here is not free: given $T_\mathrm{c}$ and $\alpha$, the gap equation fixes $\Delta(T)$ and the DOS.

`usadel` provides:

- `pair_angle(E, Delta, alpha)`: $(\sin\theta, \cos\theta)$. On the real axis it follows the root continuously from the exact solution $\sin\theta = 1$ at $E = 0$ along a dense ladder of energies. `matsubara=True` solves on the imaginary axis, where the physical root is the unique one with $\sin\theta \in (0, 1]$. For $E < 0$ it returns the value at $\lvert E\rvert$; the retarded function there is the complex conjugate, so conjugate before building signed coherence factors.
- `usadel_dos` ($\mathrm{Re}\cos\theta$) and `usadel_pair_weight` ($\mathrm{Im}\sin^2\theta$).
- `gap_self_consistent(T, T_c, alpha, Theta_D=252.0)`: the uniform form of the gap equation above, with the smooth Debye edge. The sum above $50(\Delta + \alpha)$ is evaluated exactly as a power series with Hurwitz zeta functions. `Theta_D = numpy.inf` gives the weak-coupling limit; the result depends on $\Theta_\mathrm{D}$ only at the level of $\alpha/k_\mathrm{B}\Theta_\mathrm{D}$.
- `suppressed_tc(T_c_clean, alpha)`: the physical $T_\mathrm{c}$. The `T_c` argument of `gap_self_consistent` is the pair-breaking-free value; near the transition the equation reduces to Abrikosov–Gor'kov, $\ln(T_{\mathrm{c}0}/T_\mathrm{c}) = \psi(1/2 + \alpha/2\pi k_\mathrm{B}T_\mathrm{c}) - \psi(1/2)$ (exactly so at $\Theta_\mathrm{D} = \infty$). At $\alpha/\Delta_0 = 0.1$ the suppression is 13 %, so compute gap ratios against `suppressed_tc`, not against the argument. N. Zobrist's [`superconductivity`](../references.md#superconductivity) package makes the same choice of argument.

`usadel_conductivity.complex_conductivity_usadel(T, Delta, alpha, omega)` evaluates the Mattis–Bardeen integrals of `conductivity.py` with the coherence factors replaced by $n = \cos\theta$ and $p = -i\sin\theta$. The factor $-i$ matters: above the gap $\sin\theta$ is imaginary, while the Dynes $p$ is real. In reduced units $e = E/\Delta$ the pair angle depends only on $a = \alpha/\Delta$, so one table of $n$ and $p$ per value of $a$ serves every temperature. The table is cached on the exact $a$, never a rounded one, to avoid the staircase described above. Its knots move linearly with $\Omega_\mathrm{g}(a)$ at fixed count, and it is interpolated by PCHIP, which does not overshoot below the square-root edge. The integrals are taken on knot-aligned panels with a 6-point Gauss–Legendre rule, so they are exact for the interpolant, and the table is the only approximation ($\lesssim4\times10^{-8}$ in $\sigma_2$). Further points:

- At $\alpha = 0$ the call goes to `conductivity.complex_conductivity` with $\Gamma = 0$, the same BCS model with the $1/\sqrt{\ }$ edge treated analytically.
- $\hbar\omega \geq 2\Delta$ raises `ValueError`; use `multilayer_conductivity` for pair-breaking frequencies.
- The integrals stop at $\lvert e\rvert = 100$. Because $\mathrm{Im}\,n$ and $\mathrm{Im}\,p$ fall only as $a/e^3$, this leaves $\sigma_2$ low by $\approx 2a/(\pi\,100^2) = 6.4\times10^{-5}a$, a constant factor that cancels in $\sigma_2(T)/\sigma_2(T_0)$.
- At low frequency and temperature, $\sigma_2(a)/\sigma_2(0) \to 1 - 4a/(3\pi)$: the Abrikosov–Gor'kov superfluid stiffness $\Delta(\pi/2 - 2a/3)$ (Skalski et al. 1964).
- `usadel_delta0_and_alpha(T_c, alpha_over_Delta0)` finds $\Delta_0$ and $\alpha$ for a given $\alpha/\Delta_0$ by fixed-point iteration, and `complex_conductivity_usadel_from_physical(T, T_c, alpha_over_Delta0, f_probe)` then solves $\Delta(T)$ at each temperature. Their `T_c` is passed to `gap_self_consistent` and is therefore the pair-breaking-free value; use `suppressed_tc` to relate it to a measured $T_\mathrm{c}$.

**When to use which.** For a single homogeneous film in a temperature-sweep fit, use `usadel_conductivity`: it is fast and smooth, and $\alpha/\Delta_0$ is one physical parameter. Use `usadel_multilayer` with `multilayer_conductivity` when the film is layered, when interfaces or thickness matter, when you need the current distribution, supercurrent or nonlinear inductance, Dynes broadening together with pair breaking, or $\hbar\omega > 2E_\mathrm{g}$.

## In the code

- [`Layer`, `Stack`, `UsadelOptions`](../api/models.md) (`mkidtools.models.usadel_multilayer`): material description and numerical controls; `n0_from_ev_um3` converts a DOS from 1/(eV µm³).
- [`stack_tc`](../api/models.md) (`mkidtools.models.usadel_multilayer`): critical temperature (and critical mode) from the linearized gap equation.
- [`solve_gap`](../api/models.md), [`fixed_gap`](../api/models.md), [`free_energy`](../api/models.md) (`mkidtools.models.usadel_multilayer`): self-consistent or prescribed $\Delta(z)$ and the Matsubara pair angles.
- [`solve_spectral`](../api/models.md), [`minigap`](../api/models.md), [`spectral_grid`](../api/models.md) (`mkidtools.models.usadel_multilayer`): retarded spectra, DOS and minigap.
- [`supercurrent`](../api/models.md) (`mkidtools.models.usadel_multilayer`): $j(z)$, sheet current, linear $L_\mathrm{k}$ and layer fractions.
- [`conductivity_profile`](../api/models.md), [`sheet_impedance`](../api/models.md), [`rf_current_fractions`](../api/models.md), [`GridOptions`](../api/models.md) (`mkidtools.models.multilayer_conductivity`): Nam conductivity through the thickness and the stack's impedance.
- [`stiffness`](../api/models.md), [`depairing_current`](../api/models.md), [`minigap_threshold`](../api/models.md), [`nonlinear_kinetic_inductance`](../api/models.md), [`ki_photon_scale`](../api/models.md) (`mkidtools.models.multilayer_kinetic_inductance`): current-dependent inductance, depairing and the resonator scale $n_\mathrm{KI}$.
- [`pair_angle`](../api/models.md), [`spectral_gap`](../api/models.md), [`gap_self_consistent`](../api/models.md), [`suppressed_tc`](../api/models.md) (`mkidtools.models.usadel`): uniform film with pair breaking.
- [`complex_conductivity_usadel`](../api/models.md), [`complex_conductivity_usadel_from_physical`](../api/models.md) (`mkidtools.models.usadel_conductivity`): Mattis–Bardeen conductivity with the pair-breaking DOS.
- [`swenson_a_from_ki_scale`](../api/models.md) (`mkidtools.models.energy`): Swenson $a$ from $n_\mathrm{KI}$.

## References

- [Usadel (1970)](../references.md#usadel1970): K. D. Usadel, Generalized diffusion equation for superconducting alloys, Phys. Rev. Lett. 25, 507.
- [Kupriyanov & Lukichev (1988)](../references.md#kupriyanov1988): M. Yu. Kupriyanov and V. F. Lukichev, Influence of boundary transparency on the critical current of "dirty" SS'S structures, Sov. Phys. JETP 67, 1163.
- [McMillan (1968)](../references.md#mcmillan1968): W. L. McMillan, Tunneling model of the superconducting proximity effect, Phys. Rev. 175, 537.
- [Belzig, Bruder & Schön (1996)](../references.md#belzig1996): W. Belzig, C. Bruder and G. Schön, Local density of states in a dirty normal metal connected to a superconductor, Phys. Rev. B 54, 9443.
- [Zhou et al. (1998)](../references.md#zhou1998): F. Zhou, P. Charlat, B. Spivak and B. Pannetier, Density of states in superconductor–normal metal–superconductor junctions, J. Low Temp. Phys. 110, 841.
- [Nazarov (1999)](../references.md#nazarov1999): Yu. V. Nazarov, Novel circuit theory of Andreev reflection, Superlattices Microstruct. 25, 1221.
- [Anthore, Pothier & Esteve (2003)](../references.md#anthore2003): A. Anthore, H. Pothier and D. Esteve, Density of states in a superconductor carrying a supercurrent, Phys. Rev. Lett. 90, 127001.
- [Abrikosov & Gor'kov (1961)](../references.md#abrikosov1961): A. A. Abrikosov and L. P. Gor'kov, Contribution to the theory of superconducting alloys with paramagnetic impurities, Sov. Phys. JETP 12, 1243.
- [Skalski, Betbeder-Matibet & Weiss (1964)](../references.md#skalski1964): S. Skalski, O. Betbeder-Matibet and P. R. Weiss, Properties of superconducting alloys containing paramagnetic impurities, Phys. Rev. 136, A1500.
- [Dynes, Narayanamurti & Garno (1978)](../references.md#dynes1978): R. C. Dynes, V. Narayanamurti and J. P. Garno, Direct measurement of quasiparticle-lifetime broadening in a strong-coupled superconductor, Phys. Rev. Lett. 41, 1509.
- [Mattis & Bardeen (1958)](../references.md#mattis1958): D. C. Mattis and J. Bardeen, Theory of the anomalous skin effect in normal and superconducting metals, Phys. Rev. 111, 412.
- [Nam (1967)](../references.md#nam1967): S. B. Nam, Theory of electromagnetic properties of superconducting and normal systems. I and II, Phys. Rev. 156, 470 and 487.
- [Li et al. (2025)](../references.md#li2025): X. Li, A. Suzuki and M. Garcia-Sciveres, arXiv:2502.19818 (v2, Sec. 3 and supplement: the Mattis–Bardeen integral conventions used here).
- [Herman & Hlubina (2018)](../references.md#herman2018): F. Herman and R. Hlubina, Thermodynamic properties of Dynes superconductors, Phys. Rev. B 97, 014517.
- [Zhao et al. (2018)](../references.md#zhao2018): S. Zhao, D. J. Goldie, S. Withington and C. N. Thomas, Exploring the performance of thin-film superconducting multilayers as kinetic inductance detectors for low-frequency detection, Supercond. Sci. Technol. 31, 015007.
- [Clem & Kogan (2012)](../references.md#clem2012): J. R. Clem and V. G. Kogan, Kinetic impedance and depairing in thin and narrow superconducting films, Phys. Rev. B 86, 174521.
- [Swenson et al. (2013)](../references.md#swenson2013): L. J. Swenson et al., Operation of a titanium nitride superconducting microresonator detector in the nonlinear regime, J. Appl. Phys. 113, 104501.
- [Moore & Spence (1980)](../references.md#moore1980): G. Moore and A. Spence, The calculation of turning points of nonlinear equations, SIAM J. Numer. Anal. 17, 567.
- [Baltensperger & Trummer (2003)](../references.md#baltensperger2003): R. Baltensperger and M. R. Trummer, Spectral differencing with a twist, SIAM J. Sci. Comput. 24, 1465.
- [Zobrist (2022)](../references.md#zobrist2022thesis): N. Zobrist, Improving the Resolving Power of Ultraviolet to Near-Infrared Microwave Kinetic Inductance Detectors, PhD thesis, University of California, Santa Barbara, Sec. 2.1.2.
- [superconductivity](../references.md#superconductivity): N. Zobrist, superconductivity (Python package, MIT), https://github.com/zobristnicholas/superconductivity.
