# Changelog

All notable changes to `mkidtools` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow semantic versioning.

## [0.1.0] — unreleased

First release for the lab. `mkidtools` is a cleaned-up, documented copy of an internal analysis package,
`mkid_sweep_fit` (snapshot `8b5edad`). The module layout, public function names, signatures and result classes are
unchanged, so code written for the internal package needs only the import name changed.

### Contents

- S21 resonator fitting for VNA and analog-readout (IQ mixer) data, with kinetic-inductance nonlinearity
  (`mkidtools.fitting.fit_s21`).
- Temperature-sweep fitting of f_r(T) and Q_i(T) to Dynes-broadened Mattis–Bardeen plus TLS models
  (`fit_resonator_sweep`), and joint power-sweep fitting with readout heating (`fit_power_sweep`,
  `fit_power_sweep_ladder`).
- Loaders for VNA CSV and NPZ sweeps and for analog-readout data in the mkidcalculator format (`mkidtools.io`).
- Resonator identification in wide feedline sweeps (`mkidtools.resonator_id`).
- Photon-pulse processing for the analog readout: coordinates, masks, templates, 1-D/2-D optimal filters, energy
  calibration and resolving power (`mkidtools.pulses`).
- Physics models: S21, nonlinearity, TLS, BCS gap, Mattis–Bardeen, readout heating, exact IQ inversion, multilayer
  Usadel proximity-effect solver and electrodynamics (`mkidtools.models`).
- Documentation site, nine tutorial notebooks, synthetic-data generators (`mkidtools.simulate`) and CI.
- Geometry layer of a quasi-static electromagnetic solver for planar resonators (`mkidtools.em`):
  layouts from GDSII (optional `em` extra, `gdstk`) or parametric generators (strip, plate, washer, CPW,
  quarter-wave CPW, lumped-element resonator, hybrid two-material resonator), materials and material maps,
  lattice detection, exact area-coverage rasterisation and island/feedline/ground classification. CPW line
  parameters from conformal maps and a thin-film (Pearl) cross-section solver valid for any Pearl length
  (`mkidtools.models.cpw`), checked against the conformal map and against Gao (2008) Fig. 3.9.
- Kinetic-inductance mode solver (`mkidtools.em.solve_layout`, `ModeSolver`): multi-material finite-volume
  kinetic operator, FFT method-of-moments capacitance, and inexact block inverse iteration for K φ = ω² C φ. Gives
  the resonance frequency, current density, kinetic-inductance fraction and effective squares per material, and
  the charge induced on the feedline. Changing a sheet inductance re-solves by Rayleigh–Ritz without new
  electrostatics; `infer_sheet_inductance` finds the L_s that matches a measured f_r; `richardson` extrapolates
  in the cell size. About 3 s for a 250 µm resonator at h = 1 and 0.5 µm on an 8-core laptop
  (`tools/bench_em.py`).
- Magnetic (geometric) inductance (`magnetics="first-order"` or `"self-consistent"`, `em.InductanceSolver`): for
  the mode's charges, the energy-minimising current on all metal (island, ground, feedline) by a stream-function
  solve with FFT partial inductances, so the ground plane's kinetic inductance and screening are included; zero
  fluxoid around holes; the Darwin (charging-current) energy with γ = (1 + ε_r²)/(1 + ε_r)². Gives the full α per
  material (the active α of hybrids), L_geo and currents on all metal. Checked against the 1-D thin-film CPW
  (quarter-wave resonator to 0.13–0.3 %) and the zero-thickness strip formula (0.09 %). About 1 s extra at
  h = 0.5 µm for a 250 µm resonator. `shapes.lekid(closed_cutout=True)` encloses the resonator in a ground
  ring, which carries a zero-fluxoid circulating current.
- Response to quasiparticles and pulse maps versus absorption position (`em.response_map`, `em.PulseMap`): the
  per-cell response of the mode (``d(δf/f)/dN = −S₂w/4N₀Δ₀At`` with ``w`` the cell's share of the inductive energy,
  summing to the usual −(α/2)S₂x_qp), and linear quasiparticle diffusion with uniform loss, evolved once as the
  adjoint problem by a shift-and-invert Lanczos exponential, so pulses, snapshots, matched-filter amplitudes and
  amplitude histograms for uniform illumination are available for every absorption point (≈0.1 s per map).
  Checked against dense matrix exponentials, forward diffusion from a point, and the 1-D Neumann series. Tutorial 08.
- Coupling quality factor (`em.coupling_q`):
  1/Q_c = (ω/2c)(Z₀q_fl² + Φ_fl²/Z₀), with the feedline charge from the method of moments and the linked flux by
  reciprocity against a 1 A line current through the window. The flux depends only on the line current's profile
  where it enters and leaves, not on its completion inside (checked to 1e-11). Z₀ and the current profile come from
  the feedline's cross-section at the window edge (`em.feedline_cross_section`, thin-film L′ and the exact TEM C′).
  Gives the capacitive and inductive parts separately; the inductive part dominates in an open-cutout
  lumped-element resonator. The return current's path sets the inductive part: by default (`ground="tied"`)
  the grounds on both sides of the feedline are shorted to each other at the window edge, as by a simulator's box
  walls or by crossovers on a chip; `ground="free"` keeps each ground's uniform-line share.
  `window_exchange="ground"` (in `solve_layout`, `ModeSolver` and `InductanceSolver`) ties the ground to an ideal
  conductor at the window edge, so return currents can pass between ground pieces there. Against Sonnet, with the
  grounds tied: 13 simulations of a hybrid lumped-element resonator family (Q_c 12k–86k) within 0.78–1.26, and
  seven single-film array resonators (six lumped, one shorted quarter-wave CPW; Q_c 19k–1.1M) within 0.74–1.24;
  f_r within 0.2 % of Sonnet after both are extrapolated to zero cell size (first family).
  `tools/export_em_validation_cases.py` writes GDS files and
  predictions for further comparisons. `shapes.lekid(double_meander=True)` draws the inductor as a doubled
  (bifilar) meander below a bus cut between its terminals, as in many array designs.
- Quasiparticle trapping in hybrid resonators (`em.TrappingPulseMap`, `em.FilmTransport`, `em.trapping_rates`):
  quasiparticles in the high-gap and the low-gap film diffuse and are lost in their own film; at contacts (overlaps,
  optionally only through a via layer, so that air bridges pass nothing, or edges of films drawn side by side) they
  cross one way into the low-gap film with a downconversion gain g (warned outside 1 ≤ g ≤ Δ_H/Δ_L, or for g > 1 when
  Δ_H < 3Δ_L), and an interface transmission velocity. In overlaps each film responds with its share of the parallel
  current. The non-symmetric rate matrix's adjoint exponential is computed by shift-and-invert Arnoldi, so pulses,
  snapshots, filter amplitudes and histograms are available for every absorption point (≈0.2–0.5 s per map);
  `trapped_quasiparticles` gives the yield of the trap per quasiparticle created in each cell. Checked against the
  analytic trapping probability of a strip, quasiparticle conservation at g = 1, a dense forward exponential, the
  transfer rate in an overlap, and the single-film pulse map. Pulse-map outputs (`mean_pulse`, `apply_filter`,
  `filtered_amplitude`, `amplitude_histogram`) can count per photon (`photon_energy=`). `Raster.mask` evaluates a
  layer expression on a raster. `shapes.lekid(double_meander=True, leg_length=...)` draws a compact, centred
  doubled meander (a long one of a high-L_s film is electrically long: its current varies along it). Tutorial 08,
  section 8.
- Bridges in the electromagnetic solver (`em.Bridge`, `em.find_bridges`, `Layout(bridges=...)`): airbridges and
  feedline crossovers as straps above the plane that join two ground contacts without touching what they cross.
  - Each carries one current with a lumped kinetic inductance: n_□·L_s of a material, counted in its α, or a fixed
    value such as 0 for aluminium.
  - Its magnetic interaction is that of a uniform strap at its height: in-plane partial inductance with a
    closed-form short-range height correction.
  - Conductors joined by bridges are neutral together, and bridge loops add unknowns to the stream-function solve
    with a near-exact block preconditioner.
  - `coupling_q`, the mode solver (α, `bridge_fraction`, `bridge_currents`) and `line_current` include them.
  - Without bridges, results are unchanged to rounding.
- Loaded-feedline parameters (`em.loaded_line_parameters`, `em.LoadedLine`): per-period series inductance and shunt
  capacitance, impedance and phase velocity of a feedline crossing the window. The resonator islands float (and the
  grounded-island capacitance is reported alongside), and couplers and bridges are included.
  - `InductanceSolver.complete` gives the energy-minimising completion of a given current (for example a
    transmission-line current entering and leaving the window). `InductanceSolver.energy_map` splits the inductive
    energy between the cells and the bridges.
  - `classify` accepts a feedline without an island, for a bare or loaded line; the mode solver still needs one.
- Lossless transmission-line cascades (`models.line_abcd`, `cascade_abcd`, `abcd_to_s`, `cascade_s_parameters`):
  ABCD matrices of line sections and S-parameters between real port impedances, for the feedline's transmission
  from per-period Z and v.
- Placement screen for loaded feedlines (`models.first_order_reflection`, `models.reflection_screen`,
  `ReflectionScreen`). It gives the first-order reflection Γ₁(f) = Σ rₖ e^{−2jωτₖ} of a chain of sections on the
  true frequency axis (any section lengths and velocities). It compares a placement with the mean of random
  reorders of the same sections: `ratio` is the in-band reflected power relative to a random order, and
  `contributions` gives each step's share at one frequency, to locate the sections behind a dip. The random-order
  reference is the exact average over all orders (`models.random_order_reflection`, a closed form that costs
  milliseconds and depends only on the set of sections); `n_shuffles=` gives a Monte Carlo average with its spread.
- Tutorial 9 (loaded feedlines and transmission ripple): per-row L and C of a feedline with coupling arms,
  airbridges and crossovers; arms sized for constant Q_c; the baseline S21 of 1000 resonators in three placements,
  the placement screen that explains the ripple, and a scan of tile sizes.

### Changes relative to the internal predecessor

- Import name `mkid_sweep_fit` → `mkidtools`. Logger names and the `engine` field written into pulse-reduction
  product metadata change accordingly.
- Not included (still internal research code): `models.qp_kinetics`, `models.driven_kinetics_bilayer`,
  `models.trap_kinetics`, `models.reaction_network`, `models.s_class`.
- `io.analog_readout`: `DEFAULT_RESONATORS` and three other constants describing one internal data set
  (temperature overrides, dropped blocks, acquisition notes) are removed, and `build_manifest` now requires an
  explicit `resonators` mapping instead of defaulting to that data set's resonators.
- `pulses.driver`: importing no longer fails on Windows (the Unix-only `resource` module is optional), and
  `reduce_tasks` restores the BLAS thread environment variables of the calling process when it finishes.
- `models.usadel` and `models.usadel_multilayer`: the BCS Debye cutoff is now k_B·Θ_D (ħω_D), as in
  Zobrist (2022) Eq. 2.7 and the `superconductivity` package. The internal package used π·k_B·Θ_D, a
  transcription slip. Because the coupling is calibrated from T_c with the same cutoff, results change by
  ≲ 4e-4 (relative): Δ, T_c, depairing current. Two side effects: `gap_self_consistent` now requires
  k_B·Θ_D ≥ 4(4Δ_guess + α), i.e. Θ_D ≳ 28 T_c (≈ 9 T_c before), which Nb only just meets; and the
  near-interface nodes of a transparent (R_B = 0) bilayer converge slightly more slowly.
- `models.usadel_multilayer`: the minigap fold refinement (`minigap`, `solve_spectral`) no longer raises
  "fold refinement did not converge" for weakly coupled stacks. There, κ ∝ e^{2ψ_max} (~R_B^{4/3} for
  TiN/Hf) stalls Newton above its fixed step floor, which made the failure erratic and platform-dependent;
  for TiN/Hf it covered R_B ≈ 4e-6–7e-5 Ω m². The same happened for nanometre-thin, stiff layers (the
  McMillan tests), whose E_g jitters by ~1e-10 at the floor; those failed on CI's Accelerate-backed numpy
  and passed by chance with OpenBLAS. The refinement now also stops when the componentwise backward error
  is at the rounding level (≤ n ε) and E moved by less than √ε relative. Results are bitwise unchanged
  wherever it converged before. 144 extreme-disparity S/N stacks that previously failed 4–7 times
  (depending on BLAS) now all converge, with E_g agreeing across BLAS builds to 5e-9.
- `models.multilayer_conductivity`: the peak grading of the energy grid now starts at 1e-12 of its segment
  (was 1e-7). That resolves the coherence peak of a high-gap layer behind an opaque interface, which is
  only about its McMillan coupling energy ħ/(4e²N₀dR_B) wide (26 peV for 13 nm TiN at R_B = 1e-7 Ω m²).
  - For TiN/Hf, σ₂ at the TiN nodes now matches the Matsubara stiffness to 1e-7 up to R_B = 1e-6. Before,
    it was 6e-5 off at 3e-8, and `conductivity_profile` raised "continuation stalled" from 1e-7 up.
  - Ordinary stacks change by ≤ 2e-10, and uniform or decoupled layers not at all.
  - `GridOptions.scaled` now refines the peak start as well.
  - A new `RuntimeWarning` flags a minigap edge whose turn-over from its BCS form is narrower than the
    knots next to it; σ at that layer is then off by more than 1e-7, up to ~1e-4. The edge start is
    unchanged, because θ just above a BCS-like edge is ill-conditioned and closer knots add noise.
  - The "continuation stalled" error from `solve_spectral` now names the energy and the likely cause.
- Licensed under GPL-3.0-only (the internal package claimed MIT), because parts are adapted from mkidcalculator,
  which is GPL-3.0. See `THIRD_PARTY_NOTICES.md`.
- New: `mkidtools.simulate`, `mkidtools.datasets`, `mkidtools.fitting.fit_s21_many`, `mkidtools.em`,
  `mkidtools.models.cpw`.
- Docstrings rewritten to remove references to internal data sets and analyses; no numerical code changed apart
  from the items above.
