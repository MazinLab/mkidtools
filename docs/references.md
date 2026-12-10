# References

This page lists the software and the literature that `mkidtools` builds on, and which modules use each entry; link
to an entry as `references.md#<id>` (for example `references.md#zmuidzinas2012`).

## Software this package builds on

All four packages are by Nicholas Zobrist.

- <a id="mkidcalculator"></a>**mkidcalculator**: <https://github.com/zobristnicholas/mkidcalculator>, GPL-3.0.
  Line references in `mkidtools` point at commit
  [`b6cfda7`](https://github.com/zobristnicholas/mkidcalculator/tree/b6cfda7ad351d71f78b1a99483402d0ec5c39c84).
  `mkidtools` adapts several parts of it (code structure or expressions taken from it):
    - the IQ-mixer model and its inverse, the full S21 model and the loop calibration (`models.s21`);
    - most of the photon-pulse chain in `pulses`: the optimal filters and noise spectra (`pulses.filters`), the
      mask metrics (`pulses.metrics`), baseline removal, peak alignment and the two-pass template
      (`pulses.template`, `pulses.reduce`), the analytic phase and dissipation (`pulses.coordinates`), the
      nonlinear-detuning solution `swenson_y_increasing` and the bias detuning `LoopParams.x_bias`
      (`pulses.loop`), and the energy-calibration spline and KDE resolving power (`pulses.resolution`);
    - the parameterisation of the temperature fit in `fitting.sweep_fit` (α through `tan(π(α − ½))`, the Dynes
      parameter through its square root, the gap ratio at fixed T_c).

    Other parts are independent code that follows its conventions: `io.analog_readout` reads the analog-readout
    file format the way mkidcalculator does, `models.tls` uses its TLS parameterisation and loss formula,
    `pulses.calibration` its KDE kernel-width rule, and `pulses.loop.LoopParams.from_mkc` its parameter names and
    units. Because parts of `mkidtools` derive from this GPL-3.0 code, `mkidtools` is licensed GPL-3.0. Details are
    in `THIRD_PARTY_NOTICES.md` in the repository root.

- <a id="loopfit"></a>**loopfit**: <https://github.com/zobristnicholas/loopfit>, MIT, commit
  [`300216b`](https://github.com/zobristnicholas/loopfit/tree/300216b0212b57abb8a240a596887bbd14772bea).
  The baseline, mixer, mixer inverse and calibration in `models.s21` are adapted from its
  `src/loopfit/ceres_fit.hpp` (the `models.s21` docstring maps its parameter names to loopfit's), and
  `fitting.s21_fit` uses its parameter bounds for the mixer imbalance.

- <a id="superconductivity"></a>**superconductivity**: <https://github.com/zobristnicholas/superconductivity>, MIT,
  commit [`1a87c7d`](https://github.com/zobristnicholas/superconductivity/tree/1a87c7dbc540652ead6e1803ecae243c5728c4ac).
  Two modules follow it:
    - `models.conductivity` reimplements its Dynes-broadened Mattis–Bardeen conductivity
      (`complex_conductivity.dynes_integral` and the Dynes kernels), with the same reduced variables and
      quadrature recipe;
    - `models.gap` follows its tabulated BCS gap (`gap_functions`).

    `models.usadel_multilayer` and `models.multilayer_conductivity` were checked against its multilayer code during
    development; their numerics are independent (Chebyshev collocation and Newton iteration).

- <a id="analogreadout"></a>**analogreadout**: <https://github.com/zobristnicholas/analogreadout>, GPL-3.0. This
  is the acquisition software that writes the files `io.analog_readout` reads. `mkidtools` contains none of its
  code.

## The MKID concept, reviews and theses

- <a id="day2003"></a>P. K. Day, H. G. LeDuc, B. A. Mazin, A. Vayonakis, and J. Zmuidzinas, "A broadband
  superconducting detector suitable for use in large arrays," *Nature* **425**, 817–821 (2003).
  [doi:10.1038/nature02037](https://doi.org/10.1038/nature02037)

    Background for the [MKID primer](background/mkid-primer.md): the MKID detection principle.

- <a id="zmuidzinas2012"></a>J. Zmuidzinas, "Superconducting microresonators: physics and applications,"
  *Annu. Rev. Condens. Matter Phys.* **3**, 169–214 (2012).
  [doi:10.1146/annurev-conmatphys-020911-125022](https://doi.org/10.1146/annurev-conmatphys-020911-125022)

    Used in: `models.mb_response`, `models.tls`, `models.energy`, `models.multilayer_kinetic_inductance`.

- <a id="gao2008thesis"></a>J. Gao, "The Physics of Superconducting Microwave Resonators," Ph.D. thesis,
  California Institute of Technology (2008).
  [doi:10.7907/RAT0-VM75](https://doi.org/10.7907/RAT0-VM75)

    Used in: `models.mb_response` (S₁, S₂ response coefficients), `models.tls` (Ch. 3),
    `models.temperature_model`.

- <a id="zobrist2022thesis"></a>N. Zobrist, "Improving the Resolving Power of Ultraviolet to Near-Infrared
  Microwave Kinetic Inductance Detectors," Ph.D. dissertation, University of California, Santa Barbara (2022),
  <https://escholarship.org/uc/item/0rw66345>. Also published as a book in the Springer Theses series (Springer,
  Cham, 2022), [doi:10.1007/978-3-031-17956-3](https://doi.org/10.1007/978-3-031-17956-3).

    Used in: `models.s21` (App. B), `models.nonlinearity`, `models.conductivity`, `models.gap`, `models.usadel`,
    `models.usadel_conductivity`, `models.temperature_model`, `models.iq_inversion`, `models.readout_forward`,
    `fitting.sweep_fit`, `pulses`.

- <a id="geerlings2013thesis"></a>K. Geerlings, "Improving Coherence of Superconducting Qubits and Resonators,"
  Ph.D. thesis, Yale University (2013). No DOI or online copy found.

    Background for `models.s21`: the asymmetric-coupling parameterisation. *(Unverified: whether this thesis is the
    Geerlings work that Zobrist (2022) cites for that parameterisation.)*

## Resonator S21 model and nonlinearity

- <a id="khalil2012"></a>M. S. Khalil, M. J. A. Stoutimore, F. C. Wellstood, and K. D. Osborn, "An analysis method
  for asymmetric resonator transmission applied to superconducting devices," *J. Appl. Phys.* **111**, 054510
  (2012). [doi:10.1063/1.3692073](https://doi.org/10.1063/1.3692073)

    Used in: `models.s21`, `models.iq_inversion`, `fitting._power_sweep_params`, and the derivation scripts
    `iq_inversion_d1.py` and `qp_heating_d1_energy.py`.

- <a id="probst2015"></a>S. Probst, F. B. Song, P. A. Bushev, A. V. Ustinov, and M. Weides, "Efficient and robust
  analysis of complex scattering data under noise in microwave resonators," *Rev. Sci. Instrum.* **86**, 024706
  (2015). [doi:10.1063/1.4907935](https://doi.org/10.1063/1.4907935)

    Used in: `models.tls` (internal power), `models.energy`.

- <a id="pozar2011"></a>D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, Hoboken, NJ, 2011),
  ISBN 978-0-470-63155-3.

    Background for `models.s21`: the ABCD and scattering-matrix derivation of the S21 model. Used in:
    `models.transmission_line` (ABCD matrices of line sections), `em.line` (periodic structures).

- <a id="frickey1994"></a>D. A. Frickey, "Conversions between S, Z, Y, h, ABCD, and T parameters which are valid for
  complex source and load impedances," *IEEE Trans. Microw. Theory Tech.* **42**, 205–211 (1994).
  [doi:10.1109/22.275248](https://doi.org/10.1109/22.275248)

    Used in: `models.transmission_line` (S-parameters from ABCD between unequal port impedances).

- <a id="swenson2013"></a>L. J. Swenson, P. K. Day, B. H. Eom, et al., "Operation of a titanium nitride
  superconducting microresonator detector in the nonlinear regime," *J. Appl. Phys.* **113**, 104501 (2013).
  [doi:10.1063/1.4794808](https://doi.org/10.1063/1.4794808)

    Used in: `models.nonlinearity`, `models.s21`, `models.energy`, `models.self_consistent`,
    `models.multilayer_kinetic_inductance`, `models.iq_inversion`, `fitting.s21_fit`, `fitting.power_sweep_init`,
    `pulses.loop`, `pulses.coordinates`.

- <a id="mccarrick2014"></a>H. McCarrick, D. Flanigan, G. Jones, et al., "Horn-coupled, commercially-fabricated
  aluminum lumped-element kinetic inductance detectors for millimeter wavelengths," *Rev. Sci. Instrum.* **85**,
  123117 (2014). [doi:10.1063/1.4903855](https://doi.org/10.1063/1.4903855)

    Used in: `pulses.loop` (closed-form root of the Swenson cubic), `models.nonlinearity`.

- <a id="suh2004"></a>W. Suh, Z. Wang, and S. Fan, "Temporal coupled-mode theory and the presence of
  non-orthogonal modes in lossless multimode cavities," *IEEE J. Quantum Electron.* **40**, 1511–1518 (2004).
  [doi:10.1109/JQE.2004.834773](https://doi.org/10.1109/JQE.2004.834773)

    Used in: `models.iq_inversion`, `models.readout_forward`, `pulses.synthetic` (coupled-mode theory with a
    background scattering matrix).

- <a id="yurke2006"></a>B. Yurke and E. Buks, "Performance of cavity-parametric amplifiers, employing Kerr
  nonlinearites, in the presence of two-photon loss," *J. Lightwave Technol.* **24**, 5054–5066 (2006).
  [doi:10.1109/JLT.2006.884490](https://doi.org/10.1109/JLT.2006.884490)

    Background for `models.self_consistent`: the bistability (cusp) criterion with nonlinear damping, derived in
    `qp_heating_d6_bistability.py`.

## Superconductivity

### BCS, Mattis–Bardeen and Dynes

- <a id="bcs1957"></a>J. Bardeen, L. N. Cooper, and J. R. Schrieffer, "Theory of superconductivity," *Phys. Rev.*
  **108**, 1175–1204 (1957). [doi:10.1103/PhysRev.108.1175](https://doi.org/10.1103/PhysRev.108.1175)

    Used in: `models.gap`, `models.usadel_multilayer` (BCS coupling and gap ratio).

- <a id="mattis1958"></a>D. C. Mattis and J. Bardeen, "Theory of the anomalous skin effect in normal and
  superconducting metals," *Phys. Rev.* **111**, 412–417 (1958).
  [doi:10.1103/PhysRev.111.412](https://doi.org/10.1103/PhysRev.111.412)

    Used in: `models.conductivity`, `models.gap`, `models.mb_response`, `models.temperature_model`,
    `models.usadel_conductivity`, `models.multilayer_conductivity`, `models.quasiparticle`, `fitting.sweep_fit`.

- <a id="nam1967"></a>S. B. Nam, "Theory of electromagnetic properties of superconducting and normal systems. I,"
  *Phys. Rev.* **156**, 470–486 (1967), [doi:10.1103/PhysRev.156.470](https://doi.org/10.1103/PhysRev.156.470);
  and "Theory of electromagnetic properties of strong-coupling and impure superconductors. II," *Phys. Rev.*
  **156**, 487–493 (1967), [doi:10.1103/PhysRev.156.487](https://doi.org/10.1103/PhysRev.156.487).

    Used in: `models.conductivity`, `models.multilayer_conductivity`, `models.usadel_multilayer` (Nam coherence
    factors), and the derivation script `usadel_multilayer_d7_nam_kk_and_slab.py`.

- <a id="dynes1978"></a>R. C. Dynes, V. Narayanamurti, and J. P. Garno, "Direct measurement of
  quasiparticle-lifetime broadening in a strong-coupled superconductor," *Phys. Rev. Lett.* **41**, 1509–1512
  (1978). [doi:10.1103/PhysRevLett.41.1509](https://doi.org/10.1103/PhysRevLett.41.1509)

    Used in: `models.conductivity`, `models.temperature_model`, `fitting.sweep_fit`; also used for comparison in
    `models.usadel` and `models.usadel_conductivity`.

- <a id="zemlicka2015"></a>M. Žemlička, P. Neilinger, M. Trgala, et al., "Finite quasiparticle lifetime in
  disordered superconductors," *Phys. Rev. B* **92**, 224506 (2015).
  [doi:10.1103/PhysRevB.92.224506](https://doi.org/10.1103/PhysRevB.92.224506)

    Background for `models.conductivity`: the Mattis–Bardeen conductivity with a Dynes-broadened density of states.

- <a id="herman2017"></a>F. Herman and R. Hlubina, "Electromagnetic properties of impure superconductors with
  pair-breaking processes," *Phys. Rev. B* **96**, 014509 (2017).
  [doi:10.1103/PhysRevB.96.014509](https://doi.org/10.1103/PhysRevB.96.014509)

    Used in: `models.conductivity` (normalisation of the Dynes conductivity kernel).

- <a id="herman2018"></a>F. Herman and R. Hlubina, "Thermodynamic properties of Dynes superconductors," *Phys.
  Rev. B* **97**, 014517 (2018). [doi:10.1103/PhysRevB.97.014517](https://doi.org/10.1103/PhysRevB.97.014517),
  [arXiv:1710.03465](https://arxiv.org/abs/1710.03465)

    Used in: `models.usadel` (thermodynamic gap ratio versus spectral gap edge).

- <a id="gao2008jltp"></a>J. Gao, J. Zmuidzinas, A. Vayonakis, P. Day, B. Mazin, and H. Leduc, "Equivalence of the
  effects on the complex conductivity of superconductor due to temperature change and external pair breaking,"
  *J. Low Temp. Phys.* **151**, 557–563 (2008).
  [doi:10.1007/s10909-007-9688-z](https://doi.org/10.1007/s10909-007-9688-z)

    Used in: `models.mb_response` (`gao_response_coefficients`).

- <a id="li2025"></a>X. Li, A. Suzuki, and M. Garcia-Sciveres, "Low Tc hafnium kinetic inductance device with high
  internal quality factor," arXiv:2502.19818 (2025), preprint.
  [arXiv:2502.19818](https://arxiv.org/abs/2502.19818)

    Used in: `models.conductivity`, `models.gap`, `models.usadel_conductivity`, `models.multilayer_conductivity`,
    `models.temperature_model`, `models.s21`, `fitting.sweep_fit`. `mkidtools` cites sections of v2 and of its
    supplement.

- <a id="kerr1999"></a>A. R. Kerr, "Surface impedance of superconductors and normal conductors in EM simulators,"
  MMA Memo No. 245, National Radio Astronomy Observatory (1999).
  <https://library.nrao.edu/public/memos/alma/main/memo245.pdf>

    Used in: `models.multilayer_conductivity` (sheet and surface impedance).

### Pair breaking, the Usadel equation and the proximity effect

- <a id="abrikosov1961"></a>A. A. Abrikosov and L. P. Gor'kov, "Contribution to the theory of superconducting alloys
  with paramagnetic impurities," *Zh. Eksp. Teor. Fiz.* **39**, 1781 (1960) [*Sov. Phys. JETP* **12**, 1243–1253
  (1961)]. *(Unverified: no DOI, and no publisher page was found. The volume and pages agree across several citing
  papers.)*

    Used in: `models.usadel`, `models.usadel_conductivity`, and the derivation script
    `usadel_multilayer_d5_fold_and_symmetry.py` (spectral gap and T_c suppression under pair breaking).

- <a id="skalski1964"></a>S. Skalski, O. Betbeder-Matibet, and P. R. Weiss, "Properties of superconducting alloys
  containing paramagnetic impurities," *Phys. Rev.* **136**, A1500–A1518 (1964).
  [doi:10.1103/PhysRev.136.A1500](https://doi.org/10.1103/PhysRev.136.A1500)

    Used in: `models.usadel_conductivity` (weak pair-breaking limit of σ₂, slope −4/(3π)).

- <a id="maki1969"></a>K. Maki, "Gapless superconductivity," in *Superconductivity*, Vol. 2, edited by
  R. D. Parks (Marcel Dekker, New York, 1969). Page numbers not verified.

    Used in: `models.usadel` (spectral gap under pair breaking).

- <a id="usadel1970"></a>K. D. Usadel, "Generalized diffusion equation for superconducting alloys," *Phys. Rev.
  Lett.* **25**, 507–509 (1970). [doi:10.1103/PhysRevLett.25.507](https://doi.org/10.1103/PhysRevLett.25.507)

    Used in: `models.usadel`, `models.usadel_multilayer`.

- <a id="mcmillan1968"></a>W. L. McMillan, "Tunneling model of the superconducting proximity effect," *Phys. Rev.*
  **175**, 537–542 (1968). [doi:10.1103/PhysRev.175.537](https://doi.org/10.1103/PhysRev.175.537)

    Used in: `models.usadel_multilayer` (thin-layer limit and minigap), and the derivation script
    `usadel_multilayer_d4_mcmillan_minigap.py`.

- <a id="kupriyanov1988"></a>M. Yu. Kupriyanov and V. F. Lukichev, "Influence of boundary transparency on the
  critical current of 'dirty' SS'S structures," *Zh. Eksp. Teor. Fiz.* **94**(6), 139 (1988) [*Sov. Phys. JETP*
  **67**(6), 1163 (1988)]. <http://www.jetp.ras.ru/cgi-bin/e/index/e/67/6/p1163?a=list>

    Used in: `models.usadel_multilayer`, `models.multilayer_conductivity` (interface boundary condition), and the
    derivation script `usadel_multilayer_d1_boundary_conditions.py`.

- <a id="martinis2000"></a>J. M. Martinis, G. C. Hilton, K. D. Irwin, and D. A. Wollman, "Calculation of T_C in a
  normal-superconductor bilayer using the microscopic-based Usadel theory," *Nucl. Instrum. Methods Phys. Res. A*
  **444**, 23–27 (2000). [doi:10.1016/S0168-9002(99)01320-0](https://doi.org/10.1016/S0168-9002(99)01320-0)

    Used in: tutorial 6 (bilayer T_c versus thickness ratio), for comparison with `models.usadel_multilayer`.

- <a id="belzig1996"></a>W. Belzig, C. Bruder, and G. Schön, "Local density of states in a dirty normal metal
  connected to a superconductor," *Phys. Rev. B* **54**, 9443–9448 (1996).
  [doi:10.1103/PhysRevB.54.9443](https://doi.org/10.1103/PhysRevB.54.9443)

    Used in: `models.usadel_multilayer`.

- <a id="zhou1998"></a>F. Zhou, P. Charlat, B. Spivak, and B. Pannetier, "Density of states in
  superconductor-normal metal-superconductor junctions," *J. Low Temp. Phys.* **110**, 841–850 (1998).
  [doi:10.1023/A:1022628927203](https://doi.org/10.1023/A:1022628927203)

    Used in: `models.usadel_multilayer`, and the derivation script `usadel_multilayer_d4_mcmillan_minigap.py`
    (minigap of a normal layer).

- <a id="nazarov1999"></a>Yu. V. Nazarov, "Novel circuit theory of Andreev reflection," *Superlattices
  Microstruct.* **25**, 1221–1231 (1999). [doi:10.1006/spmi.1999.0738](https://doi.org/10.1006/spmi.1999.0738)

    Background for `models.usadel_multilayer`: the generalised interface boundary conditions for transparent
    interfaces, which are not implemented (the solver uses the Kupriyanov–Lukichev conditions; see
    [Proximity effect](background/proximity-effect.md)).

- <a id="anthore2003"></a>A. Anthore, H. Pothier, and D. Esteve, "Density of states in a superconductor carrying a
  supercurrent," *Phys. Rev. Lett.* **90**, 127001 (2003).
  [doi:10.1103/PhysRevLett.90.127001](https://doi.org/10.1103/PhysRevLett.90.127001)

    Used in: `models.usadel_multilayer` (depairing by a supercurrent), `models.multilayer_kinetic_inductance`, and
    the derivation script `usadel_multilayer_d3_supercurrent.py`.

- <a id="clem2012"></a>J. R. Clem and V. G. Kogan, "Kinetic impedance and depairing in thin and narrow
  superconducting films," *Phys. Rev. B* **86**, 174521 (2012).
  [doi:10.1103/PhysRevB.86.174521](https://doi.org/10.1103/PhysRevB.86.174521)

    Used in: `models.multilayer_kinetic_inductance` (current dependence of the kinetic inductance), and the
    derivation script `usadel_multilayer_d6_rf_kinetic_inductance.py`.

- <a id="zhao2018"></a>S. Zhao, D. J. Goldie, S. Withington, and C. N. Thomas, "Exploring the performance of
  thin-film superconducting multilayers as kinetic inductance detectors for low-frequency detection," *Supercond.
  Sci. Technol.* **31**, 015007 (2018).
  [doi:10.1088/1361-6668/aa94b7](https://doi.org/10.1088/1361-6668/aa94b7)

    Used in: `models.usadel_multilayer`, `models.multilayer_conductivity` (conductivity through the stack and the
    surface impedance).

## Two-level systems

- <a id="pappas2011"></a>D. P. Pappas, M. R. Vissers, D. S. Wisbey, J. S. Kline, and J. Gao, "Two level system loss
  in superconducting microwave resonators," *IEEE Trans. Appl. Supercond.* **21**, 871–874 (2011).
  [doi:10.1109/TASC.2010.2097578](https://doi.org/10.1109/TASC.2010.2097578)

    Used in: `models.tls` (standard TLS frequency shift and loss).

- <a id="wang2009"></a>H. Wang, M. Hofheinz, J. Wenner, et al., "Improving the coherence time of superconducting
  coplanar resonators," *Appl. Phys. Lett.* **95**, 233508 (2009).
  [doi:10.1063/1.3273372](https://doi.org/10.1063/1.3273372)

    Used in: `models.tls` (saturation exponent β₂).

- <a id="burnett2014"></a>J. Burnett, L. Faoro, I. Wisby, et al., "Evidence for interacting two-level systems from
  the 1/f noise of a superconducting resonator," *Nat. Commun.* **5**, 4119 (2014).
  [doi:10.1038/ncomms5119](https://doi.org/10.1038/ncomms5119)

    Used in: `models.tls` (temperature exponent β₁ of the TLS dephasing rate).

- <a id="bruno2015"></a>A. Bruno, G. de Lange, S. Asaad, K. L. van der Enden, N. K. Langford, and L. DiCarlo,
  "Reducing intrinsic loss in superconducting resonators by surface treatment and deep etching of silicon
  substrates," *Appl. Phys. Lett.* **106**, 182601 (2015).
  [doi:10.1063/1.4919761](https://doi.org/10.1063/1.4919761)

    Used in: `models.tls` (internal power and photon number).

- <a id="burnett2016"></a>J. Burnett, L. Faoro, and T. Lindström, "Analysis of high quality superconducting
  resonators: consequences for TLS properties in amorphous oxides," *Supercond. Sci. Technol.* **29**, 044008
  (2016). [doi:10.1088/0953-2048/29/4/044008](https://doi.org/10.1088/0953-2048/29/4/044008)

    Used in: `models.tls` (limits of the standard tunnelling model).

- <a id="crowley2023"></a>K. D. Crowley, R. A. McLellan, A. Dutta, et al., "Disentangling losses in tantalum
  superconducting circuits," *Phys. Rev. X* **13**, 041005 (2023).
  [doi:10.1103/PhysRevX.13.041005](https://doi.org/10.1103/PhysRevX.13.041005)

    Used in: `models.tls` (generalised TLS form), `models.temperature_model`, `models.self_consistent`,
    `fitting.sweep_fit`, `fitting.power_sweep_fit`.

- <a id="tai2024"></a>T. Tai, J. Cai, and S. M. Anlage, "Anomalous loss reduction below two-level system saturation
  in aluminum superconducting resonators," *Adv. Quantum Technol.* **7**, 2200145 (2024), published online 2023.
  [doi:10.1002/qute.202200145](https://doi.org/10.1002/qute.202200145)

    Used in: `models.tls` (temperature exponent p of the TLS amplitude).

- <a id="alexander2025"></a>A. Alexander, C. G. Weddle, and C. J. K. Richardson, "Power and temperature dependent
  model for high Q superconductor resonators," *APL Quantum* **2**, 036102 (2025).
  [doi:10.1063/5.0273506](https://doi.org/10.1063/5.0273506), [arXiv:2205.06291](https://arxiv.org/abs/2205.06291)

    Used in: `models.tls` (sign changes of β₁, attributed to TLS–TLS interactions).

## Quasiparticle dynamics and readout heating

- <a id="rothwarf1967"></a>A. Rothwarf and B. N. Taylor, "Measurement of recombination lifetimes in
  superconductors," *Phys. Rev. Lett.* **19**, 27–30 (1967).
  [doi:10.1103/PhysRevLett.19.27](https://doi.org/10.1103/PhysRevLett.19.27)

    Used in: `models.quasiparticle`, `models.self_consistent`, `models.readout_forward`, `fitting.power_sweep_fit`,
    `fitting._power_sweep_params`, and the derivation script `qp_heating_d2_rothwarf_taylor.py`.

- <a id="kaplan1976"></a>S. B. Kaplan, C. C. Chi, D. N. Langenberg, J. J. Chang, S. Jafarey, and D. J. Scalapino,
  "Quasiparticle and phonon lifetimes in superconductors," *Phys. Rev. B* **14**, 4854–4873 (1976).
  [doi:10.1103/PhysRevB.14.4854](https://doi.org/10.1103/PhysRevB.14.4854)

- <a id="booth1987"></a>N. E. Booth, "Quasiparticle trapping and the quasiparticle multiplier," *Appl. Phys. Lett.*
  **50**, 293–295 (1987). [doi:10.1063/1.98229](https://doi.org/10.1063/1.98229)

    Used in: `em.trapping` (one-way trapping into a lower-gap film; multiplication when Δ_H > 3Δ_L, bounded by
    Δ_H/Δ_L).

- <a id="kozorezov2000"></a>A. G. Kozorezov, A. F. Volkov, J. K. Wigmore, A. Peacock, A. Poelaert, and R. den Hartog,
  "Quasiparticle-phonon downconversion in nonequilibrium superconductors," *Phys. Rev. B* **61**, 11807–11819
  (2000). [doi:10.1103/PhysRevB.61.11807](https://doi.org/10.1103/PhysRevB.61.11807)

    Used in: `em.trapping` (the downconversion cascade and phonon loss behind the gain).

- <a id="mazin2006"></a>B. A. Mazin, M. E. Eckart, B. Bumble, S. Golwala, P. K. Day, J. Zmuidzinas, and
  F. A. Harrison, "Position sensitive x-ray spectrophotometer using microwave kinetic inductance detectors,"
  *Appl. Phys. Lett.* **89**, 222507 (2006). [doi:10.1063/1.2390664](https://doi.org/10.1063/1.2390664)

    Used in: `em.trapping` (quasiparticles from a high-gap absorber trapped in low-gap resonators; diffusion and
    loss fitted to position-dependent pulses).

    Used in: `models.quasiparticle`, `fitting.power_sweep_fit` (recombination constant and lifetime scaling), and
    the derivation script `qp_heating_d2_rothwarf_taylor.py`.

- <a id="chang1977"></a>J.-J. Chang and D. J. Scalapino, "Kinetic-equation approach to nonequilibrium
  superconductivity," *Phys. Rev. B* **15**, 2651–2670 (1977).
  [doi:10.1103/PhysRevB.15.2651](https://doi.org/10.1103/PhysRevB.15.2651)

    Background for `models.quasiparticle`: the recombination-rate convention used in
    `qp_heating_d2_rothwarf_taylor.py`.

- <a id="devisser2010"></a>P. J. de Visser, S. Withington, and D. J. Goldie, "Readout-power heating and hysteretic
  switching between thermal quasiparticle states in kinetic inductance detectors," *J. Appl. Phys.* **108**,
  114504 (2010). [doi:10.1063/1.3517152](https://doi.org/10.1063/1.3517152)

    Used in: `models.self_consistent`, and the derivation script `qp_heating_d2_rothwarf_taylor.py`.

- <a id="goldie2013"></a>D. J. Goldie and S. Withington, "Non-equilibrium superconductivity in quantum-sensing
  superconducting resonators," *Supercond. Sci. Technol.* **26**, 015004 (2013).
  [doi:10.1088/0953-2048/26/1/015004](https://doi.org/10.1088/0953-2048/26/1/015004)

    Used in: `models.mb_response` (non-equilibrium response with a general f(E)), `models.self_consistent`.

- <a id="guruswamy2014"></a>T. Guruswamy, D. J. Goldie, and S. Withington, "Quasiparticle generation efficiency
  in superconducting thin films," *Supercond. Sci. Technol.* **27**, 055012 (2014).
  [doi:10.1088/0953-2048/27/5/055012](https://doi.org/10.1088/0953-2048/27/5/055012)

    Background for the [MKID primer](background/mkid-primer.md): the efficiency η in N_qp ≈ ηE/Δ for the
    quasiparticles created by an absorbed photon.

- <a id="guruswamy2015"></a>T. Guruswamy, D. J. Goldie, and S. Withington, "Nonequilibrium superconducting thin
  films with sub-gap and pair-breaking photon illumination," *Supercond. Sci. Technol.* **28**, 054002 (2015).
  [doi:10.1088/0953-2048/28/5/054002](https://doi.org/10.1088/0953-2048/28/5/054002),
  [arXiv:1501.01831](https://arxiv.org/abs/1501.01831)

    Background for `models.quasiparticle`: the pair-breaking efficiency of absorbed readout power.

- <a id="thomas2020"></a>C. N. Thomas, S. Withington, Z. Sun, T. Skyrme, and D. J. Goldie, "Nonlinear effects in
  superconducting thin film microwave resonators," *New J. Phys.* **22**, 073028 (2020).
  [doi:10.1088/1367-2630/ab97e8](https://doi.org/10.1088/1367-2630/ab97e8)

    Used in: `models.self_consistent`, `fitting.power_sweep_fit`, and the derivation scripts `qp_heating_d2`,
    `qp_heating_d4` and `qp_heating_d5`.

- <a id="derooij2025"></a>S. A. H. de Rooij, J. J. A. Baselmans, J. Bueno, V. Murugesan, D. J. Thoen, and P. J. de
  Visser, "Volume dependence of microwave-induced excess quasiparticles in superconducting resonators," *Phys. Rev.
  Applied* **24**, 024007 (2025). [doi:10.1103/6h78-ypgn](https://doi.org/10.1103/6h78-ypgn)

    Used in: `models.quasiparticle` (direct readout generation channel).

- <a id="sun2026a"></a>Z. Sun, S. Withington, and S. Zhao, "Quasiparticle quality factors in superconducting
  resonators: effects of bath temperature and readout power," arXiv:2605.08591 (2026), preprint.
  [arXiv:2605.08591](https://arxiv.org/abs/2605.08591)

    Used in: the derivation script `qp_heating_d2_rothwarf_taylor.py`. Background for `models.quasiparticle` and
    `fitting.power_sweep_fit` (the heating power scale).

- <a id="sun2026b"></a>Z. Sun, G. Dai, X. Geng, et al., "Oval-shaped resonance distortion as a signature of
  quasiparticle heating effect in a niobium superconducting resonator," arXiv:2607.17791 (2026), preprint.
  [arXiv:2607.17791](https://arxiv.org/abs/2607.17791)

    Used in: the derivation script `qp_heating_d5_limits.py` (detuning-dependent heating balance).

- <a id="segev2007"></a>E. Segev, B. Abdo, O. Shtempluck, and E. Buks, "Thermal instability and self-sustained
  modulation in superconducting NbN stripline resonators," *J. Phys.: Condens. Matter* **19**, 096206 (2007).
  [doi:10.1088/0953-8984/19/9/096206](https://doi.org/10.1088/0953-8984/19/9/096206)

    Background for `models.self_consistent`: thermal self-oscillation, the regime flagged as `fast_unstable`.

## Pulse processing and energy resolution

- <a id="zobrist2021"></a>N. Zobrist, N. Klimovich, B. Eom, G. Coiffard, M. Daal, N. Swimmer, S. Steiger,
  B. Bumble, H. G. LeDuc, P. K. Day, and B. A. Mazin, "Improving the dynamic range of single photon counting
  kinetic inductance detectors," *J. Astron. Telesc. Instrum. Syst.* **7**, 010501 (2021).
  [doi:10.1117/1.JATIS.7.1.010501](https://doi.org/10.1117/1.JATIS.7.1.010501),
  [arXiv:2012.05192](https://arxiv.org/abs/2012.05192)

    Used in: `models.iq_inversion`, `pulses.coordinates`, `pulses.reduce`, and the derivation script
    `iq_inversion_d1.py`.

- <a id="welch1967"></a>P. Welch, "The use of fast Fourier transform for the estimation of power spectra: a method
  based on time averaging over short, modified periodograms," *IEEE Trans. Audio Electroacoust.* **15**, 70–73
  (1967). [doi:10.1109/TAU.1967.1161901](https://doi.org/10.1109/TAU.1967.1161901)

    Used in: `pulses.filters`, `pulses.refilter`, `pulses.reduce` (noise spectra).

- <a id="scott1992"></a>D. W. Scott, *Multivariate Density Estimation: Theory, Practice, and Visualization* (Wiley,
  New York, 1992). [doi:10.1002/9780470316849](https://doi.org/10.1002/9780470316849)

    Used in: `pulses.resolution`, `pulses.calibration`, `pulses.metrics` (Scott's bandwidth rule for the KDE).

- <a id="otsu1979"></a>N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst. Man
  Cybern.* **9**, 62–66 (1979). [doi:10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)

    Used in: `pulses.metrics` (`source_on_changepoint`).

- <a id="efron1979"></a>B. Efron, "Bootstrap methods: another look at the jackknife," *Ann. Stat.* **7**, 1–26
  (1979). [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)

    Used in: `pulses.resolution`, `pulses.calibration`, `pulses.averages` (bootstrap uncertainties).

## Electromagnetics of planar resonators

- <a id="pearl1964"></a>J. Pearl, "Current distribution in superconducting films carrying quantized fluxoids,"
  *Appl. Phys. Lett.* **5**, 65–66 (1964). [doi:10.1063/1.1754056](https://doi.org/10.1063/1.1754056)

    Used in: `models.cpw`, `em.layout` (Pearl length Λ = 2λ²/d = 2L_s/μ₀ of a thin film).

- <a id="ghione1984"></a>G. Ghione and C. Naldi, "Analytical formulas for coplanar lines in hybrid and monolithic
  MICs," *Electron. Lett.* **20**, 179–181 (1984).

    Used in: `models.cpw` (conformal-mapping modulus with finite ground planes).

- <a id="simons2001"></a>R. N. Simons, *Coplanar Waveguide Circuits, Components, and Systems* (Wiley, New York, 2001),
  Ch. 2. [doi:10.1002/0471224758](https://doi.org/10.1002/0471224758)

    Used in: `models.cpw` (partial-capacitance formulas for finite and conductor-backed substrates).

- <a id="clem2013"></a>J. R. Clem, "Inductances and attenuation constant for a thin-film superconducting coplanar
  waveguide resonator," *J. Appl. Phys.* **113**, 013910 (2013).
  [doi:10.1063/1.4773070](https://doi.org/10.1063/1.4773070)

    Used in: `models.cpw` (the thin-film integral equation solved by `thin_film_line_inductance`).

- <a id="jaycox1981"></a>J. M. Jaycox and M. B. Ketchen, "Planar coupling scheme for ultra low noise DC SQUIDs,"
  *IEEE Trans. Magn.* **17**, 400–403 (1981).

    Used in: `em.shapes` (hole inductance ≈ 1.25 μ₀a of a square washer, a test case for the magnetic solver).

## Numerical methods and model selection

- <a id="golub1973"></a>G. H. Golub and V. Pereyra, "The differentiation of pseudo-inverses and nonlinear least
  squares problems whose variables separate," *SIAM J. Numer. Anal.* **10**, 413–432 (1973).
  [doi:10.1137/0710036](https://doi.org/10.1137/0710036)

    Used in: `fitting._varpro`, `fitting.power_sweep_fit` (variable projection).

- <a id="golub2003"></a>G. Golub and V. Pereyra, "Separable nonlinear least squares: the variable projection method
  and its applications," *Inverse Probl.* **19**, R1–R26 (2003).
  [doi:10.1088/0266-5611/19/2/201](https://doi.org/10.1088/0266-5611/19/2/201)

    Used in: `fitting._varpro`, `fitting.power_sweep_fit`.

- <a id="halir1998"></a>R. Halíř and J. Flusser, "Numerically stable direct least squares fitting of ellipses," in
  *Proc. 6th Int. Conf. in Central Europe on Computer Graphics and Visualization (WSCG '98)*, Plzeň, pp. 125–132
  (1998). <https://invenio.nusl.cz/record/34599>

    Used in: `fitting.s21_fit` (`guess_mixer_imbalance`).

- <a id="baltensperger2003"></a>R. Baltensperger and M. R. Trummer, "Spectral differencing with a twist," *SIAM J.
  Sci. Comput.* **24**, 1465–1487 (2003).
  [doi:10.1137/S1064827501388182](https://doi.org/10.1137/S1064827501388182)

    Used in: `models.usadel_multilayer` (Chebyshev differentiation matrix).

- <a id="moore1980"></a>G. Moore and A. Spence, "The calculation of turning points of nonlinear equations," *SIAM J.
  Numer. Anal.* **17**, 567–576 (1980). [doi:10.1137/0717048](https://doi.org/10.1137/0717048)

    Used in: `models.usadel_multilayer` (fold of the minigap edge).

- <a id="oettli1964"></a>W. Oettli and W. Prager, "Compatibility of approximate solution of linear equations with
  given error bounds for coefficients and right-hand sides," *Numer. Math.* **6**, 405–409 (1964).
  [doi:10.1007/BF01386090](https://doi.org/10.1007/BF01386090)

    Used in: `models.usadel_multilayer` (componentwise backward error that stops the fold refinement).

- <a id="higham2002"></a>N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (SIAM, Philadelphia,
  2002), Ch. 7. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)

    Used in: `models.usadel_multilayer` (componentwise backward error that stops the fold refinement).

- <a id="dowell1971"></a>M. Dowell and P. Jarratt, "A modified regula falsi method for computing the root of an
  equation," *BIT* **11**, 168–174 (1971). [doi:10.1007/BF01934364](https://doi.org/10.1007/BF01934364)

    Used in: `models.self_consistent` (Illinois root finder).

- <a id="akaike1974"></a>H. Akaike, "A new look at the statistical model identification," *IEEE Trans. Autom.
  Control* **19**, 716–723 (1974). [doi:10.1109/TAC.1974.1100705](https://doi.org/10.1109/TAC.1974.1100705)

    Used in: `fitting.s21_fit` (linear versus nonlinear model choice), `fitting.power_sweep_fit`.

- <a id="schwarz1978"></a>G. Schwarz, "Estimating the dimension of a model," *Ann. Stat.* **6**, 461–464 (1978).
  [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136)

    Used in: `fitting.power_sweep_fit` (BIC ranking of the model ladder).

- <a id="saad2003"></a>Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed. (SIAM, Philadelphia, 2003),
  Alg. 9.1. [doi:10.1137/1.9780898718003](https://doi.org/10.1137/1.9780898718003)

    Used in: `em._ops` (preconditioned conjugate gradients).

- <a id="eshof2006"></a>J. van den Eshof and M. Hochbruck, "Preconditioning Lanczos approximations to the matrix
  exponential," *SIAM J. Sci. Comput.* **27**, 1438–1457 (2006).
  [doi:10.1137/040605461](https://doi.org/10.1137/040605461)

    Used in: `em.diffusion` (shift-and-invert Lanczos for the diffusion propagator), `em.trapping` (the
    shift-and-invert Arnoldi variant for the non-symmetric trapping propagator).
