# Two-level systems

Two-level systems (TLS) in amorphous dielectrics add a loss and a frequency shift that depend on temperature and
readout power. This page explains the standard TLS model, the generalised form `mkidtools` also offers, and how
both enter the temperature- and power-sweep fits alongside the [Mattis–Bardeen](mattis-bardeen.md) terms. Read it
before fitting low-temperature or low-power data, where TLS often dominate Q_i.

## What two-level systems are

Amorphous materials, such as the native oxides on metal and substrate surfaces and deposited dielectrics, contain
atoms or small groups of atoms that can sit in two nearly equivalent positions and tunnel between them. Each such
defect behaves as a quantum two-level system with some energy splitting $E$. Many of them carry an electric dipole
moment, so they couple to the resonator's electric field.

The *standard tunnelling model* assumes a broad, nearly uniform distribution of splittings. Two consequences follow:

- **Resonant TLS absorb.** Defects with $E \approx \hbar\omega$, where $\omega = 2\pi f$ is the readout angular
  frequency, absorb photons and release the energy to phonons. This is a loss.
- **All TLS polarise.** Every defect contributes to the dielectric constant $\epsilon$ of its host material, including
  those far from resonance. Changes in their populations change $\epsilon$, and hence the resonance frequency.

Both effects are set by how many TLS sit in the ground state versus the excited state. Temperature and drive power
change those populations, which is where the characteristic dependences come from.

## The strength F·tanδ

Only the TLS-hosting material contributes, so the size of both effects scales with the product
$F\tan\delta_\mathrm{TLS}^0$ (code name `F_tan_delta`). $F$ is the filling factor: the fraction of the
resonator's electric-field energy stored in the TLS-hosting volume (typically a few-nm oxide, so $F$ is small). $\tan\delta_\mathrm{TLS}^0$ is the intrinsic loss tangent of that
material at zero temperature and low power. The two always appear together and cannot be separated from resonator
data alone. Typical values of the product are $10^{-6}$ to $10^{-3}$. It is the value of $1/Q_\mathrm{TLS}$ at low
temperature and low power.

## The standard model

`mkidtools.models.tls` implements the standard form in the convention of N. Zobrist's mkidcalculator
(`Fr.two_level_systems` and `Qi.two_level_systems`; see the references). With $T$ the temperature and $P$ the
internal power (next section):

$$
\frac{1}{Q_\mathrm{TLS}(T, P)} = F\tan\delta_\mathrm{TLS}^0\;
\frac{\tanh\!\left(\hbar\omega / 2k_\mathrm{B}T\right)}{\sqrt{1 + P/P_\mathrm{c}}},
$$

$$
\frac{\delta f_\mathrm{TLS}(T, P)}{f} = \frac{F\tan\delta_\mathrm{TLS}^0}{\pi}\;
\frac{\mathrm{Re}\,\psi\!\left(\tfrac12 + i y\right) - \ln y}{\sqrt{1 + P/P_\mathrm{c}}},
\qquad y = \frac{\hbar\omega}{2\pi k_\mathrm{B}T},
$$

where $\psi$ is the complex digamma function (`scipy.special.digamma`) and $\hbar\omega = hf$ with $f$ the probe
frequency `f_probe`. These are `tls_inverse_q(f_probe, T, P_int_dbm, F_tan_delta, Pc_dbm)` and
`tls_frequency_shift(...)`, which return $1/Q_\mathrm{TLS}$ and $\delta f/f$.

### Loss vs temperature: the tanh

The net absorption by resonant TLS is proportional to the population difference between their ground and excited
states, $\tanh(\hbar\omega/2k_\mathrm{B}T)$. For $k_\mathrm{B}T \ll \hbar\omega$ almost all are in the ground state and
the loss is maximal. For $k_\mathrm{B}T \gg \hbar\omega$ the two levels are nearly equally populated, absorption and
stimulated emission nearly cancel, and the loss falls as $\hbar\omega/2k_\mathrm{B}T$. At 5 GHz,
$hf/k_\mathrm{B} = 240$ mK, so the TLS loss falls noticeably over the 50–300 mK range of a typical temperature sweep.
The Mattis–Bardeen loss rises over the same range, so Q_i(T) often *increases* with temperature before it falls.

### Frequency vs temperature: the digamma function

The frequency term is the change in $\epsilon$ from the full distribution of TLS, obtained from the absorption by a
Kramers–Kronig relation. Since $\delta f/f = -(F/2)\,\delta\epsilon/\epsilon$, less TLS polarisation means a higher
frequency. The bracket $B(y) = \mathrm{Re}\,\psi(\tfrac12 + iy) - \ln y$ behaves as follows:

| Regime | $B$ | Resonance frequency |
|---|---|---|
| $k_\mathrm{B}T \to 0$ | $\to 0$, as $-(\pi^2/6)(k_\mathrm{B}T/hf)^2$ | at its $T = 0$ value |
| $k_\mathrm{B}T \approx hf/2.3$ | minimum, $\approx -0.21$ | slightly below the $T = 0$ value |
| $k_\mathrm{B}T \approx 0.9\,hf$ | crosses zero | back at the $T = 0$ value |
| $k_\mathrm{B}T \gg hf$ | $\approx \ln(k_\mathrm{B}T/hf) - 0.13$ | rises logarithmically |

At 5 GHz the minimum is near 105 mK and the zero crossing near 215 mK. Above that the TLS raise f_r while the
Mattis–Bardeen term lowers it, so f_r(T) can rise and then turn over.

!!! note "The logarithm's argument"
    `mkidtools` writes the logarithm as $\ln y = \ln(\hbar\omega/2\pi k_\mathrm{B}T)$, so the bracket vanishes at
    $T = 0$. mkidcalculator, and several papers, write $\ln(\hbar\omega/k_\mathrm{B}T)$ instead. The two differ by the
    constant $\ln 2\pi$, which shifts $\delta f_\mathrm{TLS}/f$ by $(F\tan\delta_\mathrm{TLS}^0/\pi)\ln 2\pi$. That
    constant cancels in the fit model, which subtracts the TLS shift at a reference point, but it matters if you
    compare absolute values of `tls_frequency_shift` with another code.

### Power saturation

A strong drive keeps the resonant TLS cycling between their two states, equalises their populations and stops them
absorbing. In the standard model this gives the factor

$$
\frac{1}{\sqrt{1 + P/P_\mathrm{c}}},
$$

with $P_\mathrm{c}$ (code name `Pc_dbm`, in dBm) the saturation power. Well above $P_\mathrm{c}$ the loss falls as
$P^{-1/2}$, an exponent of $1/2$. Measured resonators often show a weaker power dependence; the
[generalised form](#beyond-the-standard-model) has a free exponent for that case. The code works in dB and
evaluates $1/\sqrt{1 + 10^{(P_\mathrm{dBm} - P_\mathrm{c,dBm})/10}}$, so very high powers do not overflow.

!!! note "Saturation of the frequency shift"
    The code divides the frequency shift by the same factor as the loss, as mkidcalculator does. In the standard
    tunnelling model the shift comes mostly from TLS far from resonance, which the tone does not saturate, so the
    shift is expected to depend only weakly on power (Gao 2008 thesis). In a temperature sweep at fixed power the
    factor is nearly constant and is absorbed into the fitted amplitude. In a power sweep it forces the TLS frequency
    shift to saturate the way the loss does.

## Internal power and photon number

$P$ in these formulas is the **internal (circulating) power**, not the power on the feedline. For a notch-coupled
resonator driven on resonance,

$$
P_\mathrm{int} = \frac{2Q_\mathrm{l}^2}{Q_\mathrm{c}}\,P_\mathrm{feed},
\qquad
\frac{1}{Q_\mathrm{l}} = \frac{1}{Q_\mathrm{i}} + \frac{1}{Q_\mathrm{c}},
$$

where $P_\mathrm{feed}$ is the feedline power *at the device* (the VNA power minus the input attenuation),
$Q_\mathrm{c}$ the coupling quality factor and $Q_\mathrm{l}$ the loaded one (see the [S21 model](s21-model.md)).
`internal_power_dbm(P_feed_dbm, Q_i, Q_c)` does this conversion. The gain $2Q_\mathrm{l}^2/Q_\mathrm{c}$ is large: for
$Q_\mathrm{i} = 10^5$ and $Q_\mathrm{c} = 5\times10^4$ it is +46 dB, so $-100$ dBm on the feedline is $-54$ dBm inside
the resonator.

$P_\mathrm{int}$ equals $\omega U$, with $U$ the stored energy, so the mean photon number is

$$
\bar n = \frac{U}{\hbar\omega} = \frac{P_\mathrm{int}}{\hbar\omega^2},
$$

computed by `photon_number(P_int_dbm, f_probe)`. `pc_dbm_from_photon_number(n_c, f_probe)` converts a saturation
photon number $n_\mathrm{c}$ to $P_\mathrm{c}$. At 5 GHz, $\hbar\omega^2 \approx 1.0\times10^{-13}$ W, so 10 photons is
about $-90$ dBm. Saturation photon numbers of 1–100 are typical. MKIDs are usually read out with $10^4$ photons or
more, far above $n_\mathrm{c}$, so at normal readout power the TLS loss is strongly suppressed. It shows up most
clearly in low-power data.

## Beyond the standard model

The standard form assumes a constant amplitude, a constant saturation scale and a square-root approach to
saturation. High-Q resonators often violate all three (Burnett, Faoro & Lindström 2016). `tls_inverse_q_general` and
`tls_frequency_shift_general` implement the composite form of Crowley et al. (2023), with one extra exponent:

$$
\frac{1}{Q_\mathrm{TLS}} = A(T)\,
\frac{\tanh(hf/2k_\mathrm{B}T)}{\sqrt{1 + \left(\bar n/n_\mathrm{sat}(T)\right)^{\beta_2}\tanh(hf/2k_\mathrm{B}T)}},
$$

$$
\frac{\delta f_\mathrm{TLS}}{f} = \frac{A(T)}{\pi}\,
\frac{\mathrm{Re}\,\psi(\tfrac12 + iy) - \ln y}
{\sqrt{1 + \left(\bar n/n_\mathrm{sat}(T)\right)^{\beta_2}\tanh(hf/2k_\mathrm{B}T)}},
$$

$$
A(T) = A_\mathrm{ref}\left(\frac{T}{T_\mathrm{ref}}\right)^{p},
\qquad
n_\mathrm{sat}(T) = n_\mathrm{sat,ref}\left(\frac{T}{T_\mathrm{ref}}\right)^{\beta_1/\beta_2}.
$$

| Symbol | Code name | Meaning | Default |
|---|---|---|---|
| $A_\mathrm{ref}$ | `A_ref` | Unsaturated amplitude (F·tanδ) at $T_\mathrm{ref}$ | — |
| $n_\mathrm{sat,ref}$ | `n_sat_ref` | Saturation photon number at $T_\mathrm{ref}$ | — |
| $T_\mathrm{ref}$ | `T_ref` | Reference temperature, usually the coldest point | — |
| $p$ | `p` | Temperature exponent of the amplitude | 0 |
| $\beta_1$ | `beta1` | Temperature exponent of the TLS dephasing rate, $1/T_2 \propto T^{\beta_1}$ | 0 |
| $\beta_2$ | `beta2` | Exponent on the photon number | 1 |

Why each piece is there:

- **The tanh inside the square root.** The saturation photon number scales as $1/(T_1 T_2)$, with $T_1$ and $T_2$
  the TLS energy-relaxation and dephasing times. $T_1 \propto \tanh(hf/2k_\mathrm{B}T)$ (Gao 2008 thesis), so the
  thermal factor appears inside the radical as well as in front.
- **$\beta_1$.** A temperature-dependent dephasing rate, $1/T_2 \propto T^{\beta_1}$ (Burnett et al. 2014), makes
  $n_\mathrm{sat}$ temperature dependent. Reported values can be negative (Crowley et al. 2023; Alexander et al.
  2025), which is attributed to changes in TLS–TLS interactions.
- **$\beta_2$.** Different parts of the resonator's mode see different field strengths and saturate at different
  powers, which flattens the overall power dependence (Wang et al. 2009). $\beta_2$ sits *inside* the square root,
  so the standard model is $\beta_2 = 1$. An exponent quoted on the whole bracket, $(1 + \bar n/n_\mathrm{c})^{-\beta}$,
  corresponds to $\beta = \beta_2/2$.
- **$p$.** This exponent is not in Crowley et al., who hold the amplitude constant. $p > 0$ makes the loss *fall* as
  the temperature falls, the opposite of the tanh. That has been observed at few-photon powers below about 100 mK
  and is attributed to a finite ensemble of TLS whose response bandwidth narrows below the TLS–photon detuning (Tai,
  Cai & Anlage 2024). Setting $p = 0$ recovers the published Crowley et al. form.

The saturation photon number is parameterised by its value at $T_\mathrm{ref}$, not by Crowley's prefactor $D$ in
$n_\mathrm{sat} = (D\,T^{\beta_1})^{1/\beta_2}$, because $D$ and $\beta_2$ are strongly correlated.

With $p = \beta_1 = 0$ and $\beta_2 = 1$ the general form is *not* identical to the standard one, because of the tanh
inside the radical. The two agree for $k_\mathrm{B}T \ll hf/2$, where the tanh is 1.

## TLS in the temperature and power fits

`predict_fr_qi` (`mkidtools.models.temperature_model`) adds the TLS terms to the Mattis–Bardeen model:

$$
f_\mathrm{r}(T, P) = f_\mathrm{r,base}\left\{1 + \frac{\alpha\gamma}{2}\left[\frac{\sigma_2(T)}{\sigma_2(T_0)} - 1\right]
+ \frac{\delta f_\mathrm{TLS}(T, P)}{f} - \frac{\delta f_\mathrm{TLS}(T_0, P_0)}{f}\right\},
$$

$$
\frac{1}{Q_\mathrm{i}(T, P)} = \frac{1}{Q_\mathrm{i,floor}}
+ \alpha\gamma\left[\frac{\sigma_1(T)}{\sigma_2(T)} - \frac{\sigma_1(T_0)}{\sigma_2(T_0)}\right]
+ \frac{1}{Q_\mathrm{TLS}(T, P)}.
$$

The Mattis–Bardeen symbols are defined on the [Mattis–Bardeen page](mattis-bardeen.md). $(T_0, P_0)$ is the
reference data point. The TLS *frequency* shift is subtracted there, so $f_\mathrm{r,base}$ stays the measured
frequency at the reference point. The TLS *loss* is not subtracted: it is an absolute term, and $1/Q_\mathrm{i,floor}$
absorbs whatever constant loss is left. `predict_fr_qi_general` is the same model with the generalised TLS term.

`fit_resonator_sweep` (`mkidtools.fitting.sweep_fit`) handles the power bookkeeping:

- It computes $P_\mathrm{int}$ at every data point from `powers_vna_dbm - input_attenuation_dB` and the *measured*
  $Q_\mathrm{i}$ and $Q_\mathrm{c}$ from the resonator fits. These are fixed inputs, not recomputed from the model, which
  avoids a self-consistent solve inside every residual evaluation. TLS terms are therefore fitted only when `Q_c` is
  supplied (`fit_tls=None` means "fit TLS if `Q_c` is given").
- It decides from the data whether temperature, power or both vary, and frees parameters accordingly:

| Mode | Data | F·tanδ | P_c | Mattis–Bardeen parameters |
|---|---|---|---|---|
| `"T"` | temperature sweep at one power | fitted, but see below | fixed at `Pc_dbm_init` | fitted |
| `"P"` | power sweep at one temperature | fitted | fitted | frozen at their initial values |
| `"TP"` | both | fitted | fitted | fitted |

In mode `"T"` the power hardly changes, so $F\tan\delta$ and $P_\mathrm{c}$ only appear in the combination
$F\tan\delta/\sqrt{1 + P/P_\mathrm{c}}$. The fit holds $P_\mathrm{c}$ fixed and warns that the fitted `F_tan_delta` is
effectively this combination. To measure $F\tan\delta$ and $P_\mathrm{c}$ separately, fit temperature and power
sweeps together.

TLS defaults in the fit: `F_tan_delta_init = 1e-5` with bounds (0, 1e-2), and `Pc_dbm_init = -90` dBm (about 10
photons at 5 GHz) with bounds (−110, −50) dBm, which at 5 GHz spans about 0.1 to $10^5$ photons. Use
`pc_dbm_from_photon_number` to set these when your resonator is far from 5 GHz. With `tls_form="general"`,
`F_tan_delta` and `Pc_dbm` become $A_\mathrm{ref}$ and $n_\mathrm{sat,ref}$ (through `photon_number`) at the coldest
point, and `fit_p`, `fit_beta1` and `fit_beta2` free the exponents.

This model has no kinetic-inductance nonlinearity or readout heating. If the high-power points of a power sweep show
a distorted resonance or a power-dependent frequency beyond the TLS shift, see [Readout heating](readout-heating.md)
and `fitting.power_sweep_fit`. `mkidtools.simulate.make_temperature_sweep` generates temperature sweeps with these
TLS terms, iterating the internal power and Q_i to self-consistency.

## In the code

- [`tls_inverse_q`, `tls_frequency_shift`](../api/models.md) (`mkidtools.models.tls`): standard TLS loss and
  fractional frequency shift.
- [`tls_inverse_q_general`, `tls_frequency_shift_general`](../api/models.md) (`mkidtools.models.tls`): generalised
  (Crowley et al.) form with exponents $p$, $\beta_1$, $\beta_2$.
- [`tls_amplitude`, `tls_saturation_photon_number`, `tls_saturation_denominator`](../api/models.md)
  (`mkidtools.models.tls`): the pieces of the generalised form.
- [`internal_power_dbm`, `photon_number`, `pc_dbm_from_photon_number`, `dbm_to_watts`,
  `watts_to_dbm`](../api/models.md) (`mkidtools.models.tls`): power and photon-number conversions.
- [`energy_to_photons`, `stored_energy`](../api/models.md) (`mkidtools.models.energy`): photon number from stored
  energy, the same convention as `photon_number`.
- [`predict_fr_qi`, `predict_fr_qi_general`](../api/models.md) (`mkidtools.models.temperature_model`): Mattis–Bardeen
  plus TLS model of f_r and Q_i.
- [`fit_resonator_sweep`](../api/fitting.md) (`mkidtools.fitting.sweep_fit`): temperature, power, or joint fit.
- [`make_temperature_sweep`](../api/simulate.md) (`mkidtools.simulate`): simulated sweeps with TLS.

## References

- [Gao (2008)](../references.md#gao2008thesis): J. Gao, The Physics of Superconducting Microwave Resonators, Ph.D.
  thesis, California Institute of Technology, Ch. 3.
- [Pappas et al. (2011)](../references.md#pappas2011): D. P. Pappas, M. R. Vissers, D. S. Wisbey, J. S. Kline, and
  J. Gao, Two level system loss in superconducting microwave resonators, IEEE Trans. Appl. Supercond. 21, 871.
- [Zmuidzinas (2012)](../references.md#zmuidzinas2012): J. Zmuidzinas, Superconducting microresonators: physics and
  applications, Annu. Rev. Condens. Matter Phys. 3, 169 (Eq. 35, internal power and photon number).
- [Bruno et al. (2015)](../references.md#bruno2015): A. Bruno et al., Reducing intrinsic loss in superconducting
  resonators by surface treatment and deep etching of silicon substrates, Appl. Phys. Lett. 106, 182601.
- [Probst et al. (2015)](../references.md#probst2015): S. Probst et al., Efficient and robust analysis of complex
  scattering data under noise in microwave resonators, Rev. Sci. Instrum. 86, 024706.
- [Wang et al. (2009)](../references.md#wang2009): H. Wang et al., Improving the coherence time of superconducting
  coplanar resonators, Appl. Phys. Lett. 95, 233508.
- [Burnett et al. (2014)](../references.md#burnett2014): J. Burnett et al., Evidence for interacting two-level
  systems from the 1/f noise of a superconducting resonator, Nat. Commun. 5, 4119.
- [Burnett, Faoro & Lindström (2016)](../references.md#burnett2016): Analysis of high quality superconducting
  resonators: consequences for TLS properties in amorphous oxides, Supercond. Sci. Technol. 29, 044008.
- [Crowley et al. (2023)](../references.md#crowley2023): K. D. Crowley et al., Disentangling losses in tantalum
  superconducting circuits, Phys. Rev. X 13, 041005 (Eqs. A2–A6, H1–H2).
- [Tai, Cai & Anlage (2024)](../references.md#tai2024): Anomalous loss reduction below two-level system saturation
  in aluminum superconducting resonators, Adv. Quantum Technol. 7, 2200145.
- [Alexander, Weddle & Richardson (2025)](../references.md#alexander2025): Power and temperature dependent model for
  high Q superconductor resonators, APL Quantum 2, 036102.
- [mkidcalculator](../references.md#mkidcalculator): N. Zobrist, https://github.com/zobristnicholas/mkidcalculator
  (GPL-3.0); `Fr.two_level_systems`
  ([`models/fr.py` L74–107](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/fr.py#L74-L107))
  and `Qi.two_level_systems`
  ([`models/qi.py` L64–95](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/qi.py#L64-L95)).
