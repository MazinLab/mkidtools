# Data formats

This page is the reference for the file formats that `mkidtools.io` reads: VNA CSV files, NPZ sweep files, the
file name conventions that carry their metadata, and the folder layout of the analog (IQ-mixer) readout. Read it when
you set up a new measurement script, or when a loader does not accept your files. For a gentler introduction with
examples, see [Using your own data](../getting-started/your-own-data.md).

All loaders return frequencies in Hz, temperatures in K and powers in dBm, whatever units the files use.

## VNA CSV files

`load_csv` reads a single sweep exported as CSV by a Keysight VNA (E5080B and similar). A typical file looks like
this:

```text
!CSV A.01.01
!Keysight Technologies,E5080B,MY12345678,A.15.10.06
!Date: Monday, January 6, 2025 14:03:12
BEGIN CH1_DATA
Freq(Hz),S21(REAL),S21(IMAG),S21_Mem(REAL),S21_Mem(IMAG)
4499437500,-1.620312E-01,2.618544E-01,-1.620312E-01,2.618544E-01
4499438625,-1.620501E-01,2.618120E-01,-1.620501E-01,2.618120E-01
...
END
```

The parser follows these rules:

- Blank lines and lines starting with `!` (comments and instrument metadata) are skipped anywhere in the file.
- A line starting with `BEGIN` (such as `BEGIN CH1_DATA`) opens the data block, and the next line starting with `END`
  closes it; anything after `END` is ignored. The markers are optional: without them, the data start at the first
  non-comment line.
- The first line of the data block is the column header. Columns are found by name, ignoring case: the first header
  containing `FREQ`, the first containing `S21(REAL)` and the first containing `S21(IMAG)`. Other columns, such as
  the memory traces `S21_Mem(...)`, are ignored. A missing column raises a `ValueError` that prints the header.
- Data rows are comma-separated numbers: frequency in Hz, and the real and imaginary parts of $S_{21}$ (linear, not
  dB).

Export the trace in **real/imaginary** format. A log-magnitude/phase export has different column names and is
rejected; if that is all you have, convert it yourself as shown in
[Using your own data](../getting-started/your-own-data.md#when-your-files-do-not-match-build-a-sweepdata-yourself).

The file holds no temperature or power, so `load_csv` reads them from the file name (below), or from its
`temperature=` and `power_vna_dbm=` arguments.

## NPZ sweep files

An NPZ file is a NumPy archive of named arrays (written with `numpy.savez`). The sweep format holds the sweeps of
one resonator (or one feedline band) at one temperature and several readout powers:

| Key | Content |
|---|---|
| `freqs` | 1-D float array of probe frequencies [Hz], shared by all powers |
| one key per power, e.g. `"-75"`, `"-65"`, `"-55.5"` | 1-D complex array of $S_{21}$ at that VNA output power [dBm], aligned with `freqs` |

`load_npz` turns every key that parses as a number into a power; other keys (for example a string array of notes)
are skipped, so you can store extra information in the same file. The file is opened with `allow_pickle=False`, so it
must not contain Python objects (object arrays). The temperature and the frequency come from the file name.

Writing a file in this format from your own acquisition script takes one line:

```python
import numpy as np

from mkidtools.io import load_npz
from mkidtools.simulate import make_s21_sweep

# Stand-ins for measured data: three powers on one frequency grid
data = {}
for power in (-75, -65, -55):
    sweep, _ = make_s21_sweep(f_r=4.5e9, power_vna_dbm=power, seed=-power)
    data[str(power)] = sweep.s21
freqs = sweep.freqs

np.savez("4.500ghz_80.000mK.npz", freqs=freqs, **data)

multi = load_npz("4.500ghz_80.000mK.npz")
print(multi.temperature, multi.resonator_freq_nominal, multi.vna_powers)
```

A wide feedline sweep is stored the same way; its file name then carries the centre of the band rather than a
resonance frequency.

## File name conventions

The loaders read the metadata from the file name with these rules (implemented in `mkidtools.io._filename`). The
device names in the examples are placeholders: any text before the first field is ignored, and matching ignores
letter case.

| Files | Pattern | Example | Result |
|---|---|---|---|
| CSV | `<device>_<f>GHz-<P>dBm_<T>mK.csv`, `p` as decimal point in the frequency, integer mK | `Dev1_4p50000GHz-65dBm_80mK.csv` | 4.5 GHz, −65 dBm, 80 mK |
| CSV | any order: `<T>mK` and `<P>dBm` required, `<f>GHz` optional; `.` as decimal point (`p` also accepted in the frequency) | `Dev1_feedline_30mK-65dBm.csv` | no frequency, −65 dBm, 30 mK |
| CSV (power only) | `<P>dBm.csv`, temperature supplied by you | `-35dBm.csv` | −35 dBm |
| NPZ | `<f>ghz_<T>mK.npz` | `4.500ghz_10.000mK.npz` | 4.5 GHz, 10 mK |
| NPZ | `<f>ghz_nominal_<Tset>mK_<T>.npz` | `4.500ghz_nominal_20mK_20.005000.npz` | 4.5 GHz, 20.005 mK (the reading, not the set point) |
| NPZ | `<f>ghz_baseline_<T>.npz` | `4.500ghz_baseline_10.000000.npz` | 4.5 GHz, 10 mK |

Details that matter:

- Temperatures are in mK in the name and are converted to K; frequencies are in GHz and are converted to Hz.
- A power field is always read as negative, $-|P|$: `65dBm`, `-65dBm` and `+65dBm` all give −65 dBm. Pass
  `power_vna_dbm=` to `load_csv` for a positive power.
- The strict CSV form is tried first; the order-free form is the fallback. A CSV name without a `GHz` field gives
  `resonator_freq_nominal = None`, which is right for a feedline sweep but means `resonator_freq=` filters cannot
  select the file.
- `load_csv` raises `ValueError` if neither the name nor the arguments give a temperature. The folder loaders skip
  files whose names do not parse, without a warning.

Which loader reads which layout:

| Loader | Reads | Returns |
|---|---|---|
| `load_csv` | one CSV file | `SweepData` |
| `load_npz` | one NPZ file | `MultiPowerSweep` |
| `load_temperature_sweep` | a folder of NPZ and/or CSV files, one power selected | list of `SweepData`, sorted by temperature |
| `load_temperature_power_directory` | a folder of NPZ files, all powers | list of `MultiPowerSweep`, sorted by temperature |
| `load_power_sweep_csv_directory` | a folder of power-only CSV files (glob `*dBm.csv`) at one temperature | `MultiPowerSweep` |
| `load_feedline_temperature_sweep` | a folder of feedline NPZ files | dict: resonance frequency → list of windowed `SweepData` |
| `list_resonators` | file names in a folder | sorted list of distinct name frequencies [Hz] |

## Analog-readout files

The lab's analog (homodyne IQ-mixer) readout is controlled by N. Zobrist's
[analogreadout](https://github.com/zobristnicholas/analogreadout) acquisition software, which writes the file layout
that [mkidcalculator](https://github.com/zobristnicholas/mkidcalculator) reads (its `AnalogReadoutLoop`,
[`AnalogReadoutNoise`](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L163)
and `AnalogReadoutPulse` classes in
[`mkidcalculator/io/data.py`](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L143)).
The readers in `mkidtools.io.analog_readout` follow mkidcalculator's conventions for this format.

### Files in a data folder

Files are grouped in acquisition *blocks*. Every file name ends in the block's timestamp `<stamp>`, in the form
`YYMMDD_HHMMSS`. Frequencies in the files are in GHz, sample rates in MHz, attenuations in dB, temperatures in mK
and wavelengths in nm; the readers convert frequencies and sample rates to Hz.

| File | Contents | Reader |
|---|---|---|
| `config_sweep_<stamp>.yaml` | Settings of each sweep file in the block (`attenuation`, `temperature` set point, `frequency` = band centre, `span` in MHz, ...) and a `sweep` summary block | `read_sweep_config` |
| `sweep_0_0_0_X_0_<stamp>.npz` | One frequency sweep; `X` numbers the attenuation settings within the block. Arrays: `freqs` (1, N) [GHz]; `z` (1, N) complex64, the raw mixer output I + iQ; `z_offset` (1, M) and `f_offset` (1, M), the mixer output with the signal switched off at M frequencies across the band; `calibration` (mixer-imbalance calibration, or None); `noise_bias` (3,); `metadata` | `read_sweep` |
| `noise_0_0_0_X_0_<stamp>.npz` | Noise timestreams taken with sweep `X` | `read_noise` |
| `pulse_<stamp>.npz` | A small file describing a pulse run: `freqs` (channel,) readout tone [GHz]; `pulses`, the path of the matching `.npy` on the acquisition computer; `zero` (channel,), the I/Q output with the signal off; `metadata` | `AnalogPulseFile` |
| `pulse_<stamp>.npy` | The pulse records, shape (channel, n_pulses, n_samples), structured float16 with fields `I` and `Q`. Often hundreds of MB | `AnalogPulseFile`, `mkidtools.pulses.AnalogPulseSource` |
| `noise_<stamp>.npz` | Noise taken for pulse run `<stamp>`: `noise` (channel, index, n_traces, n_samples), structured float16 `I`/`Q`; `freqs` (channel, index) [GHz]; `f_psd` and `psd`, the acquisition program's own spectrum estimate; `metadata` | `read_noise`, `AnalogPulseSource` |
| `config_pulse_<stamp>.yaml` | Pulse-run settings: `attenuation`, `frequency` (tone), `n_pulses`, `n_trace` (samples per record), `sample_rate`, `source` (wavelength), `sweep_file` (the sweep used to choose the tone) | `read_pulse_config` |
| `fit_k_0_0_0_X_0_<stamp>.yaml` | A loop fit of sweep `X` made by the acquisition program with mkidcalculator; `k` counts repeated attempts | `read_reference_fit` |
| log files | The acquisition program's log | not read |

In every array the first axis is the readout channel; the readers take `channel=0` by default. In noise files the
second axis is the noise index: 0 is the tone on resonance, higher indices are off-resonance tones when recorded.
`metadata` is a dictionary whose `parameters` entry repeats the settings of the config file.

### What the readers do and do not change

- **Raw data are returned unchanged**, converted to complex128. The I/Q offset and the mixer imbalance are not
  subtracted at load time. They are part of the fit model instead: fit an analog sweep with
  `fit_s21(sweep.to_sweep_data(), mixer=True, iq_offset=sweep.iq_offset)`, as mkidcalculator does.
- `AnalogSweep.iq_offset` is the mean of `z_offset`, computed exactly as mkidcalculator computes it. Its frequency
  dependence across `f_offset` is ignored.
- The pulse file's own `zero` is exposed as `AnalogPulseFile.zero` but not used: the calibration of pulse records
  uses the offset of the sweep that set the tone, again as in mkidcalculator.
- The `.npy` path stored in `pulse_<stamp>.npz` was written on the (Windows) acquisition computer. Only its file
  name is used, and the `.npy` is looked for next to the `.npz`.
- `AnalogSweep.to_sweep_data()` stores the negative of the attenuator setting as `power_vna_dbm` and leaves
  `input_attenuation_dB` at 0; add the attenuation of your cryostat's input line yourself.

!!! warning "Open only files you trust"
    The `metadata` entries are pickled Python dictionaries, so these readers open the files with
    `allow_pickle=True`. Loading a pickle can run arbitrary code; use the readers only on data from your own
    acquisition system.

### Pairing files with build_manifest

A pulse run needs its noise record (for the optimal filter) and the sweep that set its readout tone (for the
calibration). `build_manifest` scans a data root, one subfolder per data set, and pairs the files **by timestamp**:
`pulse_<s>.npz` gets `noise_<s>.npz` and the sweep named by `sweep_file` in its configuration, and
`sweep_0_0_0_X_0_<s>.npz` gets `noise_0_0_0_X_0_<s>.npz`. You must say which resonators you measured, as a mapping
from a label of your choice to the approximate resonance frequency in Hz; each row's `resonator` column gets the
label within `resonator_tolerance` (default 5 MHz) of its tone, or `"unknown"`.

```python
from mkidtools.io import build_manifest

manifest = build_manifest("analog_data", resonators={"A": 4.5e9})
print(manifest[["dataset", "kind", "stamp", "resonator", "wavelength_nm", "exclude"]])

pulse_runs = manifest[(manifest.kind == "pulse") & ~manifest.exclude]
row = pulse_runs.iloc[0]
print(row.pulse_path, row.noise_path, row.sweep_path, row.energy_eV)
```

Here `analog_data/` contains one folder per data set, such as `analog_data/analog_run/`. The manifest is a
`pandas.DataFrame` with one row per pulse run (`kind == "pulse"`) and per sweep (`kind == "sweep"`). Its columns
include the paths of the paired files (`pulse_path`, `npy_path`, `noise_path`, `sweep_path`, `config_path`), the
photon `wavelength_nm` and `energy_eV`, the readout `tone_GHz` and `attenuation_dB`, the temperature set point
`T_setpoint_mK`, the sweep's I/Q offset (`iq_offset_re`, `iq_offset_im`), and the acquisition program's
`reference_fit`. A pulse run is marked `exclude = True`, with the reason in `exclude_reason`, when fewer pulses were
stored than configured (an aborted run) or when its noise file or sweep is missing. The paths are built from `root`, so
pass an absolute path (for example `Path("analog_data").resolve()`) if you save the manifest to use from another
folder.

Other options of `build_manifest`:

- `sweep_dirs`: extra folders searched for a run's sweep, when pulses were biased from a sweep saved in another
  data set.
- `temperature_overrides_mK`, `drop_blocks` and `notes`: corrections from your lab notebook, keyed by block stamp
  (a mis-logged set point, an aborted block to leave out, a free-text note).

Pairing by timestamp matters: mkidcalculator pairs pulse and noise files by their position in two lists that are
sorted differently, which can give a pulse run the wrong noise record. The manifest avoids that.

To get a synthetic run in this format to practise on, use `mkidtools.simulate.write_analog_run`. The
[photon-pulse tutorial](../tutorials/05_analog_pulses_energy_resolution.ipynb) reduces a whole run, and
[Large datasets](large-datasets.md) shows how to read pulse files without loading them into memory.
