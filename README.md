# pyFCWT

[![Test](https://github.com/larshnelson/pyfcwt/actions/workflows/test.yml/badge.svg)](https://github.com/larshnelson/pyfcwt/actions/workflows/test.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

pyFCWT is a **pure-Python** port of [fCWT](https://github.com/fastlib/fCWT) that relies on [pyFFTW](https://github.com/pyFFTW/pyFFTW), [Numba](https://numba.pydata.org/) and [NumPy](https://numpy.org/). It is faster than other Python CWT packages while remaining limited to Morlet wavelets. While performance is slower than the original C++ fCWT it has the added benefit of easy installation on any platform — no compiler required.

## Features

- **Fast** — frequency-domain convolution via FFTW with Numba-parallelised daughter-wavelet multiplication.
- **Pure Python** — no C/C++ extensions to compile; installs with `pip` on Linux, macOS and Windows.
- **FFTW wisdom** — save and reload FFTW plans to skip the planning overhead on subsequent runs.
- **Flexible frequency grids** — linear or logarithmic spacing between any two frequencies.
- **Spectral utilities** — built-in methods for amplitude, power, PSD, and ASD directly from CWT coefficients.
- **Superlets** — superlet transform (SLT), adaptive (ASLT) and fractional adaptive (FASLT) variants from Moca et al. (2021), built on the same fast CWT engine.
- **Single & double precision** — choose `complex64` or `complex128` to trade accuracy for speed/memory.

## Installation

```bash
pip install pyfcwt
```

Or with [uv](https://github.com/astral-sh/uv):

```bash
uv add pyfcwt
```

## Quick Start

```python
import numpy as np
from pyfcwt import PyFCWT, Wavelet, Frequencies

# Parameters
fs = 1000.0            # Sampling rate (Hz)
t = np.arange(0, 1.0, 1 / fs)
signal = np.sin(2 * np.pi * 20 * t) + np.sin(2 * np.pi * 80 * t)

# Configure the transform
wavelet = Wavelet(fs=fs, n_cycles=7.0)
freqs = Frequencies(wavelet, f0=1.0, f1=100.0, fn=200, fs=fs, scaling="log")
fcwt = PyFCWT(wavelet, freqs, threads=-1)

# Run the CWT
result = fcwt.cwt(signal)  # shape: (200, 1000), complex64

# Derive spectral quantities
amplitude = fcwt.amplitude(result)
power = fcwt.power(result)
psd = fcwt.psd(result)
asd = fcwt.asd(result)
```

## API Overview

### `Wavelet`

Defines the Morlet wavelet. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `fs` | — | Sampling rate in Hz |
| `n_cycles` | `7.0` | Number of cycles (time–frequency trade-off) |
| `gauss_sd` | `5.0` | Gaussian envelope truncation (std devs each side) |
| `sigma` | `-1` | Bandwidth of the mother wavelet (`-1` = set by `n_cycles`). `PyFCWT` builds every daughter by scaling the mother, so this does not give a constant bandwidth across frequencies |
| `zero_mean` | `True` | Enforce zero-mean admissibility condition |
| `imaginary` | `True` | Complex (analytic) wavelet |

### `Frequencies`

Generates the analysis frequency/scale grid.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `wavelet` | — | `Wavelet` instance |
| `f0` | — | Lowest frequency (Hz) |
| `f1` | — | Highest frequency (Hz) |
| `fn` | — | Number of frequency bins |
| `fs` | — | Sampling rate (Hz) |
| `scaling` | `"log"` | `"log"` or `"linear"` spacing |

### `PyFCWT`

The CWT engine.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `wavelet` | — | `Wavelet` instance |
| `frequencies` | — | `Frequencies` instance |
| `threads` | `-1` | FFTW threads (`-1` = half of CPU cores) |
| `norm` | `True` | Output in signal units (a sine of amplitude A gives \|W\| = A) |
| `dtype` | `"complex64"` | `"complex64"` or `"complex128"` |
| `planner_effort` | `"FFTW_MEASURE"` | FFTW planning effort. `"FFTW_ESTIMATE"` plans instantly but runs a little slower |

**Methods:**

| Method | Returns |
|--------|---------|
| `cwt(signal)` | Complex CWT coefficients `(n_freqs, n_samples)` |
| `amplitude(cwt)` | `\|W(f,t)\|` |
| `power(cwt)` | `\|W(f,t)\|²` |
| `psd(cwt)` | One-sided power spectral density (signal_units² / Hz), comparable to `scipy.signal.welch` |
| `asd(cwt)` | One-sided amplitude spectral density (signal_units / √Hz) |
| `enbw()` | Equivalent noise bandwidth at each frequency |

### `Superlet`

Superlet transform from [Moca et al., *Time-frequency super-resolution with superlets*, Nature Communications 12, 337 (2021)](https://doi.org/10.1038/s41467-020-20539-9). A superlet combines several Morlet wavelets at the same frequency, with increasing numbers of cycles, using a geometric mean: short wavelets give time resolution, long ones frequency resolution.

```python
from pyfcwt import Superlet

sl = Superlet(fs=1000.0, f0=1.0, f1=100.0, fn=200, base_cycles=3, order=(1, 30))
result = sl.transform(signal)  # shape: (200, n_samples), float32, signal units
power = sl.power(result)
# sl.f holds the frequencies (descending) and sl.orders the order at each one
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `fs`, `f0`, `f1`, `fn` | — | Sampling rate and frequency grid, as for `Frequencies` |
| `base_cycles` | `3.0` | Cycles `c1` of the shortest wavelet, **in the paper's convention** (Gaussian SD = c / (5 f)); `pyfcwt.superlets.superlet_cycles_to_n_cycles` converts to `Wavelet.n_cycles` |
| `order` | `(1, 10)` | A single order (SLT) or a `(min, max)` range that rises linearly with frequency (adaptive SLT) |
| `mode` | `"multiplicative"` | Cycles grow as `c1 * i` (`"multiplicative"`) or `c1 + i - 1` (`"additive"`) |
| `fractional` | `True` | Keep non-integer orders (FASLT); `False` rounds them (ASLT) |
| `scaling` | `"log"` | `"log"` or `"linear"` spacing |
| `threads`, `dtype`, `gauss_sd` | `-1`, `"complex64"`, `5.0` | Passed to the underlying `PyFCWT` engines and `Wavelet`s |
| `planner_effort` | `"FFTW_ESTIMATE"` | Each wavelet in the set needs its own FFT size, so measuring plans is rarely worth it |

The output is the geometric mean of `|W|` over each superlet, so a stationary sine of amplitude A gives about A at its frequency. The authors' reference implementation returns the geometric mean of `2|conv|²`, which equals `sl.power(result) / 2`; the two agree to within about 0.3% for superlets of order 5 and above. There is no `psd()`: a geometric mean of noise power is not a linear filter output, so it has no equivalent noise bandwidth.

### FFTW Wisdom Utilities

FFTW plans can be expensive to create. Save and reload them to avoid repeated planning:

```python
from pyfcwt import save_wisdom, load_wisdom

# After running a transform, persist the plans:
save_wisdom()          # writes to ~/.pyfcwt/

# On the next run, restore them before creating PyFCWT:
load_wisdom()
```

## Speed Comparison with fCWT

Benchmarks comparing pyFCWT against the original C++ [fCWT](https://github.com/fastlib/fCWT) on the same hardware. Columns are formatted as `signal_length-num_frequencies`.

**Setup:** Morlet wavelet, log-spaced frequencies 1–100 Hz. PyWavelets is single thread while fCWT and pyFCWT use all physical cores (`os.cpu_count()//2`). Results are the median of 10 iterations. fCWT and pyFCWT were run with float32 input and complex64 output.

| Implementation    | 10k-100 | 10k-200 | 50k-100 | 50k-200 |
|-------------------|--------:|---------:|---------:|----------:|
| fCWT        | 0.002s      | 0.004s       | 0.008s       | 0.013s        |
| pyFCWT            | 0.022s      | 0.044s       | 0.049s       | 0.100s        |
| PyWavelets        | 0.969s      | 1.978s       | DNR       | DNR        |

> **Note:** Run `python benchmarks/bench_pyfcwt_vs_fcwt.py` to reproduce the table.
> Times will vary with CPU, thread count, and whether FFTW wisdom is
> pre-loaded. The first pyFCWT call includes Numba JIT compilation
> overhead; subsequent calls are significantly faster.

## Wavelet Utility Functions

The `pyfcwt.wavelet_utils` module provides standalone helpers:

| Function | Description |
|----------|-------------|
| `f_to_s(fc, fs, n_cycles)` | Centre frequency → wavelet scale |
| `s_to_f(s, fs, n_cycles)` | Wavelet scale → centre frequency |
| `fwhm_freq(freq, n_cycles)` | FWHM of the Gaussian envelope (seconds) |
| `fwhm_to_cycles(fwhm, freqs)` | FWHM → equivalent number of cycles |
| `get_wavelet_length(fc, fs, ...)` | Sample length of a Morlet wavelet |
| `gen_freqs(f0, f1, n, scaling)` | Generate a frequency vector |

## Requirements

- Python ≥ 3.10
- NumPy ≥ 2.2.6
- Numba ≥ 0.65.1
- pyFFTW ≥ 0.15.0

## Development

```bash
git clone https://github.com/larshnelson/pyfcwt.git
cd pyfcwt
uv sync --group dev
uv run pytest
```

## License

[MIT](LICENSE) — Lars Henrik Nelson