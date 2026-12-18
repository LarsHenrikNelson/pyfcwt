"""Superlet transform built on the fast CWT engine.

Implements the superlet transform (SLT), the adaptive superlet transform
(ASLT) and the fractional adaptive superlet transform (FASLT) from:

    Moca, V. V., Bârzan, H., Nagy-Dăbâcan, A. & Mureşan, R. C.
    "Time-frequency super-resolution with superlets."
    Nature Communications 12, 337 (2021).

A superlet of order ``o`` at frequency ``f`` is a set of ``o`` Morlet
wavelets at ``f`` with an increasing number of cycles.  Its response is
the geometric mean of the magnitudes of the individual wavelet
responses: short wavelets contribute time resolution, long ones
frequency resolution.

Each wavelet in the set is computed for all the frequencies that need it
with one :class:`~pyfcwt.PyFCWT` engine, so the cost is one fast CWT per
wavelet rather than one convolution per wavelet per frequency.
"""

from typing import Literal

import numpy as np
from numba import njit, prange

from .fcwt_cwt import PyFCWT
from .frequencies import Frequencies
from .wavelet_utils import gen_freqs
from .wavelets import Wavelet

__all__ = ["Superlet", "superlet_cycles_to_n_cycles"]

# Moca et al. define the Morlet Gaussian standard deviation as
# sigma_t = c / (K_SD * f), with K_SD = 5.
K_SD = 5.0


@njit(cache=True, parallel=True)
def _accumulate_log_magnitude(acc, coeffs, rows, weights, tiny):
    """Add ``weights[r] * log|coeffs[r]|`` to ``acc[rows[r]]`` for every row.

    Uses ``0.5 * log(re^2 + im^2)`` to avoid a square root, and clamps the
    power at *tiny* so silent stretches do not produce ``-inf``.
    """
    n = coeffs.shape[1]
    for r in prange(rows.size):
        row = rows[r]
        w = 0.5 * weights[r]
        for t in range(n):
            c = coeffs[r, t]
            p = c.real * c.real + c.imag * c.imag
            if p < tiny:
                p = tiny
            acc[row, t] += w * np.log(p)


@njit(cache=True, parallel=True)
def _geometric_mean_from_log(acc, orders):
    """In place: ``acc[r] = exp(acc[r] / orders[r])``."""
    n = acc.shape[1]
    for r in prange(acc.shape[0]):
        inv = 1.0 / orders[r]
        for t in range(n):
            acc[r, t] = np.exp(acc[r, t] * inv)


def superlet_cycles_to_n_cycles(cycles: float | np.ndarray) -> float | np.ndarray:
    """Convert a cycle count in the superlet paper's convention to
    pyfcwt's ``n_cycles``.

    Moca et al. use ``sigma_t = c / (5 f)``; :class:`~pyfcwt.Wavelet`
    uses ``sigma_t = n_cycles / (2 pi f)``.  The two describe the same
    wavelet when ``n_cycles = 2 pi c / 5``.

    Parameters
    ----------
    cycles : float or np.ndarray
        Number of cycles in the superlet paper's convention.

    Returns
    -------
    float or np.ndarray
        Equivalent ``n_cycles`` for :class:`~pyfcwt.Wavelet`.
    """
    return 2.0 * np.pi * np.asarray(cycles) / K_SD


class Superlet:
    """Superlet transform (SLT, ASLT and FASLT).

    Parameters
    ----------
    fs : float
        Sampling rate in Hz.
    f0 : float
        Lowest analysis frequency in Hz.
    f1 : float
        Highest analysis frequency in Hz.
    fn : int
        Number of frequency bins.
    base_cycles : float, optional
        Number of cycles ``c1`` of the shortest wavelet, in the
        convention of Moca et al. (Gaussian SD ``c / (5 f)``).  Default
        is ``3.0``.
    order : float or tuple of (float, float), optional
        Superlet order.  A single number gives the same order at every
        frequency (SLT).  A ``(min_order, max_order)`` tuple gives an
        order that increases linearly with frequency from ``min_order``
        at ``f0`` to ``max_order`` at ``f1`` (adaptive SLT, equation 7
        of the paper).  Orders must be at least 1.  Default is
        ``(1, 10)``.
    mode : {"multiplicative", "additive"}, optional
        How the number of cycles grows across the set.  Multiplicative
        uses ``c_i = c1 * i``; additive uses ``c_i = c1 + i - 1``.
        Default is ``"multiplicative"``.
    fractional : bool, optional
        If ``True`` (default), non-integer orders are kept and the last
        wavelet of each set enters the geometric mean with the
        fractional part as its weight (FASLT).  If ``False``, orders are
        rounded to the nearest integer (ASLT).
    scaling : {"linear", "log"}, optional
        Spacing of the frequency grid.  Default is ``"log"``.
    threads : int, optional
        Number of FFTW threads per engine.  ``-1`` (default) uses half
        of the available CPU cores.
    dtype : {"complex64", "complex128"}, optional
        Precision of the underlying CWTs.  The output is ``float32`` or
        ``float64`` respectively.  Default is ``"complex64"``.
    gauss_sd : float, optional
        Number of Gaussian standard deviations kept on each side of
        every wavelet.  Default is ``5.0``.
    planner_effort : str, optional
        FFTW planning effort passed to each :class:`~pyfcwt.PyFCWT`
        engine.  Every wavelet in the set needs its own padded FFT
        length, so the default ``"FFTW_ESTIMATE"`` avoids paying
        ``FFTW_MEASURE`` planning (often seconds) once per wavelet on
        the first call.

    Attributes
    ----------
    f : np.ndarray
        Analysis frequencies in Hz, in descending order (the row order
        of :meth:`transform`'s output).
    orders : np.ndarray
        Superlet order used at each frequency in ``f``.
    cycles : np.ndarray
        Cycle count (paper convention) of each wavelet in the largest
        set, ``cycles[i]`` for wavelet ``i + 1``.

    Notes
    -----
    The output is the geometric mean of ``|W_i|`` over the set, in
    signal units: a stationary sinusoid of amplitude ``A`` gives about
    ``A`` at its own frequency, whatever the order.  The reference
    implementation by the paper's authors returns the geometric mean of
    ``2 |conv|^2`` with an L1-normalised wavelet, which equals
    ``power(result) / 2`` here.

    No PSD is provided: the geometric mean of noise power is not a
    linear filter output, so it has no equivalent noise bandwidth.
    """

    def __init__(
        self,
        fs: float,
        f0: float,
        f1: float,
        fn: int,
        base_cycles: float = 3.0,
        order: float | tuple[float, float] = (1, 10),
        mode: Literal["multiplicative", "additive"] = "multiplicative",
        fractional: bool = True,
        scaling: Literal["linear", "log"] = "log",
        threads: int = -1,
        dtype: Literal["complex64", "complex128"] = "complex64",
        gauss_sd: float = 5.0,
        planner_effort: Literal[
            "FFTW_ESTIMATE", "FFTW_MEASURE", "FFTW_PATIENT", "FFTW_EXHAUSTIVE"
        ] = "FFTW_ESTIMATE",
    ):
        if mode not in ("multiplicative", "additive"):
            raise ValueError(f"mode must be 'multiplicative' or 'additive', got {mode!r}")
        if base_cycles <= 0:
            raise ValueError("base_cycles must be positive")
        if not 0 < f0 < f1:
            raise ValueError("frequencies must satisfy 0 < f0 < f1")
        if f1 > fs / 2:
            raise ValueError(f"f1 ({f1}) must not exceed the Nyquist frequency ({fs / 2})")

        self.fs = fs
        self.base_cycles = base_cycles
        self.mode = mode
        self.fractional = fractional
        self.dtype = dtype
        self.gauss_sd = gauss_sd
        self._real_dtype = np.float32 if dtype == "complex64" else np.float64

        self.f: np.ndarray = gen_freqs(f0, f1, fn, scaling)[::-1].copy()

        if np.ndim(order) == 0:
            min_order = max_order = float(order)
        else:
            min_order, max_order = (float(o) for o in order)
        if min_order < 1 or max_order < 1:
            raise ValueError("superlet orders must be at least 1")
        orders = min_order + (max_order - min_order) * (self.f - f0) / (f1 - f0)
        if not fractional:
            orders = np.rint(orders)
        self.orders: np.ndarray = orders

        n_wavelets = int(np.ceil(self.orders.max()))
        index = np.arange(1, n_wavelets + 1)
        if mode == "multiplicative":
            self.cycles: np.ndarray = base_cycles * index
        else:
            self.cycles = base_cycles + index - 1.0

        # Weight of wavelet i at each frequency: 1 while i <= floor(order),
        # the fractional part for the next one, then 0.  The weights at a
        # frequency sum to its order.
        self._weights = np.clip(self.orders[None, :] - (index[:, None] - 1), 0.0, 1.0)

        self._engines: list[PyFCWT] = []
        self._rows: list[np.ndarray] = []
        for i, c in enumerate(self.cycles):
            rows = np.flatnonzero(self._weights[i] > 0)
            wavelet = Wavelet(
                fs=fs, n_cycles=float(superlet_cycles_to_n_cycles(c)), gauss_sd=gauss_sd
            )
            freqs = Frequencies.from_array(wavelet, self.f[rows], fs)
            self._engines.append(
                PyFCWT(
                    wavelet,
                    freqs,
                    threads=threads,
                    norm=True,
                    dtype=dtype,
                    planner_effort=planner_effort,
                )
            )
            self._rows.append(rows)

    def transform(self, input_data: np.ndarray) -> np.ndarray:
        """Compute the superlet transform of a 1-D signal.

        Parameters
        ----------
        input_data : np.ndarray
            Real-valued 1-D input signal.

        Returns
        -------
        np.ndarray
            Real array of shape ``(n_freqs, n_samples)`` holding the
            geometric mean of ``|W|`` over each superlet, in signal
            units.  Rows follow ``self.f`` (descending frequency).
        """
        input_data = np.asarray(input_data)
        if input_data.ndim != 1:
            raise ValueError(
                f"input_data must be 1-D, got an array with shape {input_data.shape}"
            )

        rdt = self._real_dtype
        tiny = rdt(np.finfo(rdt).tiny)
        # Accumulate weighted log-magnitudes: a direct product of up to
        # ``order`` magnitudes would underflow in single precision.
        log_acc = np.zeros((self.f.size, input_data.size), dtype=rdt)
        for i, (engine, rows) in enumerate(zip(self._engines, self._rows)):
            _accumulate_log_magnitude(
                log_acc, engine.cwt(input_data), rows, self._weights[i, rows].astype(rdt), tiny
            )
        _geometric_mean_from_log(log_acc, self.orders.astype(rdt))
        return log_acc

    def power(self, result: np.ndarray) -> np.ndarray:
        """Superlet power, ``result ** 2``.

        Parameters
        ----------
        result : np.ndarray
            Output of :meth:`transform`.

        Returns
        -------
        np.ndarray
            Power in signal_units^2, same shape as *result*.
        """
        return result**2
