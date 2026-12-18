"""Tests for pyfcwt.superlets – the superlet transform (SLT / ASLT / FASLT)."""

import numpy as np
import pytest

from pyfcwt import PyFCWT, Superlet, Wavelet
from pyfcwt.frequencies import Frequencies
from pyfcwt.superlets import superlet_cycles_to_n_cycles

FS = 500.0
N = 2000


def _sine(freq, amp=1.0, n=N, fs=FS):
    return amp * np.sin(2 * np.pi * freq * np.arange(n) / fs)


def _naive_superlet(x, sl):
    """Direct time-domain superlet with the same wavelets, one convolution
    per wavelet per frequency.  Wavelets are unnormalised, so rows agree
    with ``Superlet.transform`` only up to a per-row constant."""
    out = np.zeros((sl.f.size, x.size))
    for r, (f, order) in enumerate(zip(sl.f, sl.orders)):
        log_acc = np.zeros(x.size)
        n_wavelets = int(np.ceil(order))
        for i in range(n_wavelets):
            weight = min(1.0, order - i)
            w = Wavelet(fs=FS, n_cycles=float(superlet_cycles_to_n_cycles(sl.cycles[i])))
            conv = np.convolve(x, w.time(f), mode="same")
            log_acc += weight * np.log(np.abs(conv))
        out[r] = np.exp(log_acc / order)
    return out


# ------------------------------------------------------------------ #
# Orders, cycles and weights
# ------------------------------------------------------------------ #
class TestConfiguration:
    def test_fixed_order(self):
        sl = Superlet(FS, 10.0, 50.0, 9, order=4)
        np.testing.assert_array_equal(sl.orders, 4.0)
        assert len(sl._engines) == 4

    def test_adaptive_order_linear_in_frequency(self):
        sl = Superlet(FS, 10.0, 50.0, 9, order=(1, 5), scaling="linear")
        # f is descending, so the order goes from 5 at f1 to 1 at f0.
        np.testing.assert_allclose(sl.orders, 1 + 4 * (sl.f - 10.0) / 40.0)
        assert sl.orders[0] == pytest.approx(5.0)
        assert sl.orders[-1] == pytest.approx(1.0)

    def test_non_fractional_orders_are_integers(self):
        sl = Superlet(FS, 10.0, 50.0, 9, order=(1, 5.5), fractional=False)
        np.testing.assert_array_equal(sl.orders, np.rint(sl.orders))

    def test_multiplicative_cycles(self):
        sl = Superlet(FS, 10.0, 50.0, 5, base_cycles=3, order=4)
        np.testing.assert_array_equal(sl.cycles, [3, 6, 9, 12])

    def test_additive_cycles(self):
        sl = Superlet(FS, 10.0, 50.0, 5, base_cycles=3, order=4, mode="additive")
        np.testing.assert_array_equal(sl.cycles, [3, 4, 5, 6])

    def test_weights_sum_to_order(self):
        sl = Superlet(FS, 10.0, 50.0, 13, order=(1.3, 6.7))
        np.testing.assert_allclose(sl._weights.sum(axis=0), sl.orders)

    def test_engines_only_cover_needed_frequencies(self):
        sl = Superlet(FS, 10.0, 50.0, 9, order=(1, 3), scaling="linear")
        sizes = [rows.size for rows in sl._rows]
        assert sizes[0] == 9
        assert sizes == sorted(sizes, reverse=True)

    def test_cycle_conversion(self):
        # sigma_t = c / (5 f) must equal n_cycles / (2 pi f).
        c = 3.0
        assert superlet_cycles_to_n_cycles(c) / (2 * np.pi) == pytest.approx(c / 5)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"order": 0.5},
            {"order": (0, 3)},
            {"mode": "bogus"},
            {"base_cycles": 0},
            {"f0": 50.0, "f1": 10.0},
            {"f1": 300.0},
        ],
    )
    def test_invalid_arguments(self, kwargs):
        args = {"fs": FS, "f0": 10.0, "f1": 50.0, "fn": 5} | kwargs
        with pytest.raises(ValueError):
            Superlet(**args)


# ------------------------------------------------------------------ #
# Transform output
# ------------------------------------------------------------------ #
class TestTransform:
    @pytest.mark.parametrize(
        "dtype, out_dtype", [("complex64", np.float32), ("complex128", np.float64)]
    )
    def test_shape_and_dtype(self, dtype, out_dtype):
        sl = Superlet(FS, 10.0, 50.0, 7, order=(1, 3), dtype=dtype)
        result = sl.transform(_sine(20.0))
        assert result.shape == (7, N)
        assert result.dtype == out_dtype
        assert np.all(np.isfinite(result))
        assert np.all(result >= 0)

    def test_order_one_equals_cwt_magnitude(self):
        sl = Superlet(FS, 10.0, 50.0, 7, base_cycles=3, order=1, dtype="complex128")
        w = Wavelet(fs=FS, n_cycles=float(superlet_cycles_to_n_cycles(3)))
        engine = PyFCWT(w, Frequencies(w, 10.0, 50.0, 7, FS), dtype="complex128")
        x = np.random.default_rng(0).standard_normal(N)
        np.testing.assert_allclose(sl.transform(x), np.abs(engine.cwt(x)), rtol=1e-10)

    @pytest.mark.parametrize("order", [3, (1, 4), (1.5, 3.5)])
    def test_matches_naive_superlet(self, order):
        sl = Superlet(FS, 20.0, 60.0, 6, base_cycles=3, order=order, dtype="complex128")
        x = np.random.default_rng(1).standard_normal(N)
        fast = sl.transform(x)
        naive = _naive_superlet(x, sl)
        edge = 300
        for a, b in zip(fast[:, edge:-edge], naive[:, edge:-edge]):
            gain = np.dot(a, b) / np.dot(b, b)
            assert np.linalg.norm(a - gain * b) / np.linalg.norm(a) < 2e-3

    @pytest.mark.parametrize("order", [1, 3, (1, 5), (2.5, 6.5)])
    def test_sine_amplitude_in_signal_units(self, order):
        """A stationary sine of amplitude A gives about A at its frequency."""
        sl = Superlet(FS, 10.0, 60.0, 11, order=order, scaling="linear")
        f = sl.f[4]
        result = sl.transform(_sine(f, amp=2.5, n=6000))
        np.testing.assert_allclose(result[4, 2500:-2500], 2.5, rtol=2e-2)

    def test_higher_order_sharpens_frequency(self):
        """More wavelets in the set narrow the response to a pure tone."""
        x = _sine(30.0, n=6000)

        def spread(order):
            sl = Superlet(FS, 10.0, 60.0, 101, order=order, scaling="linear")
            m = sl.transform(x)[:, 2500:-2500].mean(axis=1)
            return np.sum(m > 0.5 * m.max())

        assert spread(5) < spread(1)

    def test_silence_is_finite(self):
        sl = Superlet(FS, 10.0, 50.0, 5, order=(1, 3))
        result = sl.transform(np.zeros(N))
        assert np.all(np.isfinite(result))
        assert np.all(result < 1e-10)

    def test_power(self):
        sl = Superlet(FS, 10.0, 50.0, 5, order=2)
        result = sl.transform(_sine(20.0))
        np.testing.assert_allclose(sl.power(result), result**2)

    def test_rejects_non_1d_input(self):
        sl = Superlet(FS, 10.0, 50.0, 5, order=2)
        with pytest.raises(ValueError):
            sl.transform(np.zeros((2, N)))
