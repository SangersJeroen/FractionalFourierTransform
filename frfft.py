# pyright: strict
"""
Methods that implement the fractional fourier transform by using
method 2 from: Ozaktas et al, 1996
"""

from typing import TypeAlias
import numpy as np
from numpy.fft import fftn, ifftn, fftshift
from numpy.typing import NDArray

from functools import lru_cache

RSamplesND: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.float32]]
CSamplesND: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.complex128]]


def chirp_function(alpha: float, shape: tuple[int, ...]):
    """
    Thin wrapper around `exp_arg` to allow that function to be cached.
    Implements eq. 16
    """
    chirp_arg: np.ndarray[tuple[int, ...], np.dtype[np.complex128]] = exp_arg(shape)
    return np.exp(alpha * chirp_arg)


@lru_cache
def exp_arg(shape: tuple[int, ...]) -> NDArray[np.complex128]:
    """
    Computes and caches the complex argument of eq 16
    """
    coords = np.meshgrid(
        *[fftshift(np.arange(length) - length / 2) ** 2 / length for length in shape]
    )
    _sum_of_coord: NDArray[np.float32] = np.array(coords).sum(axis=0)

    _exp_arg: NDArray[np.complex128] = -1j * np.pi * _sum_of_coord
    return _exp_arg


def frfft_impl(samples: RSamplesND | CSamplesND, order: float) -> CSamplesND:
    assert (
        0.5 <= abs(order) <= 1.5
    ), f"""Order {order:.2f} of Fractional FFT not in interval [0.5, 1.5]!
    Call frfft to correctly process order.
    """
    _shape = samples.shape
    _phi: float = order * np.pi / 2
    _alph: float = 1.0 / np.tan(_phi)
    _beta: float = np.sqrt(1.0 + _alph**2)

    _scaler: np.complex128 = np.sqrt((1 - 1j * _alph) / np.prod(_shape))

    _modulator: CSamplesND = chirp_function(_alph - _beta, _shape)
    _filter: CSamplesND = chirp_function(_beta, _shape)

    _modulated_f: CSamplesND = _modulator * samples
    _shannon_fg: CSamplesND = ifftn(fftn(_filter) * fftn(_modulated_f))
    _frac_fourier_transform_samples: CSamplesND = _scaler * _modulator * _shannon_fg
    return _frac_fourier_transform_samples


def frfft(samples: RSamplesND | CSamplesND, order: float) -> CSamplesND:
    # Fractional Fourier transform is cyclic over order 4, i.e. order = 4 = 0
    order_mod: float = order % 4.0

    if order_mod == 0:
        return samples.astype(dtype=np.complex128)
    elif order_mod < 0.5:
        samples = ifftn(samples, norm="ortho")  # order -1 performed
        return frfft_impl(samples, order=1 + order)
    elif order_mod >= 1.5:
        samples = fftn(samples, norm="ortho")  # order 1 performed
        norder = order - 1
        return frfft(samples, norder)
    else:
        return frfft_impl(samples, order)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from time import time_ns

    NX = 1_000
    NZ = 1_000
    x = np.linspace(0, 5, NX)
    x = x - x.max() / 2
    y = np.zeros(NX)
    y[np.abs(x) < 2] = 1

    orders = np.linspace(0.9, 1.1, NZ)
    sections = np.zeros((NZ, NX))

    start = time_ns()
    for i, ord in enumerate(orders):
        section = fftshift(np.abs(frfft(fftshift(y), ord)))
        sections[i] = section / np.abs(section).sum()
    end = time_ns()
    print(f"Computation took: {(end-start)/1e6:.2f} msec")

    plt.pcolormesh(x, orders, sections, cmap="gray", vmax=0.08)
    plt.colorbar()
    plt.xlabel('Probe cross-section')
    plt.ylabel('Z / order')
    plt.savefig('probe_cross_section.png')
    plt.show()
