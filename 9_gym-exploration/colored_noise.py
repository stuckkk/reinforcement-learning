"""Action noise processes for exploration in continuous action spaces.

- powerlaw_psd_gaussian: Gaussian noise with power spectral density (PSD) ~ f^(-beta)
    beta = 0: white noise (no temporal correlation)
    beta = 1: pink noise
    beta = 2: red (Brownian-like) noise, strong temporal correlation
- ColoredNoise: hands out one sample per time step from a pre-sampled colored-noise sequence
- OUNoise: Ornstein-Uhlenbeck noise as used in the DDPG exercise
"""
import numpy as np


def powerlaw_psd_gaussian(beta, size, rng=None):
    """Sample Gaussian noise with a power spectral density proportional to f^(-beta).

    Args:
        beta: color exponent (0: white, 1: pink, 2: red)
        size: int or tuple. The LAST axis is the time axis, i.e. size=(n_dims, T) gives
              n_dims independent noise sequences of length T.
        rng:  optional np.random.Generator

    Returns:
        np.ndarray of shape `size` with zero mean and unit variance (in expectation)
    """
    rng = np.random.default_rng() if rng is None else rng
    size = tuple(np.atleast_1d(size))
    T = size[-1]

    # TODO: implement colored noise generation
    # 1. get the frequencies of the real FFT (np.fft.rfftfreq(T)): 0, 1/T, 2/T, ..., 1/2
    # 2. The DC component (f=0) would get an infinite amplitude: give it the amplitude of the
    #    lowest non-zero frequency, i.e. set f[0] = f[1].
    #    (Setting it to 0 would force every sequence to have zero mean -- why would that be bad?)
    # 3. compute the amplitude scaling `scale` of each frequency.
    #    Remember: PSD ~ |amplitude|^2 ~ f^(-beta)
    # 4. sample a random complex spectrum of shape size[:-1] + (len(f),): real and imaginary parts
    #    are independent standard normals, both multiplied by `scale`.
    # 5. For a real-valued signal the DC coefficient (index 0) and, for even T, the Nyquist
    #    coefficient (index -1) must be real: set their imaginary part to 0 and multiply their
    #    real part by sqrt(2) (to keep the power).
    # 6. transform back to the time domain with np.fft.irfft(..., n=T, axis=-1) and store it in x
    f = np.fft.rfftfreq(T)
    f[0] = f[1]
    scale = f ** (-beta / 2)
    real_parts = rng.standard_normal(size[:-1] + (len(f),))
    imaginary_parts = rng.standard_normal(size[:-1] + (len(f),))

    imaginary_parts[..., 0] = 0
    real_parts[..., 0] *= np.sqrt(2)

    if T % 2 == 0:
        imaginary_parts[..., -1] = 0
        real_parts[..., -1] *= np.sqrt(2)

    noise = scale * (real_parts + 1j * imaginary_parts)
    x = np.fft.irfft(noise, n=T, axis=-1)

    # normalize to unit variance (expected variance computed with Parseval's theorem)
    return x / _expected_std(scale, T)


def _expected_std(scale, T):
    """Expected standard deviation of np.fft.irfft of the random spectrum built above."""
    w = 4.0 * scale**2           # interior frequencies appear twice in the full spectrum
    w[0] = 2.0 * scale[0]**2     # DC appears once (but has the sqrt(2) boost)
    if T % 2 == 0:
        w[-1] = 2.0 * scale[-1]**2  # Nyquist appears once (but has the sqrt(2) boost)
    return np.sqrt(np.sum(w)) / T


class ColoredNoise:
    """Colored action noise. A new noise sequence is sampled at every reset (i.e. each episode).

    Call the object to get the noise for the next time step (shape: (action_dim,)).
    """

    def __init__(self, beta, action_dim, seq_len=1000, rng=None):
        self.beta = beta
        self.action_dim = action_dim
        self.seq_len = seq_len
        self.rng = np.random.default_rng() if rng is None else rng
        self.reset()

    def reset(self):
        self._buffer = powerlaw_psd_gaussian(self.beta, (self.action_dim, self.seq_len), self.rng)
        self._idx = 0

    def __call__(self):
        if self._idx >= self.seq_len:  # episode longer than expected: start a new sequence
            self.reset()
        n = self._buffer[:, self._idx]
        self._idx += 1
        return n

    def __repr__(self):
        return f"ColoredNoise(beta={self.beta})"


class OUNoise:
    """Ornstein-Uhlenbeck noise (Euler discretization), as in the DDPG exercise."""

    def __init__(self, action_dim, theta=0.15, dt=1e-2):
        self._shape = action_dim
        self._theta = theta
        self._dt = dt
        self.reset()

    def __call__(self):
        noise = (self.noise_prev
                 + self._theta * (-self.noise_prev) * self._dt
                 + np.sqrt(self._dt) * np.random.normal(size=self._shape))
        self.noise_prev = noise
        return noise

    def reset(self):
        self.noise_prev = np.zeros(self._shape)

    def __repr__(self):
        return f"OUNoise(theta={self._theta}, dt={self._dt})"


def make_noise(noise_type, action_dim, seq_len=1000):
    """Factory: noise_type is either 'ou', 'white', 'pink', 'red' or a number (beta)."""
    named = {"white": 0.0, "pink": 1.0, "red": 2.0}
    if noise_type == "ou":
        return OUNoise(action_dim)
    beta = named[noise_type] if noise_type in named else float(noise_type)
    return ColoredNoise(beta, action_dim, seq_len)
