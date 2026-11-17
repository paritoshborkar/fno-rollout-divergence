import torch
from torch import fft
from torch.nn import MSELoss


class SpectralLoss:
    """
    Calculates L2 loss between wavenumber spectra of predicted and simulated trajectories
    """

    def __init__(self):
        pass

    @property
    def name(self):
        return "wavenumber_spectrum_loss"

    def __call__(self, y_pred: torch.Tensor, y: torch.Tensor, **kwargs) -> torch.Tensor:
        pred_spectrum_magnitude = self._spectrum_magnitude(y_pred)
        target_spectrum_magnitude = self._spectrum_magnitude(y)

        return MSELoss()(pred_spectrum_magnitude, target_spectrum_magnitude)

    def _spectrum_magnitude(self, snapshot: torch.Tensor) -> torch.Tensor:
        """
        Calculates magnitude of the wavenumber spectrum for a snapshot
        """
        wave_fft = fft.fft2(snapshot, norm="forward", dim=(-2, -1))
        wave_fft = fft.fftshift(wave_fft, dim=(-2, -1))
        magnitude_spectrum = torch.abs(wave_fft)

        return magnitude_spectrum
