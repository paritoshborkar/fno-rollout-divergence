# Create class that provides statistics about vorticity trajectory (simulated or predicted)

import numpy as np
import torch
from neuralop import H1Loss
from scipy.stats import wasserstein_distance


class TrajectoryMetrics:
    def __init__(self, trajectory: torch.Tensor, dx: float = 1.0, dy: float = 1.0):
        self.trajectory = trajectory
        self.dx = dx
        self.dy = dy


class Vorticity2DTrajectoryMetrics(TrajectoryMetrics):
    def __init__(self, trajectory: torch.Tensor, dx: float = 1.0, dy: float = 1.0):
        """
        trajectory: torch Tensor tracking vorticity over a 2D grid. Shape: T x Y x X
        dx: grid spacing in the x direction
        dy: grid spacing in the y direction

        Spectral quantities (psd, velocity, kinetic energy) use angular wavenumbers
        based on dx/dy (both default to 1.0, i.e. unit grid spacing, which caps the
        Nyquist wavenumber at +-pi regardless of resolution). Passing a non-default
        dx/dy rescales the wavenumber (and therefore velocity/energy) axis
        accordingly.
        """
        super().__init__(trajectory=trajectory, dx=dx, dy=dy)
        self.kx, self.ky = self._wavenumbers()

    def mean_per_snapshot(self) -> torch.Tensor:
        """
        Spatial mean of vorticity at each timestep. Shape: (T,)
        """
        return self.trajectory.mean(dim=(-2, -1))

    def variance_per_snapshot(self) -> torch.Tensor:
        """
        Spatial variance of vorticity at each timestep. Shape: (T,)
        """
        return self.trajectory.var(dim=(-2, -1))

    def _wavenumbers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        kx, ky: 1D angular wavenumber axes, based on dx/dy. kx has length matching
        the trajectory's last (X) axis, ky matching its second-to-last (Y) axis
        """
        ny, nx = self.trajectory.shape[-2], self.trajectory.shape[-1]
        device = self.trajectory.device
        kx = 2 * torch.pi * torch.fft.fftfreq(n=nx, d=self.dx, device=device)
        ky = 2 * torch.pi * torch.fft.fftfreq(n=ny, d=self.dy, device=device)

        return kx, ky

    def _wavenumber_grids(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Kx, Ky: 2D wavenumber grids broadcastable against the trajectory's (Y, X)
        """
        Ky, Kx = torch.meshgrid(self.ky, self.kx, indexing="ij")
        return Kx, Ky

    def psd_per_snapshot(
        self, n_bins: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates the isotropic Power Spectral Density of vorticity per snapshot:
        |zeta_hat(k)|^2 radially binned over wavenumber magnitude |k|.

        Returns (k_bins, psd) where k_bins has shape (n_bins,) and psd has shape
        (T, n_bins).
        """
        zeta_hat = torch.fft.fft2(self.trajectory, dim=(-2, -1))
        power = zeta_hat.abs() ** 2

        Kx, Ky = self._wavenumber_grids()
        k = torch.sqrt(Kx**2 + Ky**2)

        ny, nx = self.trajectory.shape[-2], self.trajectory.shape[-1]
        n_bins = n_bins or max(nx, ny) // 2
        bin_edges = torch.linspace(0, k.max(), n_bins + 1, device=k.device)
        bin_indices = torch.bucketize(k.flatten(), bin_edges[1:-1])

        power_flat = power.reshape(*power.shape[:-2], -1)
        psd = torch.zeros(*power.shape[:-2], n_bins, device=power.device)
        for b in range(n_bins):
            mask = bin_indices == b
            if mask.any():
                psd[..., b] = power_flat[..., mask].sum(dim=-1)

        k_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        return k_centers, psd

    def kinetic_energy_psd_per_snapshot(
        self, n_bins: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates the isotropic kinetic energy spectrum E(k): 0.5*(|u_hat(k)|^2 +
        |v_hat(k)|^2), radially binned over wavenumber magnitude |k|, derived from
        vorticity via the streamfunction-based velocity field (velocity_per_snapshot).

        Returns (k_bins, energy_spectrum) where k_bins has shape (n_bins,) and
        energy_spectrum has shape (T, n_bins).
        """
        u, v = self.velocity_per_snapshot()
        u_hat = torch.fft.fft2(u, dim=(-2, -1))
        v_hat = torch.fft.fft2(v, dim=(-2, -1))
        power = 0.5 * (u_hat.abs() ** 2 + v_hat.abs() ** 2)

        Kx, Ky = self._wavenumber_grids()
        k = torch.sqrt(Kx**2 + Ky**2)

        ny, nx = self.trajectory.shape[-2], self.trajectory.shape[-1]
        n_bins = n_bins or max(nx, ny) // 2
        bin_edges = torch.linspace(0, k.max(), n_bins + 1, device=k.device)
        bin_indices = torch.bucketize(k.flatten(), bin_edges[1:-1])

        power_flat = power.reshape(*power.shape[:-2], -1)
        energy_spectrum = torch.zeros(*power.shape[:-2], n_bins, device=power.device)
        for b in range(n_bins):
            mask = bin_indices == b
            if mask.any():
                energy_spectrum[..., b] = power_flat[..., mask].sum(dim=-1)

        k_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        return k_centers, energy_spectrum

    def kinetic_energy_spectrum_2d_per_snapshot(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Unbinned 2D kinetic energy spectrum E(kx, ky) = 0.5*(|u_hat|^2 + |v_hat|^2),
        fftshifted so the zero wavenumber is centered.

        Returns (kx, ky, energy_2d): kx/ky are fftshifted 1D wavenumber axes,
        energy_2d has shape (T, Y, X).
        """
        u, v = self.velocity_per_snapshot()
        u_hat = torch.fft.fft2(u, dim=(-2, -1), norm="forward")
        v_hat = torch.fft.fft2(v, dim=(-2, -1), norm="forward")
        power = 0.5 * (u_hat.abs() ** 2 + v_hat.abs() ** 2)

        kx = torch.fft.fftshift(self.kx)
        ky = torch.fft.fftshift(self.ky)
        power = torch.fft.fftshift(power, dim=(-2, -1))

        return kx, ky, power

    def enstrophy_per_snapshot(self) -> torch.Tensor:
        """
        Enstrophy density (0.5 * mean(zeta^2)) at each timestep. Shape: (T,)
        """
        return 0.5 * (self.trajectory**2).mean(dim=(-2, -1))

    def total_enstrophy(self) -> torch.Tensor:
        """
        Time averaged enstrophy of the system
        """
        return self.enstrophy_per_snapshot().mean()

    def _psi_hat_per_snapshot(self) -> torch.Tensor:
        """
        Streamfunction in Fourier space, solved spectrally from vorticity
        (Delta psi = -zeta -> psi_hat = zeta_hat / k^2, zero mode forced to 0)
        """
        Kx, Ky = self._wavenumber_grids()
        k2 = Kx**2 + Ky**2
        k2[0, 0] = 1.0  # avoid divide-by-zero; zero mode is forced to 0 below anyway

        zeta_hat = torch.fft.fft2(self.trajectory, dim=(-2, -1))
        psi_hat = zeta_hat / k2
        psi_hat[..., 0, 0] = 0.0

        return psi_hat

    def streamfunction_per_snapshot(self) -> torch.Tensor:
        """Real-space streamfunction derived from vorticity. Shape: T x Y x X."""
        return torch.fft.ifft2(self._psi_hat_per_snapshot(), dim=(-2, -1)).real

    def velocity_per_snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Velocity field (u, v) derived from vorticity via the streamfunction
        (Delta psi = -zeta, u = d(psi)/dy, v = -d(psi)/dx), computed spectrally.
        Each of shape T x Y x X.
        """
        psi_hat = self._psi_hat_per_snapshot()
        Kx, Ky = self._wavenumber_grids()

        u_hat = 1j * Ky * psi_hat
        v_hat = -1j * Kx * psi_hat

        u = torch.fft.ifft2(u_hat, dim=(-2, -1)).real
        v = torch.fft.ifft2(v_hat, dim=(-2, -1)).real

        return u, v

    def mean_horizonal_velocity_per_snapshot(self) -> torch.Tensor:
        """
        Calculates the mean horizontal velocity (u) profile along the y axis
        (height) per snapshot - u averaged over x. Shape: (T, Y)
        """
        u, _ = self.velocity_per_snapshot()
        return torch.mean(u, dim=-1)

    def mean_velocity_per_snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Spatial mean of each velocity component at each timestep. Each shape: (T,)"""
        u, v = self.velocity_per_snapshot()
        return u.mean(dim=(-2, -1)), v.mean(dim=(-2, -1))

    def mean_speed_per_snapshot(self) -> torch.Tensor:
        """Spatial mean of |velocity| at each timestep. Shape: (T,)"""
        u, v = self.velocity_per_snapshot()
        return torch.sqrt(u**2 + v**2).mean(dim=(-2, -1))

    def zonal_jet_width(self, snapshot_index: int) -> float:
        """
        Returns the mean zonal width of the zonal jets for a snapshot, in physical grid units
        """
        # Get snapshot from index
        # Get the mean horizontal velocity tensor -> (N, )
        # Get index when it first changes direction/sign -> start
        # Repeat at other end of the tensor -> end
        # Iterate from start -> end, and measure distances when sign changes
        # Take mean

        mean_horizonal_velocity = self.mean_horizonal_velocity_per_snapshot()
        snapshot_horizontal_velocity = mean_horizonal_velocity[snapshot_index]

        start = 0
        grid_size = len(snapshot_horizontal_velocity)
        while (
            start < grid_size
            and snapshot_horizontal_velocity[start] * snapshot_horizontal_velocity[0]
            > 0
        ):
            start += 1

        end = grid_size - 1
        while (
            end >= 0
            and snapshot_horizontal_velocity[end] * snapshot_horizontal_velocity[-1] > 0
        ):
            end -= 1

        zonal_widths = []
        current_start = start
        for index in range(start, end + 1):
            if (
                snapshot_horizontal_velocity[index]
                * snapshot_horizontal_velocity[current_start]
                <= 0
                and current_start != index
            ):
                zonal_widths.append(index - current_start)
                current_start = index

        if not zonal_widths:
            raise ValueError("Flow too uniform, no jets found")

        return (
            self.dy * torch.mean(torch.tensor(zonal_widths, dtype=torch.float32)).item()
        )

    def energy_density_per_snapshot(self) -> torch.Tensor:
        """
        Mean kinetic energy density (0.5 * mean(u^2 + v^2)) at each timestep. Shape: (T,)
        """
        u, v = self.velocity_per_snapshot()
        return 0.5 * (u**2 + v**2).mean(dim=(-2, -1))

    def relative_l2_per_snapshot(
        self, baseline_trajectory: torch.Tensor
    ) -> torch.Tensor:
        """
        Relative L2 error against a baseline trajectory at each timestep:
        ||self - baseline|| / ||baseline||, spatial norm. Shape: (T,)
        """
        diff = (self.trajectory - baseline_trajectory).flatten(-2)
        base = baseline_trajectory.flatten(-2)

        return torch.linalg.norm(diff, dim=-1) / torch.linalg.norm(
            base, dim=-1
        )  # Default L2 norm

    def relative_l2(self, baseline_trajectory: torch.Tensor) -> torch.Tensor:
        """
        Calculte L2 loss relative to a simulated baseline trajectory
        """
        return self.relative_l2_per_snapshot(baseline_trajectory).mean()

    def h1_per_snapshot(self, baseline_trajectory: torch.Tensor) -> torch.Tensor:
        """
        H1 Sobolev-norm loss (neuralop.H1Loss, the same loss used for training)
        against a baseline trajectory, computed independently at each timestep -
        each snapshot is treated as its own batch-of-1 sample. Shape: (T,)
        """
        h1_loss = H1Loss(d=2, reduction="mean")
        num_timesteps = self.trajectory.shape[0]
        return torch.stack(
            [
                h1_loss(
                    self.trajectory[t : t + 1, ...], baseline_trajectory[t : t + 1, ...]
                )
                for t in range(num_timesteps)
            ]
        )

    def energy_drift_per_snapshot(
        self, baseline_trajectory: torch.Tensor
    ) -> torch.Tensor:
        """
        Difference in kinetic energy density between this trajectory and a baseline,
        at each timestep: KE_self(t) - KE_baseline(t). Shape: (T,)
        """
        baseline_stats = Vorticity2DTrajectoryMetrics(
            baseline_trajectory, dx=self.dx, dy=self.dy
        )
        return (
            self.energy_density_per_snapshot()
            - baseline_stats.energy_density_per_snapshot()
        )

    def energy_drift(self, baseline_trajectory: torch.Tensor) -> torch.Tensor:
        """
        Root-mean-square kinetic energy drift over the trajectory relative to a baseline.
        """
        drift = self.energy_drift_per_snapshot(baseline_trajectory)
        return torch.sqrt((drift**2).mean())

    def vorticity_rms(self) -> float:
        """
        Calculates RMS of the vorticity over the entire trajectory
        """
        return torch.sqrt(torch.mean(self.trajectory**2)).item()

    def wasserstein_1d(
        self,
        baseline_trajectory: torch.Tensor,
        pred_window: tuple[int, int | None] = (0, None),
        baseline_window: tuple[int, int | None] = (0, None),
    ) -> np.float64:
        """
        Returns the 1D Wasserstein distance between this trajectory and a baseline trajectory
        """
        pred_flattened = self.trajectory.detach()[
            pred_window[0] : pred_window[1], ...
        ].ravel()
        baseline_flattened = baseline_trajectory.detach()[
            baseline_window[0] : baseline_window[1], ...
        ].ravel()

        return wasserstein_distance(pred_flattened, baseline_flattened)
