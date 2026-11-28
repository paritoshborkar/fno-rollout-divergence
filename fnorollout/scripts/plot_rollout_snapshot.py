"""
Plot a single timestep from a trajectory NetCDF: the mean horizontal velocity
profile (along height), the kinetic energy spectrum by wavenumber, and the
streamfunction field - all derived from vorticity via
fnorollout.stats.trajectory_metrics.Vorticity2DTrajectoryMetrics.

Usage:
    uv run python -m fnorollout.scripts.plot_rollout_snapshot --path outputs/.../rollout_prediction.nc --timestep-index 0
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from fnorollout.stats.trajectory_metrics import Vorticity2DTrajectoryMetrics


def load_snapshot_stats(
    path: Path, channel: str, timestep_index: int
) -> Vorticity2DTrajectoryMetrics:
    dataset = xr.open_dataset(path)
    snapshot = torch.from_numpy(dataset[channel].isel(t=timestep_index).values).float()

    dx = float(dataset["x"][1] - dataset["x"][0])
    dy = float(dataset["y"][1] - dataset["y"][0])

    return Vorticity2DTrajectoryMetrics(snapshot.unsqueeze(0), dx=dx, dy=dy)


def plot_snapshot(stats: Vorticity2DTrajectoryMetrics, t: float) -> None:
    velocity_profile = stats.mean_horizonal_velocity_per_snapshot()[0].numpy()
    height = np.arange(len(velocity_profile))

    kx, ky, ke_spectrum_2d = stats.kinetic_energy_spectrum_2d_per_snapshot()
    ke_spectrum_2d = ke_spectrum_2d[0].numpy()

    streamfunction = stats.streamfunction_per_snapshot()[0].numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(velocity_profile, height, color="b")
    axes[0].set_title("Mean horizontal velocity")
    axes[0].set_ylabel("y")

    try:
        zonal_width = stats.zonal_jet_width(0)
        width_text = f"Mean Zonal Width: {zonal_width:.3f}"
    except ValueError:
        width_text = "mean zonal width: n/a (no jets found)"
    axes[0].set_xlabel(f"mean u\n{width_text}")

    # kx is derived from the trajectory's last (X) axis, ky from its
    # second-to-last (Y) axis, but imshow plots dim0 along the Y-axis and dim1
    # along the X-axis, so the extent (and labels) need ky first, then kx.
    spectrum_extent = [
        ky.min().item(),
        ky.max().item(),
        kx.min().item(),
        kx.max().item(),
    ]
    spectrum_image = axes[1].imshow(
        ke_spectrum_2d,
        cmap="viridis",
        origin="lower",
        extent=spectrum_extent,
    )
    fig.colorbar(spectrum_image, ax=axes[1], label="E(kx, ky)")
    axes[1].set_title("Kinetic energy spectrum")
    axes[1].set_xlabel("ky")
    axes[1].set_ylabel("kx")
    axes[1].set_xlim(-40, 40)
    axes[1].set_ylim(-40, 40)
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    image = axes[2].imshow(streamfunction, cmap="RdBu", origin="lower")
    fig.colorbar(image, ax=axes[2])
    axes[2].set_title("Streamfunction")

    fig.suptitle(f"t={t:.2f}")
    fig.tight_layout()
    plt.show()


def main(cmd_args) -> None:
    path = Path(cmd_args.path)
    dataset = xr.open_dataset(path)
    t = float(dataset["t"][cmd_args.timestep_index])

    stats = load_snapshot_stats(path, cmd_args.channel, cmd_args.timestep_index)
    plot_snapshot(stats, t=t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="Path to a trajectory NetCDF file")
    parser.add_argument(
        "--channel", default="zeta", help="Variable name for vorticity data"
    )
    parser.add_argument(
        "--timestep-index",
        type=int,
        required=True,
        help="Index into the trajectory's time dimension to plot",
    )
    cmd_args = parser.parse_args()
    main(cmd_args)
