"""Dataset classes for loading trajectory data (e.g. GeophysicalFlows.jl NetCDF output)."""

from pathlib import Path

import torch
import xarray as xr
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):
    """
    Multi-trajectory dataset to track one or more fluid flow variables (e.g. vorticity, streamfunction) over time.
    Follows the dataset format required by the neuralop package trainer
    """

    def __init__(
        self,
        file_paths: list[Path],
        channel_names: list[str],
        rollout_steps: int = 1,
        n_input_snapshots: int = 1,
        slicing_index: int = 0,
        channel_dim=1,
    ):
        """
        path: Path to directory with trajectory NetCDF files
        channel_names: Channel names per snapshot of the trajectory
        rollout_steps: Number of snapshots as prediction
        n_input_snapshots: Number of snapshots as input
        slicing_index: Time dimension index to slice after and include in the samples
        """

        super().__init__()
        # Julia datagen scripts write NetCDF with dim order (x, y, t);
        # xarray/netCDF4 reads that reversed as (t, y, x)
        self.file_paths = file_paths
        self.channel_names = channel_names
        self.channel_dim = channel_dim
        self.rollout_steps = rollout_steps
        self.n_input_snapshots = n_input_snapshots
        self.trajectories = self._load_trajectories()

        self.indices = [
            (traj_index, time_index)
            for traj_index, trajectory in enumerate(self.trajectories)
            for time_index in range(
                slicing_index + self.n_input_snapshots - 1,
                trajectory.size(0)
                - self.rollout_steps,  # Every time window is of size n_input_snapshots + rollout_steps
            )  # 0th dimension for time
        ]  # Creates a tuple of (trajectory index, time index) for each trajectory

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index: int):
        """
        Returns a snapshot with key value "x"
        and the next snapshot in the rollout step with key value "y"

        x and y are used to match with expected keys by neuralop package,
        not to be confused with x and y axes
        """
        traj_index, time_index = self.indices[index]
        trajectory = self.trajectories[traj_index]

        _, Channels, Height, Width = trajectory.shape

        return {
            "x": trajectory[
                time_index - self.n_input_snapshots + 1 : time_index + 1, ...
            ].reshape(
                self.n_input_snapshots * Channels,
                Height,
                Width,
            ),  # Previous snapshots are shaped as channel inputs
            "y": trajectory[
                time_index + 1 : time_index + 1 + self.rollout_steps, ...
            ].reshape(
                self.rollout_steps * Channels, Height, Width
            ),  # Future snapshots are shaped as channel outputs
        }

    def _load_trajectories(self) -> list[torch.Tensor]:
        trajectories = []

        for file_path in self.file_paths:
            dataset_nc = xr.open_dataset(file_path)

            # Read channel data from xarray data
            # By default only one channel
            channel_data = [
                torch.from_numpy(dataset_nc[channel_name].values).float()
                for channel_name in self.channel_names
            ]

            # Create new dim for channel
            trajectory = torch.stack(
                channel_data, dim=self.channel_dim
            )  # T x C x Y x X
            trajectories.append(trajectory)

        return trajectories


class TrajectoryDeltaDataset(TrajectoryDataset):
    """
    Multi-trajectory dataset of delta values to track one or more fluid flow variables,
    (e.g. vorticity, streamfunction) over time.
    Follows the dataset format required by the neuralop package trainer.

    Each y is the change in values in time after the input snapshots
    """

    def __init__(
        self,
        file_paths,
        channel_names,
        rollout_steps=1,
        n_input_snapshots=1,
        slicing_index=0,
        channel_dim=1,
    ):
        super().__init__(
            file_paths,
            channel_names,
            rollout_steps,
            n_input_snapshots,
            slicing_index,
            channel_dim,
        )

    def __getitem__(self, index: int):
        """
        Returns a snapshot with key value "x"
        and the next snapshot in the rollout step with key value "y"

        x and y are used to match with expected keys by neuralop package,
        not to be confused with x and y axes
        """
        traj_index, time_index = self.indices[index]
        trajectory = self.trajectories[traj_index]

        _, Channels, Height, Width = trajectory.shape

        next_snapshots = trajectory[
            time_index : time_index + 1 + self.rollout_steps, ...
        ]
        y = torch.diff(
            next_snapshots, dim=0
        )  # Calculate delta between adjacent snapshots

        return {
            "x": trajectory[
                time_index - self.n_input_snapshots + 1 : time_index + 1, ...
            ].reshape(
                self.n_input_snapshots * Channels,
                Height,
                Width,
            ),  # Previous snapshots are shaped as channel inputs
            "y": y.reshape(
                self.rollout_steps * Channels, Height, Width
            ),  # Future snapshots are shaped as channel outputs
        }


class TrajectoryTimeSeriesDataset(TrajectoryDataset):
    """
    Like TrajectoryDataset, but keeps time as its own leading dimension instead of
    folding it into the channel axis.
    Samples are shaped (Time, Channels, Height, Width) rather than (Time * Channels, Height, Width).
    """

    def __init__(
        self,
        file_paths,
        channel_names,
        rollout_steps=1,
        n_input_snapshots=1,
        skip_steps=0,
        slicing_index=0,
        channel_dim=1,
    ):
        # This dataset is used in push forward training. Shapes of input and output should match
        assert n_input_snapshots == rollout_steps

        self.file_paths = file_paths
        self.channel_names = channel_names
        self.channel_dim = channel_dim
        self.rollout_steps = rollout_steps
        self.n_input_snapshots = n_input_snapshots
        self.trajectories = self._load_trajectories()
        self.skip_steps = skip_steps

        self.indices = [
            (traj_index, time_index)
            for traj_index, trajectory in enumerate(self.trajectories)
            for time_index in range(
                slicing_index + self.n_input_snapshots - 1,
                trajectory.size(0)
                - (
                    self.skip_steps * self.rollout_steps # Number of timestamps to ignore
                )
                - self.rollout_steps,  # Every output is of size rollout_steps
            )
        ]  # Creates a tuple of (trajectory index, time index) for each trajectory

    def __getitem__(self, index: int):
        """
        Returns a window of snapshots with key value "x" (shape:
        n_input_snapshots x Channels x Height x Width) and the following
        snapshots with key value "y" (shape: rollout_steps x Channels x Height x
        Width)
        """
        traj_index, time_index = self.indices[index]
        trajectory = self.trajectories[traj_index]

        return {
            "x": trajectory[
                time_index - self.n_input_snapshots + 1 : time_index + 1, ...
            ],
            "y": trajectory[
                (self.skip_steps * self.rollout_steps) + time_index + 1 : (
                    self.skip_steps * self.rollout_steps
                )
                + time_index
                + 1
                + self.rollout_steps,
                ...,
            ],
        }
