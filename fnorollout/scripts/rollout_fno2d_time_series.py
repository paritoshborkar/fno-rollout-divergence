"""
Perform rollout on a trained FNO2D model that predicts raw snapshot values
directly. Hydra composes configs/rollout_config.yaml. Loads a previous training
run and saves the predicted rollout as an experiment outcome.

For a model trained on vorticity deltas instead (data.type: delta, see
fnorollout.data.datasets.TrajectoryDeltaDataset), use
fnorollout.scripts.rollout_fno2d_delta instead.

Usage:
    uv run python -m fnorollout.scripts.rollout_fno2_push_forward artifacts.path=<train_artifacts_path> output_path=<predicted rollout path>
    uv run python -m fnorollout.scripts.rollout_fno2d_push_forward +rollout_experiments=experiment_1
"""

import hydra
import torch
from neuralop.data.transforms.data_processors import DefaultDataProcessor
from omegaconf import DictConfig

from fnorollout.utils import register_utcnow_resolver
from fnorollout.utils.rollout_utils import run_rollout_and_save

register_utcnow_resolver()


def rollout(
    model: torch.nn.Module,
    data_processor: DefaultDataProcessor,
    initial_snapshots: torch.Tensor,
    rollout_steps: int = 100,
    n_input_snapshots: int = 1,
):
    """
    Run an autoregressive rollout using a trained FNO2D model.

    data_processor: Pre/post processing applied on raw trajectory snapshots
    initial_snapshots: Initial trajectory snapshots to rollout from: Shape -> n_input_snapshots x C x H x W
    rollout_steps: Number of autoregressive model.forward() calls to run
    n_input_snapshots: Number of time snapshots stacked into the channel dimension
    """

    model.eval()

    _, C, H, W = initial_snapshots.shape

    # In and Out normalizers have different statistics,
    # so predicted snapshots must be inversed transformed first before
    # adding to raw values
    real_snapshots = list(
        torch.split(initial_snapshots, split_size_or_sections=1, dim=0)
    )

    initial_snapshots = initial_snapshots.unsqueeze(
        dim=0
    )  # (1, n_input_snapshots, C, H, W)
    current_window = data_processor.in_normalizer.transform(initial_snapshots)

    print(f"Current window shape: {current_window.shape}")
    for _ in range(rollout_steps):
        input = current_window.squeeze(dim=0).reshape(1, n_input_snapshots * C, H, W)
        predicted_snapshots = model.forward(input)
        _, pred_channels, _, _ = predicted_snapshots.shape
        predicted_snapshots = predicted_snapshots.reshape(
            1, pred_channels // C, C, H, W
        )
        raw_predicted_snapshots = data_processor.out_normalizer.inverse_transform(
            predicted_snapshots
        )

        current_window = data_processor.in_normalizer.transform(raw_predicted_snapshots)
        raw_predicted_snapshots = list(
            torch.split(
                raw_predicted_snapshots.squeeze(dim=0), split_size_or_sections=1, dim=0
            )
        )
        real_snapshots.extend(raw_predicted_snapshots)

    # real_snapshots was never in a normalized space
    predicted_trajectory = torch.cat(real_snapshots, dim=0)

    return predicted_trajectory


@hydra.main(
    version_base=None, config_path="../../configs", config_name="rollout2d_config"
)
def main(config: DictConfig):
    """
    Performs a rollout on a trained FNO2D model
    """
    run_rollout_and_save(config, rollout_fn=rollout)


if __name__ == "__main__":
    main()
