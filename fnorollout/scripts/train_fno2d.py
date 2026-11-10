"""Training entrypoint. Hydra composes configs/config.yaml; wandb tracks the run;
Hydra's own run dir (see hydra.run.dir in configs/config.yaml) holds per-run logs
and is where training artifacts (see `training.artifacts.path`) should be written.

Usage:
    uv run python -m fnorollout.scripts.train_fno2d
    uv run python -m fnorollout.scripts.train_fno2d +training_experiments=default
"""

from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from neuralop.models import FNO
from neuralop.training import Trainer
from omegaconf import DictConfig, OmegaConf

import wandb
from fnorollout.data.data_utils import (
    create_neuralop_dataloaders,
)
from fnorollout.data.preprocessing import build_data_processor
from fnorollout.schemas.configs import Config
from fnorollout.utils import register_utcnow_resolver, set_seeds
from fnorollout.utils.train_utils import (
    init_wandb,
    load_optimizer,
    load_scheduler,
    log_artifacts_to_wandb,
    save_pre_run_artifacts,
    train_loop,
)

register_utcnow_resolver()


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(config: DictConfig) -> None:
    # Set device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    # Load and validate configs
    raw_config = OmegaConf.to_container(config)
    _ = Config(**raw_config)  # Validates main config with pydantic

    print("Loaded data, model and training configs")

    set_seeds(seed=config.seed)
    init_wandb(config)

    data_config = config.data
    model_config = config.model
    train_config = config.training
    loss_config = config.loss

    # Create data loaders for training and validation
    train_dataloader, val_dataloader = create_neuralop_dataloaders(
        data_config=data_config, train_config=train_config
    )

    print("Instantiating model")
    model: FNO = instantiate(model_config)
    model.to(device=DEVICE)
    print(f"Instantiated model {model_config._target_}")

    print("Creating optimizer and scheduler")
    optimizer = load_optimizer(train_config=train_config, model=model)
    scheduler = load_scheduler(train_config=train_config, optimizer=optimizer)
    print(f"Finished loading {train_config.optimizer._target_} optimizer")
    print(f"Finished loading {train_config.scheduler._target_} scheduler")

    print("Fitting data preprocessor")
    data_processor = build_data_processor(
        train_dataloader.dataset, preprocessing_config=data_config.preprocessing
    )

    artifacts_dir = Path(train_config.artifacts.path)
    save_pre_run_artifacts(
        config=config, artifacts_dir=artifacts_dir, data_processor=data_processor
    )

    print("Creating trainer")
    trainer = Trainer(
        model=model,
        n_epochs=train_config.epochs,
        device=DEVICE,
        data_processor=data_processor,
        wandb_log=True,
        verbose=True,
    )

    print("Starting training loop")
    train_loop(
        trainer=trainer,
        train_config=train_config,
        loss_config=loss_config,
        train_dataloader=train_dataloader,
        val_dataloaders=val_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    print("Saving artifacts post training")
    trainer.checkpoint(artifacts_dir)

    print("Logging training artifacts to wandb")
    log_artifacts_to_wandb(artifacts_dir)

    wandb.finish()


if __name__ == "__main__":
    main()
