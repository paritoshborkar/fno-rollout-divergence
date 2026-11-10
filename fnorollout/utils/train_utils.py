"""
Shared utilities for FNO2D training entrypoints
"""

from pathlib import Path

from hydra.utils import instantiate
from neuralop.training import Trainer
from omegaconf import DictConfig, OmegaConf

import wandb
from fnorollout.data.preprocessing import save_data_processor


def load_optimizer(train_config: DictConfig, model):
    return instantiate(train_config.optimizer, params=model.parameters())


def load_scheduler(train_config: DictConfig, optimizer):
    return instantiate(train_config.scheduler, optimizer=optimizer)


def init_wandb(config: DictConfig) -> None:
    wandb.init(
        project=config.wandb.project,
        name=config.wandb.get("name"),
        entity=config.wandb.entity,
        mode=config.wandb.mode,
        tags=list(config.wandb.tags),
        config=OmegaConf.to_container(config, resolve=True),
    )


def save_pre_run_artifacts(
    config: DictConfig, artifacts_dir: Path, data_processor
) -> None:
    """
    Saves the composed Hydra config and data processor to the run's artifacts diectory
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, artifacts_dir / "config.yaml")
    save_data_processor(data_processor, artifacts_dir)


def log_artifacts_to_wandb(artifacts_dir: Path) -> None:
    artifact = wandb.Artifact(name=f"fno-artifacts-{wandb.run.id}", type="model")
    artifact.add_dir(str(artifacts_dir))
    wandb.log_artifact(artifact)


def train_loop(
    trainer: Trainer,
    train_config: DictConfig,
    loss_config: DictConfig,
    train_dataloader,
    val_dataloaders,
    optimizer,
    scheduler,
):
    training_loss = instantiate(loss_config.training_loss)
    eval_losses = instantiate(loss_config.eval_losses)

    return trainer.train(
        train_loader=train_dataloader,
        test_loaders=val_dataloaders,
        optimizer=optimizer,
        scheduler=scheduler,
        training_loss=training_loss,
        eval_losses=eval_losses,
        save_every=train_config.artifacts.save_every,
        save_dir=train_config.artifacts.path,
    )
