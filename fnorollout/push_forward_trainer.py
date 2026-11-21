import random
from typing import override

import torch
from neuralop.training import Trainer


class PushForwardTrainer(Trainer):
    """
    Performs push forward training to train an FNO model.
    Overrides neuralop Trainer's train method.
    Trains on dataloader of a TrajectoryTimeSeriesDataset instance

    Additional arguments:
    skip_steps: Number of forward passes to perform without training
    is_delta: Checks if data samples contain delta values instead of raw values
    """

    def __init__(
        self,
        *,
        model,
        n_epochs,
        skip_steps: int,
        is_delta: bool = False,
        wandb_log=False,
        device="cpu",
        mixed_precision=False,
        data_processor=None,
        eval_interval=1,
        log_output=False,
        use_distributed=False,
        verbose=False,
    ):
        super().__init__(
            model=model,
            n_epochs=n_epochs,
            wandb_log=wandb_log,
            device=device,
            mixed_precision=mixed_precision,
            data_processor=data_processor,
            eval_interval=eval_interval,
            log_output=log_output,
            use_distributed=use_distributed,
            verbose=verbose,
        )
        self.skip_steps = skip_steps
        self.is_delta = is_delta

    def _forward(
        self, input_window: torch.Tensor, is_delta: bool = False
    ) -> torch.Tensor:
        """
        window: B x T x C x H x W (in_normalizer space) -> raw model output, out_normalizer space.
        """
        B, n_input_snapshots, C, H, W = input_window.shape
        if self.mixed_precision:
            with torch.autocast(device_type=self.autocast_device_type):
                return self.model(input_window.reshape(B, n_input_snapshots * C, H, W))
        return self.model(input_window.reshape(B, n_input_snapshots * C, H, W))

    def _renormalize_prediction(
        self, raw_pred: torch.Tensor, rollout_steps: int
    ) -> torch.Tensor:
        """
        Output from previous forward is used as input for the next.
        But stats for x and y are different so the next input needs to inverted from y norm
        and normalized with x norm

        raw_pred: (B x C*rollout_steps x H x W)
        """
        B, combined_channels, H, W = (
            raw_pred.shape
        )  # combined_channels = C*rollout_steps
        raw_pred = raw_pred.reshape(
            B, rollout_steps, combined_channels // rollout_steps, H, W
        )

        real_pred = self.data_processor.out_normalizer.inverse_transform(raw_pred)
        next_input = self.data_processor.in_normalizer.transform(real_pred)

        return next_input

    @override
    def train_one_batch(self, idx, sample, training_loss):
        self.optimizer.zero_grad(set_to_none=True)
        if self.regularizer:
            self.regularizer.reset()
        if self.data_processor is not None:
            sample = self.data_processor.preprocess(sample)
        else:
            # load data to device if no preprocessor exists
            sample = {
                k: v.to(self.device) for k, v in sample.items() if torch.is_tensor(v)
            }

        x, y = sample["x"], sample["y"]
        B, target_timesteps, C, H, W = y.shape
        rollout_steps = target_timesteps // (self.skip_steps + 1)

        if isinstance(y, torch.Tensor):
            self.n_samples += y.shape[0]
        else:
            self.n_samples += 1

        # The first skip_steps forward passes only feed the model its own prior predictions
        # without updating weights
        current_input = x

        batch_skip_steps = random.randint(0, self.skip_steps)
        with torch.no_grad():
            for _ in range(batch_skip_steps):
                raw_pred = self._forward(
                    input_window=current_input, is_delta=self.is_delta
                )
                next_snapshot = (
                    self._renormalize_prediction(raw_pred, rollout_steps)
                    if self.data_processor is not None
                    else raw_pred
                )
                current_input = next_snapshot

        pred = self._forward(input_window=current_input, is_delta=self.is_delta)

        if (
            self.epoch == 0
            and idx == 0
            and self.verbose
            and isinstance(pred, torch.Tensor)
        ):
            print(f"Raw outputs of shape {pred.shape}")

        if self.data_processor is not None:
            pred, sample = self.data_processor.postprocess(pred, sample)

        target = y[
            :, batch_skip_steps * rollout_steps : (batch_skip_steps + 1) * rollout_steps
        ]
        target = target.reshape(B, rollout_steps * C, H, W)

        loss = 0.0

        if self.mixed_precision:
            with torch.autocast(device_type=self.autocast_device_type):
                loss += training_loss(pred, y=target)
        else:
            loss += training_loss(pred, y=target)

        if self.regularizer:
            loss += self.regularizer.loss

        return loss

    @override
    def eval_one_batch(self, sample, eval_losses, return_output: bool = False):
        if self.data_processor is not None:
            sample = self.data_processor.preprocess(sample)
        else:
            sample = {
                k: v.to(self.device) for k, v in sample.items() if torch.is_tensor(v)
            }

        x, y = sample["x"], sample["y"]
        self.n_samples += y.shape[0]
        B, target_timesteps, C, H, W = y.shape
        rollout_steps = target_timesteps // (self.skip_steps + 1)

        # Trainer.evaluate() already wraps this whole call in torch.no_grad()
        # and puts data_processor into eval mode
        eval_skip_steps = random.randint(0, self.skip_steps)
        current_input = x
        for _ in range(eval_skip_steps):
            raw_pred = self._forward(input_window=current_input, is_delta=self.is_delta)
            next_snapshot = (
                self._renormalize_prediction(raw_pred, rollout_steps)
                if self.data_processor is not None
                else raw_pred
            )
            current_input = next_snapshot

        out = self._forward(input_window=current_input, is_delta=self.is_delta)

        if self.data_processor is not None:
            out = out.reshape(B, rollout_steps, C, H, W)
            out, sample = self.data_processor.postprocess(out, sample)
            out = out.reshape(B, rollout_steps * C, H, W)

        target = y[
            :, eval_skip_steps * rollout_steps : (eval_skip_steps + 1) * rollout_steps
        ]
        target = target.reshape(B, rollout_steps * C, H, W)

        eval_step_losses = {
            loss_name: loss(out, y=target) for loss_name, loss in eval_losses.items()
        }

        if return_output:
            return eval_step_losses, out
        return eval_step_losses, None
