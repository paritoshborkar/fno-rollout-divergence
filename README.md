# Fourier Neural Operator Long Horizon Rollout Divergence

A study of factors that drive long-horizon divergence in FNO rollouts, using controllable β-plane geostrophic turbulence in the Rhines regime as the test flow. 

This repository was used to train FNO2D models to emulate the formation of planetary zonal jets on a β-plane.

## Setup

This project requires uv and Julia. Setup the uv environment locally with
```
uv sync
```

Setup the Julia environment with
```
julia --project=fnorollout/julia/datagen -e 'using Pkg; Pkg.instantiate()'
```

Or to setup up the environments on a remote Linux instance use:
```
source scripts/setup_remote.sh
```

## Data Generation

Training data can be generated using Julia scripts under `fnorollout/julia/datagen` which uses the `GeophysicalFlows.jl` framework.

## Training

The training scripts in `fnorollout/scripts` read the Hydra config files `config` to run an end to end training pipeline.

```
uv run python -m fnorollout.scripts.train_fno2d +training_experiments=experiment_2.7
```

Training artifacts are saved under the `outputs` directory.

## Inference

To generate a rollout from a trained FNO model, use one of the rollout scripts that autoregressively makes predictions.

```
uv run python -m fnorollout.scripts.rollout_fno2d +rollout_experiments=experiment_1.1 training_experiment_id='1.0'
```

The predicted rollout is saved as a `rollout_prediction.nc` file in the `outputs` directory. Use `scripts.plot_trajectory_video.py` to create a mp4 video of the rollout.