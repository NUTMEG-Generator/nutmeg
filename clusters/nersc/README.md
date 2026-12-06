# NERSC Perlmutter (Slurm) Templates

Sanitized, parameterized Slurm templates for running **NUTMEG** on **NERSC Perlmutter** (CPU shard building, multi-node A100 DDP training, GPU physics validation, and TensorBoard monitoring).

| File | Purpose |
| --- | --- |
| `build_m2_shards.slurm` | CPU Slurm job to build multi-channel M2 training shards and `worlds.json` |
| `train_m2_multinode.slurm` | Multi-node 8×A100-80GB DDP training with `M2_FAST_TIER=exact` and auto-resume |
| `validate_m2.slurm` | GPU Slurm job running high-statistics physics validation (`master_plots.pdf` + CSV sidecars) |
| `start_tensorboard.sh` | Launch TensorBoard on a login node for SSH port forwarding |
| `watch_training_log.sh` | Tail training progress and latest step/loss metrics |

Always supply your own Slurm allocation with `sbatch --account=<your_gpu_account> ...`. See [`docs/cluster_guides/nersc.md`](../../docs/cluster_guides/nersc.md) for setup details.
