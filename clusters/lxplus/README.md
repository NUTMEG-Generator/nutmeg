# CERN LXPLUS / HTCondor Templates

Sanitized, parameterized templates for running **NUTMEG** on CERN LXPLUS and HTCondor with EOS storage.

| File | Purpose |
| --- | --- |
| `bootstrap_env.sh` | Create a Python 3.12 virtualenv with CUDA PyTorch and install `nutmeg-generator` |
| `convert_gst_htcondor.sub` | HTCondor submit template for GENIE GST or NUISFLAT → NUTMEG v2 HDF5 conversion |
| `run_convert_gst_shard.sh` | Worker wrapper staging outputs on local scratch before copying to EOS |
| `train_m2_htcondor.sub` | HTCondor GPU submit template for multi-channel M2 training |
| `run_train_m2.sh` | Worker wrapper for single- or multi-GPU M2 training with auto-resume |

See [`docs/cluster_guides/lxplus.md`](../../docs/cluster_guides/lxplus.md) for usage examples.
