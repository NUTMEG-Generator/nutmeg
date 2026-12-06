#!/usr/bin/env bash
# Example: convert GENIE GST and NUISANCE flat ROOT files to NUTMEG v2 HDF5 shards.
set -euo pipefail

# --- Example 1: GENIE GST ROOT files (*.gst.root) ---
# nutmeg convert-gst \
#   --input-dir /path/to/genie_gst_root_files \
#   --output-dir ./h5_v2/genie_numu_ar40 \
#   --prefix genie_g18_10a_ar40 \
#   --target-events-per-shard 500000 \
#   --train-fraction 0.80 --val-fraction 0.10 \
#   --workers 4

# --- Example 2: NUISANCE flat ROOT files (NuWro / NEUT / GiBUU / GENIE) ---
# nutmeg convert-nuisflat \
#   --input-dir /path/to/nuisflat_root_files \
#   --output-dir ./h5_v2/nuwro_numu_ar40 \
#   --prefix nuwro_ar40 \
#   --nuisflat-rate auto \
#   --split-mode event \
#   --workers 4

# --- Example 3: Verify v2 HDF5 contract on any converted shard ---
# nutmeg h5-contract ./h5_v2/genie_numu_ar40/train/genie_g18_10a_ar40_train_0000.h5

echo "Uncomment one of the commands above with your local ROOT directory to run."
echo "Run 'nutmeg convert-gst --help' or 'nutmeg convert-nuisflat --help' for all options."
