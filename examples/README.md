# NUTMEG Examples

Self-contained examples tested on both **macOS** and **Linux**:

| Example | What it demonstrates |
| --- | --- |
| [`smoke_synthetic_m2.py`](smoke_synthetic_m2.py) | Offline CPU verification of NUTMEG standalone runtime, `RateHeadM2`, Born theory constraints, and $\mathrm{T1} \times \mathrm{T2}$ UQ (~3s, zero external data) |
| [`quickstart_sample.py`](quickstart_sample.py) | Downloading a pretrained model from [huggingface.co/NUTMEG-Generator](https://huggingface.co/NUTMEG-Generator), sampling $\nu_\mu\text{--}^{40}\mathrm{Ar}$ events, verifying exact four-momentum conservation, and computing observables |
| [`convert_generators_to_h5.sh`](convert_generators_to_h5.sh) | Converting GENIE GST and NUISANCE flat ROOT trees (NuWro, NEUT, GiBUU, GENIE) into NUTMEG v2 HDF5 shards and verifying their schema contracts |
