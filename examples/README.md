# NUTMEG Examples

Self-contained examples tested on both **macOS** and **Linux**:

| Example | What it demonstrates |
| --- | --- |
| [`smoke_synthetic_m2.py`](smoke_synthetic_m2.py) | Offline CPU verification of NUTMEG standalone runtime, cross-section head, Born scattering consistency constraints, and uncertainty shrinkage (~3 s, zero external downloads) |
| [`adapt_to_experiment.py`](adapt_to_experiment.py) | Loading built-in published experimental releases (T2K ND280, MINERvA LE), running regularized experimental adaptation + uncertainty propagation offline, and defining a custom experimental release |
| [`quickstart_sample.py`](quickstart_sample.py) | Loading a pretrained model via `nutmeg.load`, sampling $\nu_\mu\text{--}^{40}\mathrm{Ar}$ events (`nutmeg.sample`), evaluating exact event log-likelihoods (`nutmeg.log_prob`) and total cross sections (`nutmeg.cross_section`), and exporting `.h5` / `.npz` |
| [`read_and_plot_h5.py`](read_and_plot_h5.py) | Reading a NUTMEG v2 HDF5 event shard, auditing four-momentum conservation and nuclear remnant properties, and rendering a 4-panel summary PNG |
| [`convert_generators_to_h5.sh`](convert_generators_to_h5.sh) | Converting GENIE GST and NUISANCE flat ROOT trees (NuWro, NEUT, GiBUU, GENIE) into validated NUTMEG v2 HDF5 shards and verifying their schema contracts |
