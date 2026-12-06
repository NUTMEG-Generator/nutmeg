# Data release

First double-differential cross-section measurements in proton multiplicity and kinematics for mesonless nu_mu charged-current interactions on argon using the MicroBooNE detector.

```
data_release/
|-- DataRelease.root
|-- README.md
|-- scripts/
    |-- chi2_example.C
    |-- chi2_example.py
```

## Contents of `DataRelease.root`

All objects are stored against the same 183 global bins, defined in Appendix A of the paper. The measurement is organized in 11 blocks, each one a double-differential distribution, subdivided into 44 slices.

| Object | Type | Description |
| --- | --- | --- |
| `Hist_Data` | TH1D | Extracted cross sections, with the total uncertainty as bin errors |
| `Hist_MicroBooNE_Tune` | TH1D | GENIE MicroBooNE tune prediction |
| `Hist_*` | TH1D | Generator predictions, one per configuration |
| `Cov_Total` | TH2D | Total covariance matrix |
| `Cov_Stats_BNB` | TH2D | BNB data statistical covariance |
| `Cov_Stats_MC`, `Cov_Stats_EXT` | TH2D | MC and beam-off statistical covariance |
| `Cov_Flux`, `Cov_Xsec`, `Cov_Reint`, `Cov_DetVar`, `Cov_POT`, `Cov_NTargets` | TH2D | Systematic covariance by source |
| `Cov_Xsec_*`, `Cov_DetVar_*` | TH2D | Cross-section and detector variation breakdown |
| `Unfolding_Matrix` | TH2D | Unfolding matrix `U` |
| `Additional_Smearing_Matrix` | TH2D | Additional smearing matrix `A_C` |
| `Hist_Unit_Transform` | TH1D | Bin-width factors for the cross sections |
| `Matr_Unit_Transform` | TH2D | Bin-width factors for the covariance matrices |
| `Combination_Matrix` | TH2D | Reduced combination matrix `Omega^T Omega` |
| `Projection_Matrix` | TH2D | Range projection matrix `P` |
| `Bin_Block_Index` | TH1D | Block number (1-11) of each global bin |
| `Bin_Slice_Index` | TH1D | Slice number (1-44) of each global bin |
| `Bin_GoF_Mask` | TH1D | Bins entering the per-slice and per-block chi2 |

The released cross sections are flux-integrated total cross sections, **not** divided by bin widths, in units of `1e-38 cm^2` per argon nucleus. To obtain differential cross sections, multiply `Hist_Data` bin by bin by `Hist_Unit_Transform`, and the covariance matrices element by element by `Matr_Unit_Transform`.

Six global bins (92, 108, 117, 152, 173 and 180) are placeholders that collect the events with no k-th proton. They carry the event sharing between blocks and so enter the global chi2, but they are excluded from the per-slice and per-block chi2 values quoted in the paper. `Bin_GoF_Mask` is zero for exactly these bins.

The predictions stored in `Hist_*` have already been multiplied by the additional smearing matrix `A_C`, so they can be compared directly with `Hist_Data`. Any new model prediction must be multiplied by `Additional_Smearing_Matrix` before computing a goodness-of-fit metric, as described in Sec. IV B of the paper.

## Scripts

Both scripts read the release and print the per-block and global chi2 for every prediction in the file. They perform no plotting.

```
cd scripts
python3 chi2_example.py ../DataRelease.root [--slices]
root -l -b -q 'chi2_example.C("../DataRelease.root")'      # add , true for slices
```

The Python script needs `numpy` and either `uproot` or `PyROOT`; the C++ macro needs ROOT only. The optional per-slice flag adds a second table with the chi2 of each of the 44 slices. The expected output begins with

```
183 bins, 11 blocks, 17 generator predictions
Combination matrix: rank 145, 38 null directions

chi2 per block and global chi2

Prediction                        B1      B2   ...     B11    Global
ndof                              27      20   ...       2       145
GENIE uB Tune                 121.30   80.20   ...    0.03     569.9
NuWro v25.11.1                 80.82   58.35   ...    2.61     678.7
...
```

Per-slice and per-block chi2 are the standard `r^T C^-1 r` using the corresponding sub-matrix of `Cov_Total`. The global value is the range-projected chi2 discussed on Appendix E: the residual and the covariance are taken back to reconstructed space with the inverse of `Unfolding_Matrix` and projected onto the range of `Combination_Matrix`, whose 38 null directions are the exact linear constraints imposed by the event sharing between blocks. This leaves 145 degrees of freedom out of the 183 bins.

`Projection_Matrix` is provided for convenience and equals `V_r V_r^T`, where `V_r` holds the 145 eigenvectors of `Combination_Matrix` with non-zero eigenvalue that the scripts build.
