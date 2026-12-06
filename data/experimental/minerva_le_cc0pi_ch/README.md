# MINERvA LE $\nu_\mu$ $\mathrm{CC}0\pi + \ge 1p$ STV on CH (PRL 121, 022504 / PRD 101, 092001)

Official public data releases and Low-Energy (LE) NuMI FHC $\nu_\mu$ flux prediction archived for zero-retraining cross-experiment evaluation (`nutmeg/uq/external_ch_experiments.py`).

## Citations & Provenance

- **Primary STV measurement:** X.-G. Lu *et al.* (MINERvA Collaboration), *"Measurement of Final-State Correlations in Neutrino Muon-Proton Mesonless Production on Hydrocarbon at $\langle E_\nu \rangle = 3\ \mathrm{GeV}$"*, **Phys. Rev. Lett. 121, 022504 (2018)**, [arXiv:1805.05486](https://arxiv.org/abs/1805.05486) (INSPIRE `1669571`).
  - Original supplemental tables: `PRL121_022504_SupplementalMaterial2.txt` (`https://journals.aps.org/prl/supplemental/10.1103/PhysRevLett.121.022504/SupplementalMaterial2.txt`).
- **Official updated release (default):** T. Cai *et al.* (MINERvA Collaboration), *"Nucleon binding energy and transverse momentum imbalance in neutrino-nucleus reactions"*, **Phys. Rev. D 101, 092001 (2020)**, [arXiv:1910.08658](https://arxiv.org/abs/1910.08658).
  - Updated ROOT release: `PRD101_092001_MINERvA_DataRelease_Updated.root` (`https://journals.aps.org/prd/supplemental/10.1103/PhysRevD.101.092001/MINERvA_DataRelease_Updated.root`), correcting the GENIE elastic FSI unfolding bug in `MnvGENIE-v1 -> MnvGENIE-v1.0.1` and adding $\delta p_{Tx}$ & $\delta p_{Ty}$ alongside updated $\delta p_T$, $\delta \alpha_T$, $\delta \phi_T$, and $p_n$.
- **NuMI LE FHC $\nu_\mu$ flux:** L. Aliaga *et al.* (MINERvA Collaboration), *"Neutrino Flux Predictions for the NuMI Beam"*, **Phys. Rev. D 94, 092005 (2016)**, [arXiv:1607.00704](https://arxiv.org/abs/1607.00704).
  - Ancillary files: `numuFHC_PRD94_092005.txt`, `read_flux_PRD94_092005.py`.

## Signal Definition & Normalization

- **Target:** MINERvA polystyrene scintillator ($\mathrm{CH}$), normalized **per target nucleon** (`1 / 13` on `nu14_C12`; `nu14_p` contributes exact zero to $\mathrm{CC}0\pi$ by charge conservation).
- **Topology:** Exactly 1 final-state $\mu^-$ (`PDG = 13`), 0 other final-state leptons, 0 final-state mesons, and $\ge 1$ final-state proton (`PDG = 2212`) inside the proton phase-space window.
- **Phase-space cuts (PRL 121 Eqs. 10–11; PRD 101 Eqs. 20–21; NUISANCE `isCC0piNp_MINERvA_STV`):**
  - $1.5 < p_\mu < 10.0\ \mathrm{GeV}/c$, $\theta_\mu < 20^\circ$
  - $0.45 < p_p < 1.2\ \mathrm{GeV}/c$, $\theta_p < 70^\circ$
  - **Multi-proton rule:** Select the **highest-momentum proton passing the proton phase-space window** (`NUISANCE MINERvAUtils::GetProtonInRange`).
- **Observables & active bins (`PRD101_092001_MINERvA_DataRelease_Updated.root`, dummy zero-error padding bins stripped):**
  - `dpt` ($\delta p_T$, **24 bins**, `[0, 2.0]` GeV/$c$): `cm^2 / (GeV/c) / nucleon`
  - `dalphat` ($\delta \alpha_T$, **12 bins**, `[0, 180]` deg): `cm^2 / deg / nucleon`
  - `dphit` ($\delta \phi_T$, **23 bins**, `[0, 180]` deg): `cm^2 / deg / nucleon`
  - `pn` ($p_n$ initial neutron momentum, **24 bins**, `[0, 2.0]` GeV/$c$, $^{12}\mathrm{C}$ excitation energy $b = 27.13\ \mathrm{MeV}$): `cm^2 / (GeV/c) / nucleon`
  - `dpTx` ($\delta p_{Tx} = (\hat{p}_\nu \times \hat{p}_{T,\mu})\cdot\delta\vec{p}_T$, **32 bins**, `[-2.0, 2.0]` GeV/$c$)
  - `dpTy` ($\delta p_{Ty} = -\hat{p}_{T,\mu}\cdot\delta\vec{p}_T$, **33 bins**, `[-2.0, 2.0]` GeV/$c$)
- **Units & SPD:** All ROOT values are in `cm^2 / unit / nucleon` and covariance matrices in `(cm^2 / unit / nucleon)^2`; multiplying values by `1e38` and covariances by `1e76` places them in canonical `10^{-38} cm^2 / unit / nucleon` units with exact diagonal match (`< 1e-15`) and strictly SPD correlation matrices (`min_eig_corr >= 5.71e-3`).

## Flux Support Accounting (`[0.2, 9.0) GeV` Model Ceiling)

From `numuFHC_PRD94_092005.txt` (`200` bins of width `0.5 GeV` on `[0, 100] GeV`, raw units $\nu_\mu/\mathrm{m}^2/\mathrm{POT} \to \times 10^{-4}$ for `/cm^2/POT`):

- Full `[0.0, 100.0] GeV` integral: $\Phi_{\mathrm{tot}} = 2.858870 \times 10^{-8}\ \mathrm{cm}^{-2}/\mathrm{POT}$ (paper quotes $2.88 \times 10^{-8}\ \mathrm{cm}^{-2}/\mathrm{POT}$; $\langle E_\nu \rangle_{\mathrm{full}} = 4.373\ \mathrm{GeV}$)
- `< 0.2 GeV` (uniform sub-slice of `[0, 0.5]` bin): **0.360%** (`[0.0, 0.5)` total is `0.900%`; exact 0% signal numerator since $p_\mu > 1.5\ \mathrm{GeV}/c$ implies $E_\nu > 1.61\ \mathrm{GeV}$)
- `[0.2, 9.0) GeV`: **91.368%** (`[0.5, 9.0)` is `90.828%`; $\langle E_\nu \rangle_{[0.2, 9.0)} = 3.250\ \mathrm{GeV}$)
- `>= 9.0 GeV`: **8.272%** (`[9.0, 10.0)` is `1.242%`; strictly excluded per the `9–10 GeV` model ceiling; note $p_\mu < 10\ \mathrm{GeV}/c$ and $p_p < 1.2\ \mathrm{GeV}/c$ strongly suppress $\mathrm{CC}0\pi$ above $\sim 10.5\ \mathrm{GeV}$).

See [manifest.json](manifest.json) for SHA256 hashes, bin edges, SPD eigenvalues, and published generator reference $\chi^2$ values.
