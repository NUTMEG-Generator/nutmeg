# T2K ND280 $\nu_\mu$ $\mathrm{CC}0\pi + \ge 1p$ STV on CH (PRD 98, 032003 / 2018)

Official public data release and flux prediction archived for zero-retraining cross-experiment evaluation (`nutmeg/uq/external_ch_experiments.py`).

## Citations & Provenance

- **Cross-section release:** K. Abe *et al.* (T2K Collaboration), *"Characterisation of nuclear effects in muon-neutrino scattering on hydrocarbon with a measurement of final-state kinematics and correlations in charged-current pionless interactions at T2K"*, **Phys. Rev. D 98, 032003 (2018)**, [arXiv:1802.05078](https://arxiv.org/abs/1802.05078).
  - Release page: `https://t2k-experiment.org/results/2018-transverse-cc0pi/`
  - Archive: `https://t2k-experiment.org/wp-content/uploads/cc0piWithProtonsDataRelease_v1p3.tar`
- **Beam flux release:** T2K Neutrino Beam Flux Prediction 2016 (`+250 kA` FHC ND280 $\nu_\mu$), Phys. Rev. D 87, 012001 (2013) & Phys. Rev. D 91, 072010 (2015).
  - Release page: `https://t2k-experiment.org/results/neutrino-beam-flux-prediction-2016/`
  - Archive: `https://t2k-experiment.org/wp-content/uploads/T2Kflux2016.tar`

## Signal Definition & Normalization

- **Target:** FGD1 plastic scintillator ($\mathrm{C}_8\mathrm{H}_8 \equiv \mathrm{CH}$), normalized **per target nucleon** (`13` nucleons per $\mathrm{CH}$ unit: $12$ in $^{12}\mathrm{C}$ + $1$ free proton).
  - For $\nu_\mu\,\mathrm{CC}0\pi$, charge conservation forbids $\nu_\mu + p \to \mu^- + p + \text{(0 mesons)}$, so 100% of signal originates on `nu14_C12`, scaled by `1 / 13` from per-$^{12}\mathrm{C}$-nucleus cross sections (`10^{-38} cm^2 / C12 -> 10^{-38} cm^2 / nucleon`).
- **Topology:** Exactly 1 final-state $\mu^-$ (`PDG = 13`), 0 other final-state leptons, 0 final-state mesons, and $\ge 1$ final-state proton (`PDG = 2212`).
- **Phase-space cuts (Table I of PRD 98, 032003; applied to overall highest-momentum proton):**
  - $p_\mu > 0.25\ \mathrm{GeV}/c$, $\cos\theta_\mu > -0.6$
  - $0.45 < p_p^{\mathrm{lead}} < 1.0\ \mathrm{GeV}/c$, $\cos\theta_p^{\mathrm{lead}} > 0.4$
- **STV observables & units:**
  - $\delta p_T = |\vec{p}_{T,\mu} + \vec{p}_{T,p}|$ (`dptResults{_noreg,}.root`, 8 bins on `[0, 1.1]` GeV/$c$): `cm^2 / nucleon / (GeV/c)`
  - $\delta \alpha_T = \arccos\!\left(-\hat{p}_{T,\mu}\cdot \widehat{\delta p}_T\right)$ (`datResults{_noreg,}.root`, 8 bins on `[0, \pi]` rad): `cm^2 / nucleon / rad`
  - $\delta \phi_T = \arccos\!\left(-\hat{p}_{T,\mu}\cdot \hat{p}_{T,p}\right)$ (`dphitResults{_noreg,}.root`, 8 bins on `[0, \pi]` rad): `cm^2 / nucleon / rad`
- **ROOT scaling convention:** `Result` (`TH1D`) is stored in `cm^2 / nucleon / unit`; `Covariance_Matrix` (`TH2D`) is stored in `(10^{-38} cm^2 / nucleon / unit)^2` (`rel_err <= 8.5e-17` against `1e76 * Correlation_Matrix * outer(Result.errors, Result.errors)`).
- **Variant policy:** Per T2K `README.pdf`, the **unregularized** (`_noreg.root`) distributions are used for all quantitative $\chi^2$, UQ, and dataset-tension calculations (strictly SPD, 8 bins each), while regularized (`dptResults.root`, etc.) are retained for visual cross-checks. The 3 STV observables share the same underlying events and are published with independent $8\times 8$ covariances (no cross-observable blocks).

## Flux Support Accounting (`[0.2, 9.0) GeV` Model Support)

From `t2kflux_2016_plus250kA.root` (`enu_nd280_numu`, raw units $\nu_\mu / \mathrm{cm}^2 / 10^{21}\,\mathrm{POT} / 50\,\mathrm{MeV}$; integrated bin flux $\Phi_b = v_b \cdot \Delta E_b / 0.05$):

- Full `[0.0, 30.0] GeV` integral: $\Phi_{\mathrm{tot}} = 1.917945 \times 10^{13}\ \mathrm{cm}^{-2} / 10^{21}\,\mathrm{POT}$ ($\langle E_\nu \rangle = 0.8523\ \mathrm{GeV}$)
- `< 0.2 GeV`: **2.335%** (4 bins; strictly below the $E_\nu \gtrsim 0.373\ \mathrm{GeV}$ STV kinematic threshold, so 0% signal numerator while remaining in $\Phi_{\mathrm{tot}}$ denominator)
- `[0.2, 9.0) GeV`: **97.502%** (176 bins; $\langle E_\nu \rangle = 0.850\ \mathrm{GeV}$)
- `>= 9.0 GeV`: **0.164%** (40 bins; excluded per the `9–10 GeV` model ceiling)

See [manifest.json](manifest.json) for SHA256 hashes, bin edges, SPD eigenvalues, and published generator reference $\chi^2$ values.
