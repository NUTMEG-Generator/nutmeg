# Inclusive electron-scattering data from arXiv:2009.07228

This directory is a reproducible extraction of the experimental points used in
[arXiv:2009.07228](https://arxiv.org/abs/2009.07228), including the associated
uncertainties available from the authoritative archives.

## Products

- `points.csv`: 3,149 normalized points in 25 fixed-energy/fixed-angle spectra.
- `series_summary.csv`: one row per spectrum, with point counts and energy-transfer ranges.
- `manifest.json`: counts, raw-source SHA-256 checksums, and normalization notes.
- `qa_spectra.pdf`: five-page visual QA atlas, one page per target.
- `raw/`: the exact source rows used by the extractor.
- `scripts/experimental_data/extract_2009_07228.py`: deterministic normalization code.

Run the extraction from the repository root with:

```bash
uv run python scripts/experimental_data/extract_2009_07228.py
uv run python scripts/experimental_data/plot_2009_07228_qa.py
```

Cross sections are normalized to `nb/sr/GeV`. The SLAC/HEPData values are
published in `pb/sr/GeV` and divided by 1,000. No other cross-section scaling is
applied.

`points.csv` includes the complete authoritative source spectrum for each
setting named by the paper. Some 6.999 and 9.993 GeV SLAC rows extend beyond the
paper's displayed `0.1 <= omega <= 1.8 GeV` range. The
`in_paper_plot_window` field identifies the rows displayed by the plotted
window while retaining the extra valid archive points for future comparisons.

## Uncertainty contract

The archives do not use one common error definition, so the extraction does not
collapse them into a misleading universal error column:

- The older QES C and Fe files label their error as random; it is stored in
  `uncertainty_stat_nb_per_sr_GeV`.
- The E12-14-012 C and Ar files provide statistical and total errors. The
  point-to-point systematic component is derived as
  `sqrt(total^2 - statistical^2)` and all three are retained.
- The Hall C proton/deuteron archive states that its error combines statistical
  and systematic uncertainty; it is stored in `uncertainty_total_nb_per_sr_GeV`.
- The CJ-JAM E00-116 rows provide statistical and point-to-point systematic
  percentages, plus a separate 1.75% normalization uncertainty. Absolute
  components and the normalization fraction are retained separately.
- HEPData record 4669 publishes one `+/-` value without a component label. It
  is preserved in `uncertainty_archive_nb_per_sr_GeV` rather than guessed to be
  statistical or total.

### Covariance availability

None of the tabular releases used here publishes a full bin-by-bin covariance
matrix. One source nevertheless carries explicit correlated information:
E00-116 reports a 1.75% normalization uncertainty in addition to separate
statistical and point-to-point systematic errors. For one spectrum with central
values `sigma_i`, its released normalization component can therefore be
represented as the rank-one matrix

```text
C_norm[i,j] = (0.0175 sigma_i) (0.0175 sigma_j).
```

Whether that nuisance is shared across different target or spectrometer
settings is not specified by the CSV release, so cross-spectrum correlations
must not be asserted without an additional source.

The E12-14-012 publication lists systematic sources (beam, target, optics,
acceptance, model, and radiative/Coulomb corrections), but neither the paper nor
the QES tables provide their bin-to-bin correlation coefficients. Those source
budgets can motivate a separately labeled nuisance model; they are not an
experimental covariance matrix. Likewise, the general QES notes sometimes
quote overall systematic percentages for older measurements while the selected
tables retain only random errors. The Hall C archive gives one combined error,
and HEPData record 4669 gives one untyped error, with no correlation resource.

Consequently, two covariance products should remain distinct downstream:

1. `released`: diagonal released point errors plus the E00-116 rank-one
   normalization component.
2. `modeled`: optional experiment-inspired correlated nuisances, clearly marked
   as assumptions rather than published covariance information.

## Source provenance and corrections

- C, Fe, and E12-14-012 C/Ar: [Virginia QES archive](https://discovery.phys.virginia.edu/research/groups/qes-archive/data/index.html).
- 2.445 and 3.245 GeV proton/deuteron: [Jefferson Lab Hall C archive](https://hallcweb.jlab.org/resdata/database/).
- 5.5 GeV proton/deuteron: [JeffersonLab/CJ-JAM database](https://github.com/JeffersonLab/CJ-JAM-database), experiment E00-116.
- 4.499, 6.999, and 9.993 GeV proton/deuteron: [HEPData record 4669](https://www.hepdata.net/record/4669), DOI `10.17182/hepdata.4669` (CC0).

Two discrepancies in the paper source are explicitly corrected:

1. The Fe-56, 0.560 GeV, 60 degree spectrum is identified by its archive rows as
   `Meziani:1984is`; the paper caption groups it under the Barreau reference.
2. The Part 2 TeX caption says 6.699 GeV, but the rendered figure says 6.999 GeV
   and HEPData gives a rounded 7.0 GeV qualifier. The normalized energy is
   therefore 6.999 GeV, while the archive qualifier remains separately stored.

Derived `Q2`, `W2`, and Bjorken `x` use the electron kinematics and proton mass
where an archive does not publish them. Hall C's published values are retained
verbatim. These derived columns are conveniences; the measured quantities are
the energy, angle, energy transfer/corresponding outgoing energy, cross section,
and source-defined uncertainties.
