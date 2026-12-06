#!/usr/bin/env python3
"""
Compute chi2 values between the extracted cross sections and the generator
predictions shipped with this data release.

Usage:
    python3 chi2_example.py [path/to/DataRelease.root] [--slices]

Requires numpy and a way of reading ROOT files: either uproot or PyROOT.
No plotting is performed.
"""

import sys
import numpy as np

N_BLOCKS = 11

# Eigenvalue threshold, relative to the largest eigenvalue, used to separate
# the range of the combination matrix from its null space
EIGEN_THRESHOLD = 1e-9

# Everything that lives under a Hist_ name but is not a prediction
NOT_A_PREDICTION = ("Hist_Data", "Hist_Unit_Transform")


# ---------------------------------------------------------------------------- #
#                                  Reading                                     #
# ---------------------------------------------------------------------------- #

class Reader:
    """Minimal reader for the histograms in the release, uproot or PyROOT."""

    def __init__(self, path):
        self.path = path
        try:
            import uproot
            self.backend = "uproot"
            self.file = uproot.open(path)
            self.names = [k.split(";")[0] for k in self.file.keys()]
        except ImportError:
            import ROOT
            self.backend = "pyroot"
            self.file = ROOT.TFile.Open(path)
            if not self.file or self.file.IsZombie():
                raise IOError("Could not open {}".format(path))
            self.names = [k.GetName() for k in self.file.GetListOfKeys()]

    def title(self, name):
        if self.backend == "uproot":
            return self.file[name].title
        return self.file.Get(name).GetTitle()

    def hist(self, name):
        if self.backend == "uproot":
            return np.asarray(self.file[name].values(), dtype=float)
        h = self.file.Get(name)
        return np.array([h.GetBinContent(i + 1) for i in range(h.GetNbinsX())])

    def matrix(self, name):
        if self.backend == "uproot":
            return np.asarray(self.file[name].values(), dtype=float)
        h = self.file.Get(name)
        nx, ny = h.GetNbinsX(), h.GetNbinsY()
        return np.array([[h.GetBinContent(i + 1, j + 1) for j in range(ny)]
                         for i in range(nx)])

    def predictions(self):
        """Names of the prediction histograms, in the order they were written."""
        return [n for n in self.names
                if n.startswith("Hist_") and n not in NOT_A_PREDICTION]


# ---------------------------------------------------------------------------- #
#                                    chi2                                      #
# ---------------------------------------------------------------------------- #

def chi2(residual, covariance):
    """Standard chi2 for a full-rank covariance matrix."""
    return float(residual @ np.linalg.solve(covariance, residual))


def range_projection(combination_matrix):
    """Eigenvectors spanning the range of the combination matrix Omega^T Omega.

    The null space of the combination matrix holds the exact linear constraints
    imposed by the event sharing between blocks, along which the measurement
    carries no independent statistical information.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(combination_matrix)
    keep = eigenvalues > eigenvalues[-1] * EIGEN_THRESHOLD
    return eigenvectors[:, keep]


def global_chi2(residual, covariance, unfolding_inverse, range_vectors):
    """Range-projected chi2, Appendix E of the paper.

    The residual and the covariance are taken back to reconstructed space with
    the inverse of the unfolding matrix, projected onto the range of the
    combination matrix, and then compared with a standard chi2. The reduced
    system is full-rank, so the result is invariant under unfolding.
    """
    reduced_residual = range_vectors.T @ (unfolding_inverse @ residual)
    reduced_covariance = range_vectors.T @ (
        unfolding_inverse @ covariance @ unfolding_inverse.T) @ range_vectors
    return chi2(reduced_residual, reduced_covariance)


# ---------------------------------------------------------------------------- #
#                                   Output                                     #
# ---------------------------------------------------------------------------- #

def print_table(header, rows, widths):
    line = "-" * (sum(widths) + len(widths) - 1)
    print(line)
    print(" ".join("{:{}{}}".format(h, ">" if i else "<", w)
                   for i, (h, w) in enumerate(zip(header, widths))))
    print(line)
    for row in rows:
        print(" ".join("{:{}{}}".format(c, ">" if i else "<", w)
                       for i, (c, w) in enumerate(zip(row, widths))))
    print(line)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    flags = [a for a in sys.argv[1:] if a.startswith("-")]
    path = args[0] if args else "../DataRelease.root"
    show_slices = "--slices" in flags

    reader = Reader(path)

    data = reader.hist("Hist_Data")
    covariance = reader.matrix("Cov_Total")
    unfolding = reader.matrix("Unfolding_Matrix")
    combination = reader.matrix("Combination_Matrix")
    block_index = reader.hist("Bin_Block_Index").astype(int)
    slice_index = reader.hist("Bin_Slice_Index").astype(int)
    gof_mask = reader.hist("Bin_GoF_Mask").astype(bool)

    predictions = [(reader.title(n), reader.hist(n)) for n in reader.predictions()]

    unfolding_inverse = np.linalg.inv(unfolding)
    range_vectors = range_projection(combination)
    n_global = range_vectors.shape[1]

    print("")
    print("MicroBooNE proton multiplicity and kinematics cross sections")
    print("Reading {} with {}".format(path, reader.backend))
    print("{} bins, {} blocks, {} generator predictions".format(
        len(data), N_BLOCKS, len(predictions)))
    print("Combination matrix: rank {}, {} null directions".format(
        n_global, len(data) - n_global))

    # Bins entering each block, skipping the placeholder bins for events with
    # no k-th proton
    block_bins = [np.flatnonzero((block_index == b + 1) & gof_mask)
                  for b in range(N_BLOCKS)]

    # ------------------------------- per block ------------------------------ #
    header = ["Prediction"] + ["B{}".format(b + 1) for b in range(N_BLOCKS)] + ["Global"]
    widths = [28] + [7] * N_BLOCKS + [9]

    rows = [["ndof"] + [str(len(b)) for b in block_bins] + [str(n_global)]]
    for title, prediction in predictions:
        residual = data - prediction
        row = [title]
        for bins in block_bins:
            row.append("{:.2f}".format(chi2(residual[bins],
                                            covariance[np.ix_(bins, bins)])))
        row.append("{:.1f}".format(global_chi2(residual, covariance,
                                               unfolding_inverse, range_vectors)))
        rows.append(row)

    print("\nchi2 per block and global chi2\n")
    print_table(header, rows, widths)

    # ------------------------------- per slice ------------------------------ #
    if show_slices:
        print("\nchi2 per slice\n")
        slices = [s for s in np.unique(slice_index)
                  if gof_mask[slice_index == s].any()]
        header = ["Prediction"] + ["S{}".format(s) for s in slices]
        widths = [28] + [7] * len(slices)
        slice_bins = [np.flatnonzero((slice_index == s) & gof_mask) for s in slices]
        rows = [["ndof"] + [str(len(b)) for b in slice_bins]]
        for title, prediction in predictions:
            residual = data - prediction
            rows.append([title] + ["{:.2f}".format(
                chi2(residual[b], covariance[np.ix_(b, b)])) for b in slice_bins])
        # Split into chunks so the table stays readable in a terminal
        chunk = 11
        for start in range(0, len(slices), chunk):
            columns = [0] + list(range(start + 1, min(start + chunk, len(slices)) + 1))
            print_table([header[c] for c in columns],
                        [[row[c] for c in columns] for row in rows],
                        [widths[c] for c in columns])
            print("")

    print("")


if __name__ == "__main__":
    main()
