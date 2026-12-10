(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";

  var COLORS = {
    cobalt: "#235789",
    teal: "#2a8c82",
    tealText: "#1c6e66",
    crimson: "#b94151",
    ochre: "#b8741e",
    ink: "#191b16",
    muted: "#46493d",
    grid: "#dcd7c7",
    axis: "#8c8675",
    bandBg: "rgba(42, 140, 130, 0.13)",
    bandLine: "#1c6e66",
    paper: "#fffcf2"
  };

  function el(tag, attrs, text) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        node.setAttribute(k, String(attrs[k]));
      });
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  /* ---------------------------------------------------------------------
     1. Interactive Filterable 8-Figure Publication Gallery
     --------------------------------------------------------------------- */
  function initGalleryFilter() {
    var filterBar = document.getElementById("gallery-filter");
    var grid = document.getElementById("benchmark-grid");
    var counter = document.getElementById("gallery-count");
    if (!filterBar || !grid) return;

    var buttons = Array.from(filterBar.querySelectorAll("button[data-filter]"));
    var items = Array.from(grid.querySelectorAll(".benchmark-item"));
    var total = items.length;

    function applyFilter(category) {
      var visible = 0;
      items.forEach(function (item) {
        var match = category === "all" || item.getAttribute("data-category") === category;
        item.hidden = !match;
        if (match) visible += 1;
      });

      buttons.forEach(function (btn) {
        var active = btn.getAttribute("data-filter") === category;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      });

      if (counter) {
        counter.textContent = "Showing " + visible + " of " + total + " figures";
      }
    }

    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyFilter(btn.getAttribute("data-filter") || "all");
      });
    });

    applyFilter("all");
  }

  /* ---------------------------------------------------------------------
     2. Verified Datasets for Interactive Benchmark Charts
     --------------------------------------------------------------------- */
  var KS_MODELS = [
    {
      name: "GENIE G18_10a (hA)",
      shortName: "GENIE G18_10a (hA)",
      dpt: 0.0110,
      dptN: 19375,
      ppi: 0.0052,
      ppiN: 67871
    },
    {
      name: "GENIE G18_10b (hN)",
      shortName: "GENIE G18_10b (hN)",
      dpt: 0.0123,
      dptN: 23433,
      ppi: 0.0123,
      ppiN: 76296
    },
    {
      name: "GENIE G18_10c (INCL++)",
      shortName: "GENIE G18_10c (INCL++)",
      dpt: 0.0117,
      dptN: 30120,
      ppi: 0.0076,
      ppiN: 74229
    },
    {
      name: "GENIE CRPA21",
      shortName: "GENIE CRPA21",
      dpt: 0.0052,
      dptN: 22158,
      ppi: 0.0080,
      ppiN: 65391
    },
    {
      name: "NEUT 5.8 default",
      shortName: "NEUT 5.8 default",
      dpt: 0.0108,
      dptN: 19631,
      ppi: 0.0077,
      ppiN: 69880
    },
    {
      name: "NEUT 5.8 DCC",
      shortName: "NEUT 5.8 DCC",
      dpt: 0.0090,
      dptN: 22322,
      ppi: 0.0055,
      ppiN: 69251
    },
    {
      name: "NuWro 25.3 default",
      shortName: "NuWro 25.3 default",
      dpt: 0.0141,
      dptN: 26198,
      ppi: 0.0078,
      ppiN: 63267
    },
    {
      name: "NuWro 19.02 LFG+RPA",
      shortName: "NuWro 19.02 LFG+RPA",
      dpt: 0.0054,
      dptN: 24261,
      ppi: 0.0032,
      ppiN: 60888
    }
  ];

  var VIEW_CONFIGS = {
    oscillation: {
      subOptions: [
        { id: "dune8", label: "DUNE-like 8-truth (Figure 7)" },
        { id: "toys100", label: "100-toy Mode A replay" }
      ],
      defaultSub: "dune8",
      getDataset: function (sub) {
        if (sub === "toys100") {
          return {
            title: "100-toy Mode A CPU bundle-replay coverage across DUNE-like (1300 km) and T2K-like (295 km) baselines",
            orientation: "auto",
            yLabel: "Frequentist 2D contour coverage (%)",
            shortYLabel: "2D contour coverage (%)",
            yMax: 105,
            yTicks: [0, 20, 40, 60, 80, 100],
            formatVal: function (v) { return v.toFixed(1) + "%"; },
            series: [
              { key: "c68", label: "2D 68% CL coverage (target 68.3%)", color: COLORS.teal },
              { key: "c90", label: "2D 90% CL coverage (target 90.0%)", color: COLORS.cobalt }
            ],
            refLines: [
              { value: 68.3, label: "68.3% target", color: COLORS.tealText, textColor: COLORS.tealText },
              { value: 90.0, label: "90.0% target", color: COLORS.cobalt, textColor: COLORS.cobalt }
            ],
            groups: [
              {
                label: "DUNE-like data-only (8-truth ref)",
                shortLabel: "Data-only ref",
                c68: 8.4,
                c90: 22.9,
                colors: { c68: COLORS.crimson, c90: "#8f2c3a" },
                detail: "Near-detector data-only fits under-cover severely (8.4% at 68% CL, 22.9% at 90% CL) when the true nuclear model differs from the generator."
              },
              {
                label: "DUNE-like 1300 km (100-toy replay)",
                shortLabel: "DUNE 1300 km (100-toy)",
                c68: 65.8,
                c90: 89.2,
                detail: "100 toys x 6 worlds in Mode A CPU bundle replay (parameterized E\u03bd^rec migration banks) achieve 65.8% / 89.2% coverage with 6.0\u00d7 lower \u0394m\u00b2\u2083\u2082 bias and 25.3\u00d7 better Winkler90 score (0.0251 vs 0.6350 T2-only). Distinct from Figure 7's 70.1% / 92.0% (8 held-out truth models, exact 2D profile likelihood)."
              },
              {
                label: "T2K-like 295 km (100-toy replay)",
                shortLabel: "T2K 295 km (100-toy)",
                c68: 71.7,
                c90: 93.2,
                detail: "100 toys x 6 worlds in Mode A CPU bundle replay on CH / \u00b9\u2076O achieve 71.7% / 93.2% frequentist coverage with 15.4\u00d7 better Winkler90 score (0.0458 vs 0.7062 T2-only)."
              }
            ],
            defaultReadout: {
              label: "100-toy Mode A CPU bundle replay (DUNE & T2K)",
              value: "DUNE 65.8% / 89.2% | T2K 71.7% / 93.2%",
              detail: "Evaluated across 100 toys x 6 worlds with parameterized E\u03bd^rec migration banks (distinct from Figure 7's 8-truth exact 2D profile likelihood at 70.1% / 92.0%)."
            },
            facts: [
              { term: "Replay protocol", value: "100 toys x 6 worlds, Mode A CPU bundle replay (parameterized E\u03bd^rec migration banks)" },
              { term: "DUNE \u0394m\u00b2\u2083\u2082 bias", value: "6.0\u00d7 lower (0.0154 vs 0.0922 \u00d7 10\u207b\u00b3 eV\u00b2)" },
              { term: "DUNE Winkler90 score", value: "25.3\u00d7 better (0.0251 vs 0.6350 T2-only)" },
              { term: "T2K Winkler90 score", value: "15.4\u00d7 better (0.0458 vs 0.7062 T2-only)" }
            ]
          };
        }

        return {
          title: "DUNE-like 2D profile-likelihood contour coverage (L = 1300 km, 8 held-out truth models, Figure 7)",
          orientation: "auto",
          yLabel: "Frequentist 2D contour coverage (%)",
          shortYLabel: "2D contour coverage (%)",
          yMax: 105,
          yTicks: [0, 20, 40, 60, 80, 100],
          formatVal: function (v) { return v.toFixed(1) + "%"; },
          series: [
            { key: "c68", label: "2D 68% CL coverage (target 68.3%)", color: COLORS.teal },
            { key: "c90", label: "2D 90% CL coverage (target 90.0%)", color: COLORS.cobalt }
          ],
          refLines: [
            { value: 68.3, label: "68.3% target", color: COLORS.tealText, textColor: COLORS.tealText },
            { value: 90.0, label: "90.0% target", color: COLORS.cobalt, textColor: COLORS.cobalt }
          ],
          groups: [
            {
              label: "Unadapted prior",
              shortLabel: "Unadapted prior",
              c68: 20.0,
              c90: 45.5,
              detail: "Without experimental adaptation or full model-discrepancy calibration, prior contours reach only 20.0% (68% CL) and 45.5% (90% CL) coverage."
            },
            {
              label: "Near-detector data-only fit",
              shortLabel: "Data-only ND fit",
              c68: 8.4,
              c90: 22.9,
              colors: { c68: COLORS.crimson, c90: "#8f2c3a" },
              detail: "Overconfident data-only near-detector fits collapse to 8.4% / 22.9% coverage under nuclear-model mismatch, missing NuWro LFG (\u0394\u03c7\u00b2 = 11.80) and NEUT 5.8 (9.35)."
            },
            {
              label: "NUTMEG combined (T1 + T2)",
              shortLabel: "NUTMEG (T1+T2)",
              c68: 70.1,
              c90: 92.0,
              detail: "NUTMEG combined experimental and nuclear uncertainty restores calibrated 70.1% (68% CL) and 92.0% (90% CL) coverage across all 8 held-out truth models in Figure 7's exact 2D profile-likelihood evaluation."
            }
          ],
          defaultReadout: {
            label: "NUTMEG combined uncertainty (T1 + T2)",
            value: "70.1% (68% CL) / 92.0% (90% CL)",
            detail: "Exact 2D profile likelihood across 8 held-out truth models (Figure 7). Hover, tap, or focus any bar to compare against nominal 68.3% and 90.0% targets."
          },
          facts: [
            { term: "NuWro LFG true contour", value: "Data-only \u0394\u03c7\u00b2 = 11.80 (miss) \u2192 NUTMEG 0.40 (covered)" },
            { term: "NEUT 5.8 true contour", value: "Data-only \u0394\u03c7\u00b2 = 9.35 (miss) \u2192 NUTMEG 0.19 (covered)" },
            { term: "Evaluation protocol", value: "Exact 2D profile likelihood across 8 held-out truth models (Figure 7)" }
          ]
        };
      }
    },

    theory: {
      subOptions: [
        { id: "symmetries", label: "Symmetry |z| (\u03c3)" },
        { id: "transfer", label: "Blind transfer \u03c7\u00b2/ndf" }
      ],
      defaultSub: "symmetries",
      getDataset: function (sub) {
        if (sub === "transfer") {
          return {
            title: "Blind holdout and cross-energy transfer \u03c7\u00b2/ndf with weak-scattering constraints (lower is better)",
            orientation: "auto",
            yLabel: "Blind holdout \u03c7\u00b2 / ndf",
            shortYLabel: "Blind holdout \u03c7\u00b2 / ndf",
            yMax: 4.6,
            yTicks: [0, 1, 2, 3, 4],
            formatVal: function (v) { return v.toFixed(2); },
            series: [
              { key: "unconstrained", label: "Unconstrained adaptation", color: COLORS.crimson },
              { key: "guided", label: "Theory-guided adaptation (R10_full)", color: COLORS.cobalt }
            ],
            refLines: [],
            groups: [
              {
                label: "Blind MicroBooNE holdout (LoRA, 55 bins)",
                shortLabel: "Blind MicroBooNE (55 bins)",
                unconstrained: 3.91,
                guided: 3.38,
                deltaLabel: "-14%",
                detail: "Enforcing R10_full weak-scattering constraints lowers blind MicroBooNE holdout \u03c7\u00b2/ndf from 3.91 to 3.38 (-14%) while keeping all symmetries inside |z| \u2264 2\u03c3."
              },
              {
                label: "Cross-energy transfer (MINERvA 3 GeV \u2192 T2K 0.6 GeV)",
                shortLabel: "MINERvA 3 GeV \u2192 T2K 0.6 GeV",
                unconstrained: 3.76,
                guided: 2.56,
                deltaLabel: "-32%",
                detail: "Born scaling and positivity constraints prevent unphysical energy drift, improving cross-energy MINERvA (3 GeV) to T2K (0.6 GeV) transfer \u03c7\u00b2/ndf from 3.76 to 2.56 (-32%)."
              }
            ],
            defaultReadout: {
              label: "Theory-guided adaptation (R10_full)",
              value: "MicroBooNE -14% (3.91 \u2192 3.38) | MINERvA \u2192 T2K -32% (3.76 \u2192 2.56)",
              detail: "Exact weak-scattering constraints improve blind transfer while recording 0 / 12,000 positivity-cone false positives."
            },
            facts: [
              { term: "Positivity-cone violations", value: "1 \u2192 0 (0 / 12,000 false positives)" },
              { term: "Training default (Born T1)", value: "0.0% to 0.7% overhead, 0.0000 nat val cost" },
              { term: "Out-of-hull rate blowup", value: "65\u00d7 to 112\u00d7 reduction under Born T1" }
            ]
          };
        }

        return {
          title: "Weak-scattering symmetry violation significance |z| before and after R10_full constraints (lower is better)",
          orientation: "auto",
          yLabel: "Theory violation significance |z| (\u03c3)",
          shortYLabel: "Violation significance |z| (\u03c3)",
          yMax: 20,
          yTicks: [0, 2, 5, 10, 15, 20],
          formatVal: function (v) { return (v < 2 ? v.toFixed(2) : v.toFixed(1)) + "\u03c3"; },
          series: [
            { key: "unconstrained", label: "Unconstrained adaptation", color: COLORS.crimson },
            { key: "guided", label: "Theory-guided adaptation (R10_full)", color: COLORS.cobalt }
          ],
          refBand: { min: 0, max: 2.0, label: "Physical consistency band (|z| \u2264 2\u03c3)" },
          refLines: [
            { value: 2.0, label: "|z| = 2.0\u03c3 threshold", color: COLORS.bandLine, textColor: COLORS.tealText }
          ],
          groups: [
            {
              label: "Born (1-boson exchange)",
              shortLabel: "Born (1-boson)",
              unconstrained: 12.7,
              guided: 0.73,
              deltaLabel: "-94%",
              detail: "One-boson-exchange scaling violation drops from 12.7\u03c3 (unconstrained) to 0.73\u03c3 (-94%), well inside the |z| \u2264 2\u03c3 physical consistency band."
            },
            {
              label: "Lepton-flavor universality (\u03bd\u03bc \u2194 \u03bde)",
              shortLabel: "LFU (\u03bd\u03bc \u2194 \u03bde)",
              unconstrained: 17.3,
              guided: 1.54,
              deltaLabel: "-91%",
              detail: "Lepton-flavor universality violation drops from 17.3\u03c3 to 1.54\u03c3 (-91%) while preserving exact finite-lepton-mass threshold slack."
            },
            {
              label: "Charge symmetry (\u03bd \u2194 \u03bd\u0304)",
              shortLabel: "Charge symmetry (\u03bd \u2194 \u03bd\u0304)",
              unconstrained: 4.5,
              guided: 0.49,
              deltaLabel: "-89%",
              detail: "V-A charge-symmetry violation drops from 4.5\u03c3 to 0.49\u03c3 (-89%) with explicit (N-Z)/A isospin slack on \u2074\u2070Ar."
            }
          ],
          defaultReadout: {
            label: "Weak-scattering symmetries restored (R10_full)",
            value: "Born 12.7 \u2192 0.73\u03c3 | LFU 17.3 \u2192 1.54\u03c3 | Charge 4.5 \u2192 0.49\u03c3",
            detail: "All three weak-scattering symmetry residuals drop by 89% to 94% into the |z| \u2264 2\u03c3 physical consistency band."
          },
          facts: [
            { term: "Positivity-cone violations", value: "1 \u2192 0 (min cone z: -3.75 \u2192 -1.22\u03c3)" },
            { term: "Positivity false positives", value: "0 / 12,000 exact tensor tests" },
            { term: "Pareto optimal strength", value: "\u03bb = 0.35 (-94% Born violation + lower holdout \u03c7\u00b2)" }
          ]
        };
      }
    },

    ks: {
      subOptions: [
        { id: "both", label: "Both" },
        { id: "dpt", label: "\u03bd\u03bc \u2074\u2070Ar \u03b4pT" },
        { id: "ppi", label: "\u03bd\u0304\u03bc \u00b9\u00b2C p\u03c0" }
      ],
      defaultSub: "both",
      getDataset: function (sub) {
        var series = [];
        if (sub === "both" || sub === "dpt") {
          series.push({ key: "dpt", label: "\u03bd\u03bc on \u2074\u2070Ar \u03b4pT (CC0\u03c01p, 0.2 to 9.0 GeV)", color: COLORS.cobalt });
        }
        if (sub === "both" || sub === "ppi") {
          series.push({ key: "ppi", label: "\u03bd\u0304\u03bc on \u00b9\u00b2C leading pion p\u03c0 (\u22651\u03c0, 0.2 to 9.0 GeV)", color: COLORS.teal });
        }

        var groups = KS_MODELS.map(function (m) {
          var item = {
            label: m.name,
            shortLabel: m.shortName,
            dpt: m.dpt,
            ppi: m.ppi,
            detail: m.name + ": \u03bd\u03bc on \u2074\u2070Ar \u03b4pT KS = " + m.dpt.toFixed(4) + " (n = " + m.dptN.toLocaleString() + "); \u03bd\u0304\u03bc on \u00b9\u00b2C leading p\u03c0 KS = " + m.ppi.toFixed(4) + " (n = " + m.ppiN.toLocaleString() + ")."
          };
          return item;
        });

        var title = "Single-checkpoint cross-generator fidelity: KS distance across 8 models (131,072 held-out events/gen)";
        if (sub === "dpt") {
          title = "Cross-generator fidelity on \u03bd\u03bc on \u2074\u2070Ar transverse momentum imbalance \u03b4pT (KS distance)";
        } else if (sub === "ppi") {
          title = "Cross-generator fidelity on \u03bd\u0304\u03bc on \u00b9\u00b2C leading pion momentum p\u03c0 (KS distance)";
        }

        return {
          title: title,
          orientation: "horizontal",
          yLabel: "Kolmogorov-Smirnov distance (lower is better)",
          shortYLabel: "KS distance (lower is better)",
          yMax: 0.0172,
          yTicks: [0, 0.005, 0.010, 0.015],
          formatVal: function (v) { return v.toFixed(4); },
          series: series,
          refLines: [
            { value: 0.015, label: "KS = 0.015 guide", color: COLORS.axis, textColor: COLORS.muted }
          ],
          groups: groups,
          defaultReadout: {
            label: "Shared 21.5M-parameter checkpoint (16D z\u2032)",
            value: "KS = 0.0032 to 0.0141 across all 16 panels",
            detail: "Every generator in GENIE, NEUT, and NuWro is reproduced below KS = 0.015 from one shared model across 131,072 held-out events per generator."
          },
          facts: [
            { term: "Shared model capacity", value: "1 checkpoint (~21.5M params) conditioned on 16D z\u2032" },
            { term: "Verified KS span", value: "0.0032 to 0.0141 (131,072 held-out events/gen)" },
            { term: "Lowest KS distance", value: "0.0032 (NuWro 19.02 LFG+RPA, \u03bd\u0304\u03bc on \u00b9\u00b2C p\u03c0)" }
          ]
        };
      }
    }
  };

  /* ---------------------------------------------------------------------
     3. Responsive 1:1 CSS-Pixel SVG Renderer (Zero Tiny Text on Mobile)
     --------------------------------------------------------------------- */
  function initBenchmarkCharts() {
    var root = document.getElementById("benchmarks-chart-app");
    if (!root) return;

    var viewTabsWrap = document.getElementById("chart-view-tabs");
    var subControlsWrap = document.getElementById("chart-subcontrols");
    var chartPanelEl = document.getElementById("benchmarks-chart-panel");
    var titleEl = document.getElementById("chart-title");
    var legendEl = document.getElementById("chart-legend");
    var svgHost = document.getElementById("chart-svg-host");
    var readoutLabel = document.getElementById("chart-readout-label");
    var readoutValue = document.getElementById("chart-readout-value");
    var readoutDetail = document.getElementById("chart-readout-detail");
    var factsList = document.getElementById("chart-facts-list");

    var viewButtons = Array.from(viewTabsWrap.querySelectorAll('button[role="tab"]'));
    var state = {
      view: "oscillation",
      sub: "dune8",
      selectedKey: null
    };

    function setReadout(label, value, detail) {
      if (readoutLabel) readoutLabel.textContent = label;
      if (readoutValue) readoutValue.textContent = value;
      if (readoutDetail) readoutDetail.textContent = detail;
    }

    function renderLegend(ds) {
      legendEl.innerHTML = "";
      ds.series.forEach(function (s) {
        var span = document.createElement("span");
        span.className = "chart-legend-item";
        var sw = document.createElement("span");
        sw.className = "chart-swatch";
        sw.style.background = s.color;
        span.appendChild(sw);
        span.appendChild(document.createTextNode(s.label));
        legendEl.appendChild(span);
      });
      if (ds.refLines) {
        ds.refLines.forEach(function (r) {
          var span = document.createElement("span");
          span.className = "chart-legend-item";
          var sw = document.createElement("span");
          sw.className = "chart-swatch-line";
          sw.style.color = r.color;
          span.appendChild(sw);
          span.appendChild(document.createTextNode(r.label));
          legendEl.appendChild(span);
        });
      }
    }

    function renderFacts(ds) {
      factsList.innerHTML = "";
      if (!ds.facts) return;
      ds.facts.forEach(function (item) {
        var box = document.createElement("div");
        var dt = document.createElement("dt");
        dt.textContent = item.term;
        var dd = document.createElement("dd");
        dd.textContent = item.value;
        box.appendChild(dt);
        box.appendChild(dd);
        factsList.appendChild(box);
      });
    }

    function renderSubControls() {
      var cfg = VIEW_CONFIGS[state.view];
      subControlsWrap.innerHTML = "";
      if (!cfg || !cfg.subOptions || cfg.subOptions.length < 2) return;

      var seg = document.createElement("div");
      seg.className = "segmented";
      seg.setAttribute("role", "group");
      seg.setAttribute("aria-label", "Chart metric variant");

      cfg.subOptions.forEach(function (opt) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = opt.label;
        var active = opt.id === state.sub;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
        btn.addEventListener("click", function () {
          state.sub = opt.id;
          state.selectedKey = null;
          renderSubControls();
          renderChart();
        });
        seg.appendChild(btn);
      });

      subControlsWrap.appendChild(seg);
    }

    function wireBarInteraction(hitNode, key, label, valueText, detailText, allHits) {
      function activate() {
        state.selectedKey = key;
        allHits.forEach(function (h) {
          h.classList.toggle("is-selected", h === hitNode);
        });
        setReadout(label, valueText, detailText);
      }

      hitNode.addEventListener("mouseenter", activate);
      hitNode.addEventListener("focus", activate);
      hitNode.addEventListener("click", activate);
      hitNode.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activate();
        }
      });
    }

    function renderVerticalSvg(ds, width) {
      var height = 356;
      var maxRefChars = 0;
      if (ds.refLines && ds.refLines.length) {
        ds.refLines.forEach(function (ref) {
          maxRefChars = Math.max(maxRefChars, (ref.label || "").length);
        });
      }
      var rightPad = maxRefChars > 0 ? Math.max(118, Math.round(maxRefChars * 7.8 + 20)) : 28;
      var pad = { top: 30, right: rightPad, bottom: 58, left: 70 };
      var plotW = Math.max(240, width - pad.left - pad.right);
      var plotH = height - pad.top - pad.bottom;

      var svg = el("svg", {
        class: "chart-svg",
        viewBox: "0 0 " + width + " " + height,
        width: width,
        height: height,
        role: "img",
        "aria-label": ds.title
      });

      function yPos(val) {
        return pad.top + plotH - (val / ds.yMax) * plotH;
      }

      /* Optional physical consistency shaded band */
      if (ds.refBand) {
        var yTop = yPos(ds.refBand.max);
        var yBot = yPos(ds.refBand.min);
        svg.appendChild(el("rect", {
          x: pad.left,
          y: yTop,
          width: plotW,
          height: Math.max(0, yBot - yTop),
          fill: COLORS.bandBg
        }));
      }

      /* Horizontal gridlines and y-axis ticks */
      ds.yTicks.forEach(function (tick) {
        var y = yPos(tick);
        svg.appendChild(el("line", {
          x1: pad.left,
          x2: pad.left + plotW,
          y1: y,
          y2: y,
          stroke: tick === 0 ? COLORS.axis : COLORS.grid,
          "stroke-width": tick === 0 ? 1.5 : 1
        }));
        var tickLabel = ds.yMax > 30 ? tick + "%" : String(tick);
        svg.appendChild(el("text", {
          x: pad.left - 10,
          y: y + 5,
          "text-anchor": "end",
          fill: COLORS.muted,
          "font-size": 14,
          "font-weight": 500
        }, tickLabel));
      });

      /* Y-axis title */
      var yTitle = el("text", {
        x: 18,
        y: pad.top + plotH / 2,
        "text-anchor": "middle",
        fill: COLORS.muted,
        "font-size": 14,
        "font-weight": 600,
        transform: "rotate(-90 18 " + (pad.top + plotH / 2) + ")"
      }, ds.yLabel);
      svg.appendChild(yTitle);

      /* Dashed reference lines with right-margin annotations (zero bar/label collision) */
      if (ds.refLines) {
        ds.refLines.forEach(function (ref) {
          var ry = yPos(ref.value);
          svg.appendChild(el("line", {
            x1: pad.left,
            x2: pad.left + plotW,
            y1: ry,
            y2: ry,
            stroke: ref.color,
            "stroke-width": 1.6,
            "stroke-dasharray": "6 5"
          }));
          svg.appendChild(el("text", {
            x: pad.left + plotW + 10,
            y: ry + 5,
            "text-anchor": "start",
            fill: ref.textColor || ref.color,
            "font-size": 14,
            "font-weight": 700
          }, ref.label));
        });
      }

      /* Grouped vertical bars */
      var nGroups = ds.groups.length;
      var nSeries = ds.series.length;
      var hasDelta = ds.groups.some(function (g) { return Boolean(g.deltaLabel); });
      var slotW = plotW / nGroups;
      var barGap = hasDelta ? 20 : 12;
      var groupInnerW = Math.min(slotW * 0.68, nSeries * 78 + (nSeries - 1) * barGap);
      var barW = Math.max(26, (groupInnerW - barGap * (nSeries - 1)) / nSeries);
      var allHits = [];

      ds.groups.forEach(function (g, gi) {
        var groupCenterX = pad.left + slotW * (gi + 0.5);
        var startX = groupCenterX - (nSeries * barW + (nSeries - 1) * barGap) / 2;

        ds.series.forEach(function (s, si) {
          var val = g[s.key];
          var bx = startX + si * (barW + barGap);
          var by = yPos(val);
          var bh = Math.max(2, yPos(0) - by);
          var fill = (g.colors && g.colors[s.key]) ? g.colors[s.key] : s.color;
          var hitKey = gi + ":" + s.key;

          var hit = el("g", {
            class: "chart-bar-hit",
            tabindex: "0",
            role: "button",
            "aria-label": g.label + ", " + s.label + ": " + ds.formatVal(val)
          });

          hit.appendChild(el("rect", {
            class: "chart-bar-focus-ring",
            x: bx - 3,
            y: Math.min(by - 24, yPos(0) - 28),
            width: barW + 6,
            height: Math.max(28, yPos(0) - Math.min(by - 24, yPos(0) - 28)) + 3,
            rx: 4,
            fill: "transparent",
            stroke: "transparent"
          }));

          hit.appendChild(el("rect", {
            class: "chart-bar-rect",
            x: bx,
            y: by,
            width: barW,
            height: bh,
            rx: 3,
            fill: fill
          }));

          var labelStr = ds.formatVal(val);
          if (si === 1 && g.deltaLabel) {
            labelStr = labelStr + " (" + g.deltaLabel + ")";
          }
          hit.appendChild(el("text", {
            class: "chart-val-label",
            x: bx + barW / 2,
            y: by - 8,
            "text-anchor": "middle",
            fill: COLORS.ink,
            "font-size": 14,
            "font-weight": 700
          }, labelStr));

          allHits.push(hit);
          wireBarInteraction(
            hit,
            hitKey,
            g.label + " (" + s.label + ")",
            ds.formatVal(val) + (g.deltaLabel && si === 1 ? " (" + g.deltaLabel + ")" : ""),
            g.detail,
            allHits
          );

          svg.appendChild(hit);
        });

        /* X-axis group label */
        var xLabelText = width < 880 && g.shortLabel ? g.shortLabel : g.label;
        svg.appendChild(el("text", {
          x: groupCenterX,
          y: pad.top + plotH + 28,
          "text-anchor": "middle",
          fill: COLORS.ink,
          "font-size": 14,
          "font-weight": 650
        }, xLabelText));
      });

      return svg;
    }

    function renderHorizontalSvg(ds, width) {
      var isNarrow = width < 560;
      var nGroups = ds.groups.length;
      var nSeries = ds.series.length;
      var barH = nSeries === 1 ? 22 : 18;
      var barGap = 5;
      var groupH = nSeries * barH + (nSeries - 1) * barGap;
      var rowGap = isNarrow ? 22 : 18;
      var labelBlockH = isNarrow ? 28 : 0;
      var rowStep = groupH + labelBlockH + rowGap;

      var hasDelta = ds.groups.some(function (g) { return Boolean(g.deltaLabel); });
      var useShortLabels = isNarrow || width < 760;

      var leftPad = 14;
      if (!isNarrow) {
        var maxLabelChars = ds.groups.reduce(function (m, g) {
          var txt = useShortLabels && g.shortLabel ? g.shortLabel : g.label;
          return Math.max(m, (txt || "").length);
        }, 14);
        leftPad = Math.max(168, Math.min(256, Math.round(maxLabelChars * 8.2 + 28)));
      }

      var rightPad = isNarrow
        ? (hasDelta ? 96 : (ds.yMax < 0.1 ? 68 : 64))
        : (hasDelta ? 116 : 96);

      var pad = {
        top: 32,
        right: rightPad,
        bottom: 48,
        left: leftPad
      };

      var plotW = Math.max(150, width - pad.left - pad.right);
      var plotH = nGroups * rowStep - rowGap + 12;
      var height = pad.top + plotH + pad.bottom;

      var svg = el("svg", {
        class: "chart-svg",
        viewBox: "0 0 " + width + " " + height,
        width: width,
        height: height,
        role: "img",
        "aria-label": ds.title
      });

      function xPos(val) {
        return pad.left + (val / ds.yMax) * plotW;
      }

      /* Optional physical consistency shaded band */
      if (ds.refBand) {
        svg.appendChild(el("rect", {
          x: xPos(ds.refBand.min),
          y: pad.top,
          width: Math.max(0, xPos(ds.refBand.max) - xPos(ds.refBand.min)),
          height: plotH,
          fill: COLORS.bandBg
        }));
      }

      /* Vertical gridlines and x-axis ticks */
      ds.yTicks.forEach(function (tick) {
        var x = xPos(tick);
        svg.appendChild(el("line", {
          x1: x,
          x2: x,
          y1: pad.top,
          y2: pad.top + plotH,
          stroke: tick === 0 ? COLORS.axis : COLORS.grid,
          "stroke-width": tick === 0 ? 1.5 : 1
        }));
        var tickStr = ds.yMax < 0.1
          ? (tick === 0 ? "0" : tick.toFixed(3))
          : (ds.yMax > 30 ? tick + "%" : String(tick));
        svg.appendChild(el("text", {
          x: x,
          y: pad.top + plotH + 22,
          "text-anchor": "middle",
          fill: COLORS.muted,
          "font-size": 14,
          "font-weight": 500
        }, tickStr));
      });

      /* Bottom axis caption */
      var axisCaption = isNarrow && ds.shortYLabel ? ds.shortYLabel : ds.yLabel;
      svg.appendChild(el("text", {
        x: isNarrow ? width / 2 : pad.left + plotW / 2,
        y: height - 6,
        "text-anchor": "middle",
        fill: COLORS.muted,
        "font-size": 14,
        "font-weight": 600
      }, axisCaption));

      /* Vertical reference lines */
      if (ds.refLines) {
        ds.refLines.forEach(function (ref, ri) {
          var rx = xPos(ref.value);
          svg.appendChild(el("line", {
            x1: rx,
            x2: rx,
            y1: pad.top,
            y2: pad.top + plotH,
            stroke: ref.color,
            "stroke-width": 1.6,
            "stroke-dasharray": "6 5"
          }));
          var textX = rx;
          var anchor = rx > pad.left + plotW * 0.72 ? "end" : (rx < pad.left + 84 ? "start" : "middle");
          if (anchor === "start") {
            textX = Math.max(pad.left, rx - 2);
          }
          var textLabel = ref.label;
          if (ds.refLines.length > 1) {
            if (isNarrow) {
              textLabel = ref.value === 90.0 ? "90%" : ref.value + "%";
            }
            if (ri === 0) {
              textX = rx - 6;
              anchor = "end";
            } else {
              textX = rx + 6;
              anchor = "start";
            }
          }
          svg.appendChild(el("text", {
            x: textX,
            y: pad.top - 10,
            "text-anchor": anchor,
            fill: ref.textColor || ref.color,
            "font-size": 14,
            "font-weight": 700
          }, textLabel));
        });
      }

      var allHits = [];

      ds.groups.forEach(function (g, gi) {
        var rowTop = pad.top + 6 + gi * rowStep;
        var barsTop = rowTop + labelBlockH;
        var labelText = useShortLabels && g.shortLabel ? g.shortLabel : g.label;

        if (isNarrow) {
          svg.appendChild(el("text", {
            class: "chart-val-label",
            x: pad.left,
            y: rowTop + 15,
            "text-anchor": "start",
            fill: COLORS.ink,
            "font-size": 14,
            "font-weight": 650
          }, labelText));
        } else {
          svg.appendChild(el("text", {
            x: pad.left - 14,
            y: barsTop + groupH / 2 + 5,
            "text-anchor": "end",
            fill: COLORS.ink,
            "font-size": 14,
            "font-weight": 620
          }, labelText));
        }

        ds.series.forEach(function (s, si) {
          var val = g[s.key];
          var by = barsTop + si * (barH + barGap);
          var bw = Math.max(3, xPos(val) - xPos(0));
          var fill = (g.colors && g.colors[s.key]) ? g.colors[s.key] : s.color;
          var hitKey = gi + ":" + s.key;

          var hit = el("g", {
            class: "chart-bar-hit",
            tabindex: "0",
            role: "button",
            "aria-label": g.label + ", " + s.label + ": " + ds.formatVal(val)
          });

          hit.appendChild(el("rect", {
            class: "chart-bar-focus-ring",
            x: pad.left - 2,
            y: by - 2,
            width: Math.max(bw + 66, 90),
            height: barH + 4,
            rx: 4,
            fill: "transparent",
            stroke: "transparent"
          }));

          hit.appendChild(el("rect", {
            class: "chart-bar-rect",
            x: pad.left,
            y: by,
            width: bw,
            height: barH,
            rx: 3,
            fill: fill
          }));

          var valLabel = ds.formatVal(val);
          if (si === 1 && g.deltaLabel) {
            valLabel = valLabel + " (" + g.deltaLabel + ")";
          }
          hit.appendChild(el("text", {
            class: "chart-val-label",
            x: pad.left + bw + 8,
            y: by + barH / 2 + 5,
            "text-anchor": "start",
            fill: COLORS.ink,
            "font-size": 14,
            "font-weight": 680
          }, valLabel));

          allHits.push(hit);
          wireBarInteraction(
            hit,
            hitKey,
            g.label + " (" + s.label + ")",
            ds.formatVal(val) + (g.deltaLabel && si === 1 ? " (" + g.deltaLabel + ")" : ""),
            g.detail,
            allHits
          );

          svg.appendChild(hit);
        });
      });

      return svg;
    }

    function renderChart() {
      var cfg = VIEW_CONFIGS[state.view];
      if (!cfg) return;
      var ds = cfg.getDataset(state.sub);

      if (titleEl) titleEl.textContent = ds.title;
      renderLegend(ds);
      renderFacts(ds);
      setReadout(ds.defaultReadout.label, ds.defaultReadout.value, ds.defaultReadout.detail);

      var width = Math.max(260, Math.floor(svgHost.clientWidth || 760));
      var useHorizontal = ds.orientation === "horizontal" || width < 720;

      svgHost.innerHTML = "";
      var svgNode = useHorizontal ? renderHorizontalSvg(ds, width) : renderVerticalSvg(ds, width);
      svgHost.appendChild(svgNode);
    }

    function setView(viewName, moveFocus) {
      if (!VIEW_CONFIGS[viewName]) return;
      state.view = viewName;
      state.sub = VIEW_CONFIGS[viewName].defaultSub;
      state.selectedKey = null;

      viewButtons.forEach(function (btn) {
        var active = btn.getAttribute("data-chart-view") === viewName;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", String(active));
        btn.setAttribute("tabindex", active ? "0" : "-1");
        if (active && chartPanelEl && btn.id) {
          chartPanelEl.setAttribute("aria-labelledby", btn.id);
        }
        if (active && moveFocus) {
          btn.focus();
        }
      });

      renderSubControls();
      renderChart();
    }

    viewButtons.forEach(function (btn, idx) {
      btn.addEventListener("click", function () {
        setView(btn.getAttribute("data-chart-view"), false);
      });
      btn.addEventListener("keydown", function (e) {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          var next = viewButtons[(idx + 1) % viewButtons.length];
          setView(next.getAttribute("data-chart-view"), true);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          var prev = viewButtons[(idx - 1 + viewButtons.length) % viewButtons.length];
          setView(prev.getAttribute("data-chart-view"), true);
        } else if (e.key === "Home") {
          e.preventDefault();
          setView(viewButtons[0].getAttribute("data-chart-view"), true);
        } else if (e.key === "End") {
          e.preventDefault();
          setView(viewButtons[viewButtons.length - 1].getAttribute("data-chart-view"), true);
        }
      });
    });

    /* Re-render crisply on viewport resize so SVG labels stay 1:1 CSS pixels */
    var lastWidth = 0;
    if (typeof ResizeObserver === "function") {
      var ro = new ResizeObserver(function () {
        var w = Math.floor(svgHost.clientWidth || 0);
        if (w > 0 && Math.abs(w - lastWidth) > 8) {
          lastWidth = w;
          renderChart();
        }
      });
      ro.observe(svgHost);
    } else {
      window.addEventListener("resize", function () {
        var w = Math.floor(svgHost.clientWidth || 0);
        if (w > 0 && Math.abs(w - lastWidth) > 8) {
          lastWidth = w;
          renderChart();
        }
      });
    }

    setView("oscillation", false);
  }

  document.addEventListener("DOMContentLoaded", function () {
    initGalleryFilter();
    initBenchmarkCharts();
  });
})();
