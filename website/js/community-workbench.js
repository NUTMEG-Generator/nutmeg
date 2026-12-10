(function () {
  "use strict";

  var CHANNEL_DATA = {
    "nu14_Ar40": {
      code: "nu14_Ar40",
      eq: "\u03bd\u03bc + \u2074\u2070Ar",
      projPdg: 14,
      targetPdg: 1000180400,
      A: 40,
      Z: 18,
      mass: "37.2155",
      policy: "Mandatory closure remnant (allow_null_residual=False)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-14_Ar40": {
      code: "nu-14_Ar40",
      eq: "\u03bd\u0304\u03bc + \u2074\u2070Ar",
      projPdg: -14,
      targetPdg: 1000180400,
      A: 40,
      Z: 18,
      mass: "37.2155",
      policy: "Mandatory closure remnant (allow_null_residual=False)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu12_Ar40": {
      code: "nu12_Ar40",
      eq: "\u03bde + \u2074\u2070Ar",
      projPdg: 12,
      targetPdg: 1000180400,
      A: 40,
      Z: 18,
      mass: "37.2155",
      policy: "Mandatory closure remnant (allow_null_residual=False)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-12_Ar40": {
      code: "nu-12_Ar40",
      eq: "\u03bd\u0304e + \u2074\u2070Ar",
      projPdg: -12,
      targetPdg: 1000180400,
      A: 40,
      Z: 18,
      mass: "37.2155",
      policy: "Mandatory closure remnant (allow_null_residual=False)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "e11_Ar40": {
      code: "e11_Ar40",
      eq: "e\u207b + \u2074\u2070Ar",
      projPdg: 11,
      targetPdg: 1000180400,
      A: 40,
      Z: 18,
      mass: "37.2155",
      policy: "Mandatory closure remnant (allow_null_residual=False)",
      group: "Electron scattering channels (4)",
      electron: true
    },
    "nu14_C12": {
      code: "nu14_C12",
      eq: "\u03bd\u03bc + \u00b9\u00b2C",
      projPdg: 14,
      targetPdg: 1000060120,
      A: 12,
      Z: 6,
      mass: "11.1749",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-14_C12": {
      code: "nu-14_C12",
      eq: "\u03bd\u0304\u03bc + \u00b9\u00b2C",
      projPdg: -14,
      targetPdg: 1000060120,
      A: 12,
      Z: 6,
      mass: "11.1749",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu12_C12": {
      code: "nu12_C12",
      eq: "\u03bde + \u00b9\u00b2C",
      projPdg: 12,
      targetPdg: 1000060120,
      A: 12,
      Z: 6,
      mass: "11.1749",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-12_C12": {
      code: "nu-12_C12",
      eq: "\u03bd\u0304e + \u00b9\u00b2C",
      projPdg: -12,
      targetPdg: 1000060120,
      A: 12,
      Z: 6,
      mass: "11.1749",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "e11_C12": {
      code: "e11_C12",
      eq: "e\u207b + \u00b9\u00b2C",
      projPdg: 11,
      targetPdg: 1000060120,
      A: 12,
      Z: 6,
      mass: "11.1749",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Electron scattering channels (4)",
      electron: true
    },
    "nu14_O16": {
      code: "nu14_O16",
      eq: "\u03bd\u03bc + \u00b9\u2076O",
      projPdg: 14,
      targetPdg: 1000080160,
      A: 16,
      Z: 8,
      mass: "14.8951",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-14_O16": {
      code: "nu-14_O16",
      eq: "\u03bd\u0304\u03bc + \u00b9\u2076O",
      projPdg: -14,
      targetPdg: 1000080160,
      A: 16,
      Z: 8,
      mass: "14.8951",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu12_O16": {
      code: "nu12_O16",
      eq: "\u03bde + \u00b9\u2076O",
      projPdg: 12,
      targetPdg: 1000080160,
      A: 16,
      Z: 8,
      mass: "14.8951",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-12_O16": {
      code: "nu-12_O16",
      eq: "\u03bd\u0304e + \u00b9\u2076O",
      projPdg: -12,
      targetPdg: 1000080160,
      A: 16,
      Z: 8,
      mass: "14.8951",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "e11_O16": {
      code: "e11_O16",
      eq: "e\u207b + \u00b9\u2076O",
      projPdg: 11,
      targetPdg: 1000080160,
      A: 16,
      Z: 8,
      mass: "14.8951",
      policy: "Null remnant allowed on breakup (allow_null_residual=True)",
      group: "Electron scattering channels (4)",
      electron: true
    },
    "nu14_p": {
      code: "nu14_p",
      eq: "\u03bd\u03bc + p",
      projPdg: 14,
      targetPdg: 2212,
      A: 1,
      Z: 1,
      mass: "0.9383",
      policy: "Free nucleon target (no heavy nuclear remnant)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-14_p": {
      code: "nu-14_p",
      eq: "\u03bd\u0304\u03bc + p",
      projPdg: -14,
      targetPdg: 2212,
      A: 1,
      Z: 1,
      mass: "0.9383",
      policy: "Free nucleon target (no heavy nuclear remnant)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu12_p": {
      code: "nu12_p",
      eq: "\u03bde + p",
      projPdg: 12,
      targetPdg: 2212,
      A: 1,
      Z: 1,
      mass: "0.9383",
      policy: "Free nucleon target (no heavy nuclear remnant)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-12_p": {
      code: "nu-12_p",
      eq: "\u03bd\u0304e + p",
      projPdg: -12,
      targetPdg: 2212,
      A: 1,
      Z: 1,
      mass: "0.9383",
      policy: "Free nucleon target (no heavy nuclear remnant)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "e11_p": {
      code: "e11_p",
      eq: "e\u207b + p",
      projPdg: 11,
      targetPdg: 2212,
      A: 1,
      Z: 1,
      mass: "0.9383",
      policy: "Free nucleon target (no heavy nuclear remnant)",
      group: "Electron scattering channels (4)",
      electron: true
    },
    "nu14_n": {
      code: "nu14_n",
      eq: "\u03bd\u03bc + n",
      projPdg: 14,
      targetPdg: 2112,
      A: 1,
      Z: 0,
      mass: "0.9396",
      policy: "Free nucleon target (no heavy nuclear remnant)",
      group: "Default 18 neutrino channels",
      electron: false
    },
    "nu-14_n": {
      code: "nu-14_n",
      eq: "\u03bd\u0304\u03bc + n",
      projPdg: -14,
      targetPdg: 2112,
      A: 1,
      Z: 0,
      mass: "0.9396",
      policy: "Free nucleon target (no heavy nuclear remnant)",
      group: "Default 18 neutrino channels",
      electron: false
    }
  };

  var SCHEMA_GROUPS = {
    root: {
      path: "/ (Root attributes)",
      summary: "Cryptographic contract stamp written on the HDF5 root group of every v2 shard so readers verify schema compatibility and provenance without guessing from filenames.",
      meta: [
        { k: "Contract name", v: "gst_event_shard" },
        { k: "Version", v: "2.0.0" },
        { k: "Hash algorithm", v: "sha256" },
        { k: "Units and frame", v: "GeV, c = 1, lab frame" }
      ],
      rows: [
        ["nutmeg_h5_contract_name", "string attr", "scalar", "Canonical contract identifier (gst_event_shard)."],
        ["nutmeg_h5_contract_version", "string attr", "scalar", "Semantic version (2.0.0 for converted shards; 1.0.0 for sampler outputs)."],
        ["nutmeg_h5_contract_hash", "string attr", "scalar", "SHA-256 hash of the canonical schema specification YAML."],
        ["nutmeg_h5_contract_json", "JSON attr", "scalar", "Serialized canonical contract descriptor embedded inside the shard."],
        ["nutmeg_h5_writer", "string attr", "scalar", "Writer entrypoint and software version that produced the shard."],
        ["nutmeg_h5_created_at_utc", "string attr", "scalar", "UTC creation timestamp in ISO 8601 format."],
        ["contract_extensions", "JSON attr", "list[str]", "Optional extensions present (source_files_v1, truth_only_not_for_training_v1, nuisance_fscale_rate_v1)."]
      ],
      note: "Unstamped legacy files open as legacy_unstamped; unsupported major versions or registry hash mismatches fail closed on read."
    },
    splits: {
      path: "/train, /val, /test, /audit",
      summary: "Row-aligned event split groups storing raw signed PDGs, lab-frame four-vectors [E, px, py, pz] in GeV (c = 1), per-slot signature IDs, per-instance masses, and nuclear remnant closure fields.",
      meta: [
        { k: "Four-vector order", v: "[E, px, py, pz]" },
        { k: "Units and frame", v: "GeV, c = 1, lab frame" },
        { k: "Ordering policy", v: "lepton slot 0, hadrons |p| desc" },
        { k: "Split attrs", v: "nutmeg_shard_complete, nutmeg_shard_events" }
      ],
      rows: [
        ["initial_pdg", "int64", "[N, 2]", "Incoming [projectile_pdg, target_pdg], e.g. [14, 1000180400] for nu_mu + 40Ar."],
        ["initial_p4", "float32", "[N, 2, 4]", "Initial lab [E, px, py, pz] in GeV for projectile and stationary target."],
        ["initial_mask", "bool", "[N, 2]", "Active initial-state slot mask."],
        ["initial_property_signature_id", "uint32", "[N, 2]", "Required v2.0.0 index into /particle_signatures (0 = padding only)."],
        ["initial_instance_mass_GeV", "float32", "[N, 2]", "Reconstructed per-instance initial-state invariant mass in GeV (0.0 when invalid/padding)."],
        ["initial_instance_mass_valid", "bool", "[N, 2]", "True when initial_instance_mass_GeV is valid; falls back to signature mass when False."],
        ["final_pdg", "int64", "[N, K]", "Raw signed ordinary final-state particle PDG codes (lepton, nucleons, mesons, photons, fragments)."],
        ["final_p4", "float32", "[N, K, 4]", "Final lab [E, px, py, pz] in GeV (filter by final_mask)."],
        ["final_p3", "float32", "[N, K, 3]", "Final lab 3-momentum [px, py, pz] in GeV/c."],
        ["final_mask", "bool", "[N, K]", "True for physical ordinary particles, False for zero-padded slots."],
        ["final_property_signature_id", "uint32", "[N, K]", "Required v2.0.0 index into /particle_signatures (0 = padding only)."],
        ["final_instance_mass_GeV", "float32", "[N, K]", "Reconstructed per-instance invariant mass in GeV for broad or off-shell particles."],
        ["final_instance_mass_valid", "bool", "[N, K]", "True when final_instance_mass_GeV is valid; falls back to signature mass when False."],
        ["remnant_present", "bool", "[N]", "True when a recoiling closure nuclear remnant is present."],
        ["remnant_A, remnant_Z, remnant_N", "int64", "[N]", "Remnant mass number A, proton charge Z, and neutron number N = A - Z."],
        ["remnant_ground_mass", "float32", "[N]", "AME2020 ground-state mass of (A, Z) in GeV."],
        ["remnant_p3", "float32", "[N, 3]", "Required v2.0.0 nuclear remnant lab 3-momentum [px, py, pz] in GeV/c."],
        ["remnant_excitation", "float32", "[N]", "Remnant invariant mass minus AME2020 ground mass (M_rem - M_gs) in GeV."],
        ["remnant_valid_AZ", "bool", "[N]", "Required v2.0.0 flag verifying valid remnant (A, Z) nuclear bounds."],
        ["remnant_valid_closure", "bool", "[N]", "Required v2.0.0 flag verifying non-negative remnant energy and closure invariant mass."],
        ["remnant_p4 (sampler 1.0.0)", "float32", "[N, 4]", "Sampler-output field written by write_generated_h5_shard() (nutmeg sample, 1.0.0); absent on converted v2.0.0 shards (reconstruct from remnant_p3 + diagnostics/remnant_missing_mass)."],
        ["p4_residual (sampler 1.0.0)", "float32", "[N, 4]", "Sampler-output float64 lab 4-momentum closure residual (< 1e-13 GeV) written by nutmeg sample (1.0.0); absent on converted v2.0.0 shards."]
      ],
      note: "Converted v2.0.0 shards store remnant_p3, remnant_valid_AZ, and remnant_valid_closure rather than remnant_p4 or p4_residual (which are written by nutmeg sample v1.0.0). Always check key presence or use the dual-contract h5py reader below."
    },
    signatures: {
      path: "/particle_signatures",
      summary: "Per-shard property table backed by the immutable 545-particle PDG v2 registry plus exact dynamic nuclear ion decoding, eliminating legacy miscounting of exotic hadrons or ions.",
      meta: [
        { k: "Registry version", v: "2.0.0 (545 PDG species)" },
        { k: "Source file", v: "particle_registry_v2.json" },
        { k: "Ion masses", v: "AME2020 ground state" },
        { k: "Padding rule", v: "signature_id == 0 only" }
      ],
      rows: [
        ["signature_id", "uint32", "[S]", "Per-shard signature index referenced by initial_property_signature_id and final_property_signature_id."],
        ["raw_pdg", "int64", "[S]", "Original signed PDG particle or nuclear ion code (100ZZZAAAI)."],
        ["registry_species_id", "int32", "[S]", "Append-only index into particle_registry_v2.json, or DYNAMIC_NUCLEUS / OTHER class."],
        ["mass_GeV", "float64", "[S]", "Nominal particle rest mass or AME2020 nuclear ground-state mass in GeV."],
        ["width_GeV", "float64", "[S]", "Nominal particle decay width in GeV."],
        ["spin", "float32", "[S]", "Total spin quantum number J."],
        ["charge_3", "int32", "[S]", "Exact integer electric charge multiplied by 3 (used for exact conservation ledgers)."],
        ["baryon_3", "int32", "[S]", "Exact integer baryon number multiplied by 3."],
        ["lepton_e, lepton_mu, lepton_tau", "int16", "[S]", "Exact electron, muon, and tau lepton flavor numbers."],
        ["strangeness, charm, bottomness, topness", "int16", "[S]", "Exact quark-flavor quantum numbers (S, C, B, T) required by gst_event_shard 2.0.0."],
        ["A, Z, N", "int32", "[S]", "Nuclear mass, proton, and neutron counts for DYNAMIC_NUCLEUS ions."],
        ["flags_mask, validity_mask", "uint32", "[S]", "Bitmasks recording token type and property validity."]
      ],
      note: "Exact conservation ledgers always operate on integer charge_3 and baryon_3 rather than normalized neural embeddings."
    },
    rate: {
      path: "/rate",
      summary: "Optional cross-section intensity, flux reference, and exposure contract allowing absolute-rate and shape-only generator banks to be combined cleanly during RateHeadM2 training.",
      meta: [
        { k: "Contract version", v: "event_intensity_v1" },
        { k: "Rate supervision", v: "event_intensity" },
        { k: "Cross-section units", v: "GeV^-2 per target" },
        { k: "Weight kinds", v: "genie_wght | nuisance_fscale_wght | unit_occurrence | spline_xsec" }
      ],
      rows: [
        ["/rate @ contract_version", "string attr", "scalar", "Canonical rate contract version (event_intensity_v1)."],
        ["/rate @ rate_supervision", "string attr", "scalar", "Supervision mode identifier (event_intensity)."],
        ["/rate @ rate_contract_hash", "string attr", "scalar", "16-character canonical JSON hash uniting all shards produced under the same rate campaign spec."],
        ["/rate @ spec_json", "JSON attr", "scalar", "Canonical JSON serialization of the normalized rate campaign specification."],
        ["/rate @ reference_measure", "string attr", "scalar", "Optional measure marker distinguishing discrete_energy_points_unit_fluence from flux_histogram_with_bin_widths."],
        ["/rate/groups/absolute_calibrated", "bool", "[G]", "Per-group absolute calibration flag stored in HDF5 (gating RateHeadM2 absolute cross-section supervision)."],
        ["/rate/normalization/integral_target", "float64", "[G]", "Mean target cross section integrated over reference flux cells per normalization group."],
        ["<split>/rate/rate_group_id", "int64", "[N]", "Per-event index into /rate/groups."],
        ["<split>/rate/rate_norm_group_id", "int64", "[N]", "Per-event index into /rate/normalization."],
        ["<split>/rate/rate_learning_mask", "bool", "[N]", "True for active rows supervising RateHeadM2 intensity training."],
        ["<split>/rate/rate_event_weight", "float64", "[N]", "Per-event intensity weight; estimator measure declared by split attr rate_event_weight_kind (genie_wght | nuisance_fscale_wght | unit_occurrence | spline_xsec)."]
      ],
      note: "Per-split <split>/rate carries attr rate_event_weight_kind (not declarative only; verified by loaders). GiBUU groups carry process_coverage = CC_only and a _CConly suffix so they are never mixed with CC+NC total cross sections."
    },
    diagnostics: {
      path: "<split>/diagnostics/target_recoil_*",
      summary: "Fail-closed coherent target recoil factorization stored under each split's diagnostics group, separating an explicit final ion identical to the initial target nucleus before ordinary-particle ranking and four-vector closure.",
      meta: [
        { k: "Policy name", v: "coherent_exact_initial_target_ion_v1" },
        { k: "Closure tolerance", v: "5e-5 GeV per component" },
        { k: "Scope", v: "Coherent exact target ion only" },
        { k: "Failure mode", v: "Fail-closed (no broad absorption)" }
      ],
      rows: [
        ["target_recoil_present", "bool", "[N]", "True when a coherent final ion matching the validated initial target was separated."],
        ["target_recoil_pdg", "int64", "[N]", "Signed ion PDG code of the separated coherent recoil target."],
        ["target_recoil_p4", "float32", "[N, 4]", "Generator-reported lab [E, px, py, pz] of the coherent recoil nucleus in GeV."],
        ["target_recoil_closure_delta", "float32", "[N, 4]", "Component-wise difference between generator recoil p4 and anonymous closure remnant p4."],
        ["target_recoil_matches_closure", "bool", "[N]", "True when every component agrees within 0.00005 GeV."]
      ],
      note: "Noncoherent target ions and non-target nuclear fragments are never absorbed by this policy and remain ordinary final-state particles."
    },
    truth_only: {
      path: "<split>/truth_only_not_for_training",
      summary: "Structurally isolated generator-internal truth (pre-FSI primary vertex hadrons and struck nucleon records) explicitly forbidden from training and observable evaluation.",
      meta: [
        { k: "Group attribute", v: "training_use = \"forbidden\"" },
        { k: "Definition", v: "nutmeg/data/truth_only.py" },
        { k: "Default on NUISFLAT", v: "Enabled (--include-truth-only)" },
        { k: "Loader policy", v: "Refused unless opt-in" }
      ],
      rows: [
        ["pre_fsi/pdg", "int64", "[N, M]", "Pre-FSI primary-vertex hadron PDG codes (GENIE GST pdgi analogue)."],
        ["pre_fsi/p4", "float32", "[N, M, 4]", "Pre-FSI primary-vertex lab four-vectors [E, px, py, pz] in GeV."],
        ["pre_fsi/mask", "bool", "[N, M]", "Active mask for valid pre-FSI entries."],
        ["pre_fsi/n_raw", "int64", "[N]", "Raw pre-FSI multiplicity before padding."],
        ["pre_fsi/valid", "bool", "[N]", "Record validity flag for pre-FSI primary-vertex extraction."],
        ["struck_nucleon/pdg", "int64", "[N]", "Struck nucleon or GENIE MEC cluster PDG code (GST hitnuc)."],
        ["struck_nucleon/p4", "float32", "[N, 4]", "Struck nucleon or cluster summed lab four-momentum [E, px, py, pz] in GeV."],
        ["struck_nucleon/count", "int8", "[N]", "Number of struck nucleons (0, 1, or 2) recorded for the primary vertex."]
      ],
      note: "Every subgroup carries training_use = \"forbidden\" and a description attribute. Standard training loaders refuse this path unless require_truth_only_opt_in is set explicitly."
    }
  };

  function safeNumber(val, fallback, minVal, maxVal) {
    var n = Number(val);
    if (!Number.isFinite(n)) return fallback;
    if (typeof minVal === "number" && n < minVal) n = minVal;
    if (typeof maxVal === "number" && n > maxVal) n = maxVal;
    return n;
  }

  function safeInt(val, fallback, minVal, maxVal) {
    return Math.round(safeNumber(val, fallback, minVal, maxVal));
  }

  function cleanToken(raw, fallback) {
    var s = String(raw || "").trim();
    if (!s) return fallback;
    return s.replace(/[\s"'`$;&|<>]/g, "");
  }

  function setSegmentedActive(buttons, activeAttr, activeVal) {
    buttons.forEach(function (btn) {
      var isAct = btn.getAttribute(activeAttr) === activeVal;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-pressed", String(isAct));
    });
  }

  function initToolsPage() {
    var cliRoot = document.getElementById("cli-builder");
    var channelsRoot = document.getElementById("channels");
    if (!cliRoot && !channelsRoot) return;

    /* Shared channel sync callback */
    var syncChannelUI = function () {};

    if (cliRoot) {
      var cliTabsEl = document.getElementById("cli-tabs");
      var syncBanner = document.getElementById("cli-channel-sync");

      /* --- Workflow 1: Sample events --- */
      var sampleModel = document.getElementById("sample-model");
      var sampleChannel = document.getElementById("sample-channel");
      var sampleWorld = document.getElementById("sample-world");
      var sampleEnergyModeBtns = Array.from(cliRoot.querySelectorAll("[data-sample-energy-mode]"));
      var sampleRangeWrap = document.getElementById("sample-energy-range-wrap");
      var sampleFixedWrap = document.getElementById("sample-energy-fixed-wrap");
      var sampleEmin = document.getElementById("sample-emin");
      var sampleEmax = document.getElementById("sample-emax");
      var sampleEfixed = document.getElementById("sample-efixed");
      var sampleEvents = document.getElementById("sample-events");
      var sampleSeed = document.getElementById("sample-seed");
      var sampleDevice = document.getElementById("sample-device");
      var sampleFormatBtns = Array.from(cliRoot.querySelectorAll("[data-sample-format]"));
      var sampleLoraWrap = document.getElementById("sample-lora-wrap");
      var sampleLora = document.getElementById("sample-lora");
      var outSampleCli = document.getElementById("out-sample-cli");
      var outSamplePy = document.getElementById("out-sample-py");
      var sampleNote = document.getElementById("sample-context-note");

      var sampleState = {
        energyMode: "uniform",
        format: "h5"
      };

      function syncSampleLoraControl() {
        if (!sampleLoraWrap || !sampleLora) return;
        var isLoraTune = sampleModel.value === "NUTMEG-Generator/nutmeg-m2-microboone-tune";
        sampleLoraWrap.hidden = !isLoraTune;
        sampleLora.disabled = !isLoraTune;
        if (!isLoraTune) {
          sampleLora.checked = false;
        }
      }

      function renderSample() {
        var rawModel = sampleModel.value;
        var parts = rawModel.split("::");
        var repoId = parts[0];
        var filename = parts.length > 1 ? parts[1] : "";
        var channel = sampleChannel.value || "nu14_Ar40";
        var world = sampleWorld.value || "0";
        var nEvents = safeInt(sampleEvents.value, 5000, 1, 10000000);
        var seed = sampleSeed ? safeInt(sampleSeed.value, 42, 0, 999999999) : 42;
        var device = sampleDevice.value || "auto";
        var ext = sampleState.format;
        var useLoraAdapter = Boolean(
          sampleLora && !sampleLora.disabled && sampleLora.checked
        );

        var isMono = sampleState.energyMode === "mono";
        sampleRangeWrap.hidden = isMono;
        sampleFixedWrap.hidden = !isMono;

        var eMin = safeNumber(sampleEmin.value, 0.2, 0.11, 49.9);
        var eMax = safeNumber(sampleEmax.value, 5.0, 0.12, 50.0);
        if (eMax <= eMin) {
          eMax = Number(Math.min(50.0, eMin + 0.2).toFixed(2));
        }
        var eFixed = safeNumber(sampleEfixed.value, 1.5, 0.11, 50.0);

        var outName = channel + "_events." + ext;
        var effectiveModel = useLoraAdapter
          ? "NUTMEG-Generator/nutmeg-m2-50gev"
          : repoId;
        var loraAdapterPath = "./models/m2_microboone_tune/lora_adapter_r10_bma.pt";

        var cliLines = [
          "nutmeg sample \\",
          "  --model " + effectiveModel + " \\"
        ];
        if (filename && !useLoraAdapter) {
          cliLines.push("  --filename " + filename + " \\");
        }
        if (useLoraAdapter) {
          cliLines.push("  --lora-adapter " + loraAdapterPath + " \\");
        }
        cliLines.push("  --channel " + channel + " \\");
        cliLines.push("  --world " + world + " \\");
        if (isMono) {
          cliLines.push("  --energy " + eFixed + " \\");
        } else {
          cliLines.push("  --energy-min " + eMin + " --energy-max " + eMax + " \\");
        }
        cliLines.push("  --events " + nEvents + " \\");
        if (seed !== 42) {
          cliLines.push("  --seed " + seed + " \\");
        }
        if (device !== "auto") {
          cliLines.push("  --device " + device + " \\");
        }
        cliLines.push("  --out " + outName);
        outSampleCli.textContent = cliLines.join("\n");

        var pyLines = [
          "from nutmeg.cli.sample import (",
          "    load_m2_generator,",
          "    sample_events,",
          ")",
          "",
          "gen = load_m2_generator(",
          '    "' + effectiveModel + '",',
          '    device="' + device + '",'
        ];
        if (filename && !useLoraAdapter) {
          pyLines.push('    filename="' + filename + '",');
        }
        if (useLoraAdapter) {
          pyLines.push("    lora_adapter=(");
          pyLines.push('        "' + loraAdapterPath + '"');
          pyLines.push("    ),");
        }
        pyLines.push(")");
        pyLines.push("events = sample_events(");
        pyLines.push("    gen,");
        pyLines.push('    channel="' + channel + '",');
        pyLines.push('    world="' + world + '",');
        pyLines.push("    n_events=" + nEvents + ",");
        if (isMono) {
          pyLines.push("    energy_gev=" + eFixed + ",");
        } else {
          pyLines.push("    energy_min=" + eMin + ",");
          pyLines.push("    energy_max=" + eMax + ",");
        }
        if (seed !== 42) {
          pyLines.push("    seed=" + seed + ",");
        }
        pyLines.push(")");
        pyLines.push("print(");
        pyLines.push("    f\"Valid: {events['valid_frac']:.4%}, \"");
        pyLines.push("    f\"max |dP_lab| = {events['max_dp_lab_gev']:.2e} GeV\"");
        pyLines.push(")");
        outSamplePy.textContent = pyLines.join("\n");

        if (sampleNote) {
          var chInfo = CHANNEL_DATA[channel];
          if (chInfo && chInfo.electron) {
            sampleNote.innerHTML = "<strong>Electron channel note:</strong> <code>" + channel + "</code> is registered in <code>nutmeg.m2.channels.CHANNELS</code> for electron-nucleus banks; published <code>nutmeg-m2-50gev</code> checkpoints ship the 18 default neutrino channels.";
          } else if (useLoraAdapter) {
            sampleNote.innerHTML = "Applies standalone <code>lora_adapter_r10_bma.pt</code> (688,693 params) once onto unadapted <code>nutmeg-m2-50gev</code> base weights. Uncheck to use the pre-merged <code>model.pt</code> default in <code>nutmeg-m2-microboone-tune</code>.";
          } else if (world === "adapted" && repoId.indexOf("microboone-tune") === -1) {
            sampleNote.innerHTML = "<strong>World selector note:</strong> <code>--world adapted</code> applies to tuned checkpoints such as <code>nutmeg-m2-microboone-tune</code>. Base checkpoints default to reference world <code>0</code>.";
          } else {
            sampleNote.innerHTML = "Uses EMA weights by default. Inspect all generator worlds in this checkpoint with <code>nutmeg sample --model " + effectiveModel + " --list-worlds</code>.";
          }
        }
      }

      sampleModel.addEventListener("change", function () {
        var isTuned = sampleModel.value.indexOf("microboone-tune") !== -1;
        if (isTuned) {
          sampleWorld.value = "adapted";
        } else if (sampleWorld.value === "adapted") {
          sampleWorld.value = "0";
        }
        syncSampleLoraControl();
        renderSample();
      });

      sampleChannel.addEventListener("change", function () {
        renderSample();
        syncChannelUI(sampleChannel.value, false);
      });

      [sampleWorld, sampleEmin, sampleEmax, sampleEfixed, sampleEvents, sampleSeed, sampleDevice, sampleLora].forEach(function (el) {
        if (el) el.addEventListener("input", renderSample);
        if (el) el.addEventListener("change", renderSample);
      });

      sampleEnergyModeBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          sampleState.energyMode = btn.getAttribute("data-sample-energy-mode");
          setSegmentedActive(sampleEnergyModeBtns, "data-sample-energy-mode", sampleState.energyMode);
          renderSample();
        });
      });

      sampleFormatBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          sampleState.format = btn.getAttribute("data-sample-format");
          setSegmentedActive(sampleFormatBtns, "data-sample-format", sampleState.format);
          renderSample();
        });
      });

      syncSampleLoraControl();
      renderSample();

      /* --- Workflow 2: Adapt to data --- */
      var adaptMode = document.getElementById("adapt-mode");
      var adaptRelease = document.getElementById("adapt-release");
      var adaptHoldout = document.getElementById("adapt-holdout");
      var adaptDevice = document.getElementById("adapt-device");
      var adaptDamping = document.getElementById("adapt-damping");
      var adaptRank = document.getElementById("adapt-rank");
      var adaptSteps = document.getElementById("adapt-steps");
      var adaptEvents = document.getElementById("adapt-events");
      var adaptNotice = document.getElementById("adapt-data-notice");
      var outAdaptCli = document.getElementById("out-adapt-cli");
      var outAdaptPy = document.getElementById("out-adapt-py");

      var DEFAULT_HOLDOUT_PARTNER = {
        t2k_nd280_cc0pi_stv: "minerva_le_cc0pi_stv",
        minerva_le_cc0pi_stv: "t2k_nd280_cc0pi_stv",
        microboone_cc0pi_np: "minerva_le_cc0pi_stv",
        microboone_cc_incl: "t2k_nd280_cc0pi_stv"
      };

      function syncHoldoutOptions() {
        var targetRel = adaptRelease.value || "t2k_nd280_cc0pi_stv";
        Array.from(adaptHoldout.options).forEach(function (opt) {
          opt.disabled = opt.value !== "none" && opt.value === targetRel;
        });
        if (adaptHoldout.value === targetRel) {
          adaptHoldout.value = DEFAULT_HOLDOUT_PARTNER[targetRel] || "none";
        }
      }

      function updateAdaptDataNotice(release, holdout) {
        if (!adaptNotice) return;
        var notes = [];
        var links = [];
        if (release === "microboone_cc0pi_np" || holdout === "microboone_cc0pi_np") {
          notes.push("Place <code>DataRelease.root</code> in <code>data/experimental/microboone_2609_40237/</code>.");
          links.push('<a class="inline-link" href="https://github.com/NUTMEG-Generator/nutmeg/blob/HEAD/data/experimental/microboone_2609_40237/README.md" target="_blank" rel="noopener">Setup README <span aria-hidden="true">&#8599;</span></a>');
        }
        if (release === "microboone_cc_incl" || holdout === "microboone_cc_incl") {
          notes.push("Place <code>cov.txt</code> and case-sensitive <code>Ac.txt</code> in <code>data/experimental/microboone_2402_19216/</code>.");
          links.push('<a class="inline-link" href="https://github.com/NUTMEG-Generator/nutmeg/blob/HEAD/data/experimental/microboone_2402_19216/readme.txt" target="_blank" rel="noopener">Setup readme.txt <span aria-hidden="true">&#8599;</span></a>');
        }
        if (notes.length) {
          adaptNotice.hidden = false;
          adaptNotice.innerHTML =
            "<span><strong>Data setup required:</strong> " + notes.join(" ") + "</span>" +
            '<span class="cluster-links">' + links.join("") + "</span>";
        } else {
          adaptNotice.hidden = true;
          adaptNotice.textContent = "";
        }
      }

      function renderAdapt() {
        syncHoldoutOptions();
        var mode = adaptMode.value || "lora";
        var release = adaptRelease.value || "t2k_nd280_cc0pi_stv";
        var holdout = adaptHoldout.value || "none";
        var device = adaptDevice ? (adaptDevice.value || "auto") : "auto";
        var damping = adaptDamping ? safeNumber(adaptDamping.value, 1.0, 0.01, 100.0) : 1.0;
        var rank = safeInt(adaptRank.value, 8, 1, 64);
        var steps = safeInt(adaptSteps.value, 8, 1, 100);
        var nEvents = safeInt(adaptEvents.value, 16384, 1024, 262144);
        var outDir = "./adapted_" + release;

        adaptRank.disabled = mode !== "lora";
        adaptSteps.disabled = mode === "zero-shot";
        if (adaptDamping) {
          adaptDamping.disabled = mode === "zero-shot";
        }

        updateAdaptDataNotice(release, holdout);

        var cliLines = [
          "nutmeg adapt run \\",
          "  --model NUTMEG-Generator/nutmeg-m2-50gev \\",
          "  --release " + release + " \\"
        ];
        if (holdout !== "none") {
          cliLines.push("  --holdout-release " + holdout + " \\");
        }
        cliLines.push("  --mode " + mode + " \\");
        if (mode === "lora") {
          cliLines.push("  --lora-rank " + rank + " \\");
        }
        if (mode !== "zero-shot") {
          cliLines.push("  --steps " + steps + " \\");
          cliLines.push("  --damping " + damping + " \\");
        }
        cliLines.push("  --n-events " + nEvents + " \\");
        if (device !== "auto") {
          cliLines.push("  --device " + device + " \\");
        }
        cliLines.push("  --out-dir " + outDir);
        outAdaptCli.textContent = cliLines.join("\n");

        var cfgLines = ['        mode="' + mode + '",'];
        if (mode === "lora") {
          cfgLines.push("        lora_rank=" + rank + ",");
        }
        if (mode !== "zero-shot") {
          cfgLines.push("        steps=" + steps + ",");
          cfgLines.push("        damping=" + damping + ",");
        }
        cfgLines.push("        n_events=" + nEvents + ",");
        if (device !== "auto") {
          cfgLines.push('        device="' + device + '",');
        }

        var pyLines = [
          "from nutmeg.adapt import (",
          "    AdaptationConfig,",
          "    adapt_to_experimental_release,",
          ")",
          "",
          "result = adapt_to_experimental_release(",
          '    "NUTMEG-Generator/nutmeg-m2-50gev",',
          '    "' + release + '",'
        ];
        if (holdout !== "none") {
          pyLines.push('    holdout_releases=["' + holdout + '"],');
        }
        pyLines.push("    config=AdaptationConfig(");
        pyLines = pyLines.concat(cfgLines);
        pyLines.push("    ),");
        pyLines.push('    out_dir="' + outDir + '",');
        pyLines.push(")");
        pyLines.push("print(result.summary_dict())");
        outAdaptPy.textContent = pyLines.join("\n");
      }

      [adaptMode, adaptRelease, adaptHoldout, adaptDevice, adaptDamping, adaptRank, adaptSteps, adaptEvents].forEach(function (el) {
        if (el) el.addEventListener("input", renderAdapt);
        if (el) el.addEventListener("change", renderAdapt);
      });
      renderAdapt();

      /* --- Workflow 3: Download models --- */
      var dlModel = document.getElementById("dl-model");
      var dlFile = document.getElementById("dl-file");
      var dlRevision = document.getElementById("dl-revision");
      var dlLocalDir = document.getElementById("dl-local-dir");
      var dlSha256 = document.getElementById("dl-sha256");
      var outDlCli = document.getElementById("out-dl-cli");
      var outDlPy = document.getElementById("out-dl-py");

      var defaultDirs = {
        "NUTMEG-Generator/nutmeg-m2-50gev": "./models/m2_50gev",
        "NUTMEG-Generator/nutmeg-m2-microboone-tune": "./models/m2_microboone_tune"
      };

      function syncDownloadFileOptions() {
        var isMicroboone = dlModel.value === "NUTMEG-Generator/nutmeg-m2-microboone-tune";
        Array.from(dlFile.options).forEach(function (opt) {
          if (opt.value !== "") {
            opt.disabled = !isMicroboone;
          }
        });
        if (!isMicroboone && dlFile.value !== "") {
          dlFile.value = "";
        }
      }

      function renderDownload() {
        var repo = dlModel.value;
        var file = dlFile.value;
        var rev = cleanToken(dlRevision.value, "main");
        var localDir = cleanToken(dlLocalDir.value, defaultDirs[repo] || "./models/nutmeg");
        var sha = dlSha256.checked;

        var cliParts = ["nutmeg download " + repo];
        if (file) cliParts.push("  --filename " + file);
        if (rev) cliParts.push("  --revision " + rev);
        if (localDir) cliParts.push("  --local-dir " + localDir);
        if (sha) cliParts.push("  --sha256");

        var cliText = cliParts.map(function (line, idx) {
          return idx < cliParts.length - 1 ? line + " \\" : line;
        }).join("\n");
        outDlCli.textContent = cliText;

        var isNpz = file && file.slice(-4) === ".npz";
        var lhs = isNpz ? "artifact_path, _" : "ckpt_path, worlds_path";
        var pyLines = [
          "from nutmeg.cli.hf import resolve_model_checkpoint",
          "",
          lhs + " = resolve_model_checkpoint(",
          '    "' + repo + '",'
        ];
        if (file) pyLines.push('    filename="' + file + '",');
        if (rev) pyLines.push('    revision="' + rev + '",');
        if (localDir) pyLines.push('    local_dir="' + localDir + '",');
        pyLines.push(")");
        if (isNpz) {
          pyLines.push('print("Artifact  :", artifact_path)');
        } else {
          pyLines.push('print("Checkpoint:", ckpt_path)');
          pyLines.push('print("Worlds    :", worlds_path)');
        }
        outDlPy.textContent = pyLines.join("\n");
      }

      dlModel.addEventListener("change", function () {
        var curDir = dlLocalDir.value.trim();
        if (curDir === "./models/m2_50gev" || curDir === "./models/m2_microboone_tune" || curDir === "") {
          dlLocalDir.value = defaultDirs[dlModel.value] || "./models/nutmeg";
        }
        syncDownloadFileOptions();
        renderDownload();
      });

      [dlFile, dlRevision, dlLocalDir, dlSha256].forEach(function (el) {
        if (el) el.addEventListener("input", renderDownload);
        if (el) el.addEventListener("change", renderDownload);
      });

      syncDownloadFileOptions();
      renderDownload();

      /* --- Workflow 4: Convert ROOT to H5 --- */
      var convTypeBtns = Array.from(cliRoot.querySelectorAll("[data-convert-type]"));
      var convPrefix = document.getElementById("conv-prefix");
      var convWorkers = document.getElementById("conv-workers");
      var convRate = document.getElementById("conv-rate");
      var outConvTitle = document.getElementById("out-conv-title");
      var outConvCli = document.getElementById("out-conv-cli");
      var outConvVerify = document.getElementById("out-conv-verify");
      var convNote = document.getElementById("conv-context-note");

      var convState = { type: "gst" };

      function renderConvert() {
        var isGst = convState.type === "gst";
        var prefix = cleanToken(convPrefix.value, "numu_ar40");
        var workers = safeInt(convWorkers.value, 4, 1, 64);
        var rateMode = convRate.value || "auto";

        convRate.disabled = isGst;

        if (isGst) {
          outConvTitle.textContent = "bash (nutmeg convert-gst)";
          outConvCli.textContent = [
            "nutmeg convert-gst \\",
            "  --input-dir ./root_inputs/" + prefix + " \\",
            "  --output-dir ./h5_v2/" + prefix + " \\",
            "  --prefix " + prefix + " \\",
            "  --target-events-per-shard 500000 \\",
            "  --workers " + workers
          ].join("\n");
          convNote.innerHTML = "Outputs LZF-compressed stamped <code>gst_event_shard</code> v2.0.0 shards with embedded 545-particle PDG signatures and coherent target recoil separation.";
        } else {
          outConvTitle.textContent = "bash (nutmeg convert-nuisflat)";
          outConvCli.textContent = [
            "nutmeg convert-nuisflat \\",
            "  --input-dir ./nuisflat_inputs/" + prefix + " \\",
            "  --output-dir ./h5_v2/" + prefix + " \\",
            "  --prefix " + prefix + " \\",
            "  --nuisflat-rate " + rateMode + " \\",
            "  --split-mode event \\",
            "  --workers " + workers
          ].join("\n");
          convNote.innerHTML = "Converts NuWro, NEUT, GiBUU, and GENIE NUISANCE flat trees into stamped <code>gst_event_shard</code> v2.0.0 shards, isolating pre-FSI truth under <code>truth_only_not_for_training/</code> and filtering INCL++ pseudo-remnants (PDG 999990010).";
        }

        outConvVerify.textContent = [
          "nutmeg h5-contract \\",
          "  ./h5_v2/" + prefix + "/train/" + prefix + "_train_0000.h5",
          "",
          "# Audit the complete output shard tree",
          "python scripts/audit_h5_tree.py ./h5_v2/" + prefix + " \\",
          "  --output audit.json --workers " + workers
        ].join("\n");
      }

      convTypeBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          convState.type = btn.getAttribute("data-convert-type");
          setSegmentedActive(convTypeBtns, "data-convert-type", convState.type);
          renderConvert();
        });
      });

      [convPrefix, convWorkers, convRate].forEach(function (el) {
        if (el) el.addEventListener("input", renderConvert);
        if (el) el.addEventListener("change", renderConvert);
      });
      renderConvert();

      /* --- Workflow 5: Zero-PyTorch UQ --- */
      var uqBundle = document.getElementById("uq-bundle");
      var uqClBtns = Array.from(cliRoot.querySelectorAll("[data-uq-level]"));
      var uqFluxShift = document.getElementById("uq-flux-shift");
      var outUqPy = document.getElementById("out-uq-py");
      var outUqCli = document.getElementById("out-uq-cli");

      var uqState = { level: "0.90" };

      function renderUq() {
        var bundleFile = uqBundle.value || "jvp_release_112d.npz";
        var eventsFile = bundleFile === "jvp_release_112d_full.npz"
          ? "uq_central_events_full.npz"
          : "uq_central_events_lora.npz";
        var level = uqState.level;
        var pct = level === "0.68" ? "68%" : "90%";
        var useFlux = uqFluxShift.checked;

        var pyLines = [
          "import numpy as np",
          "from nutmeg.uq.jvp_release import UQReleaseBundle",
          "",
          "bundle = UQReleaseBundle.load(",
          '    "./uq_bundles/' + bundleFile + '"',
          ")",
          'ev = np.load("./uq_bundles/' + eventsFile + '")',
          "",
          "# Build [N_events, N_bins] indicators for custom CC mu- bins",
          'is_cc = (ev["final_pdg"][:, 0] == 13) & ev["final_mask"][:, 0]',
          'p_mu = np.linalg.norm(ev["final_p4"][:, 0, 1:4], axis=-1)',
          "edges = np.array([0.2, 0.5, 1.0, 2.0, 5.0])",
          "idx = np.digitize(p_mu, edges) - 1",
          "bin_indicators = (",
          "    is_cc[:, None]",
          "    & (idx[:, None] == np.arange(len(edges) - 1))",
          ").astype(np.float64)",
          ""
        ];
        if (useFlux) {
          pyLines.push("# Optional [N_events] ratio Phi_new(E_nu) / Phi_ref(E_nu)");
          pyLines.push("flux_ratio = phi_new / np.maximum(phi_ref, 1e-30)");
          pyLines.push("");
        }
        pyLines.push("res = bundle.evaluate_custom_observable(");
        pyLines.push("    bin_indicators,");
        if (useFlux) {
          pyLines.push("    flux_ratio=flux_ratio,");
        }
        pyLines.push("    level=" + level + ",");
        pyLines.push(")");
        pyLines.push('print("Central prediction :", res.central)');
        pyLines.push('print("' + pct + ' total bounds   :", res.tot_lo, res.tot_hi)');
        pyLines.push('print("Joint SPD cov shape:", res.cov_tot.shape)');
        pyLines.push('print("Low ESS warning    :", res.low_ess_warning)');
        outUqPy.textContent = pyLines.join("\n");

        outUqCli.textContent = [
          "nutmeg download NUTMEG-Generator/nutmeg-m2-microboone-tune \\",
          "  --filename " + bundleFile + " \\",
          "  --local-dir ./uq_bundles --sha256",
          "",
          "nutmeg download NUTMEG-Generator/nutmeg-m2-microboone-tune \\",
          "  --filename " + eventsFile + " \\",
          "  --local-dir ./uq_bundles --sha256",
          "",
          "nutmeg check-defaults uq eval --print-profile"
        ].join("\n");
      }

      uqBundle.addEventListener("change", renderUq);
      uqFluxShift.addEventListener("change", renderUq);
      uqClBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          uqState.level = btn.getAttribute("data-uq-level");
          setSegmentedActive(uqClBtns, "data-uq-level", uqState.level);
          renderUq();
        });
      });
      renderUq();

      /* Expose bridge for channel matrix clicks */
      syncChannelUI = function (code, fromMatrix) {
        var info = CHANNEL_DATA[code];
        if (!info) return;

        if (channelsRoot) {
          var cells = channelsRoot.querySelectorAll(".channel-cell");
          cells.forEach(function (cell) {
            var active = cell.getAttribute("data-channel") === code;
            cell.classList.toggle("is-selected", active);
            cell.setAttribute("aria-pressed", String(active));
          });

          var rTitle = document.getElementById("channel-readout-title");
          var rDetail = document.getElementById("channel-readout-detail");
          if (rTitle) {
            rTitle.textContent = "Selected: " + info.code + " (" + info.eq + ")";
          }
          if (rDetail) {
            var supportText = info.electron
              ? "Registered electron scattering channel (CHANNELS)"
              : "Support: 0.11 to 50.0 GeV (flagship M2)";
            rDetail.textContent =
              "Projectile PDG " + info.projPdg +
              " | Target PDG " + info.targetPdg +
              " (A=" + info.A + ", Z=" + info.Z + ", m_gs = " + info.mass + " GeV)" +
              " | Policy: " + info.policy +
              " | " + supportText;
          }
        }

        if (fromMatrix) {
          if (sampleChannel.value !== code) {
            sampleChannel.value = code;
          }
          /* Ensure Sample events tab is active */
          var sampleTab = document.getElementById("wf-tab-sample");
          if (sampleTab && sampleTab.getAttribute("aria-selected") !== "true") {
            sampleTab.click();
          }
          renderSample();

          if (syncBanner) {
            syncBanner.hidden = false;
            syncBanner.innerHTML =
              "<span>Loaded <code>" + info.code + "</code> (" + info.eq + ") into Sample events CLI and Python builders.</span>" +
              '<a class="inline-link" href="#channels">Return to channel matrix <span aria-hidden="true">&#8595;</span></a>';
          }

          var prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
          if (cliTabsEl) {
            cliTabsEl.scrollIntoView({ behavior: prefersReduced ? "auto" : "smooth", block: "start" });
          }
        }
      };

      /* Deep-linkable CLI workbench URL params (?workflow=adapt&release=...&channel=...) */
      (function applyUrlParams() {
        if (!window.URLSearchParams) return;
        var params = new URLSearchParams(window.location.search);
        var wf = (params.get("workflow") || "").trim().toLowerCase();
        var rel = (params.get("release") || "").trim();
        var ch = (params.get("channel") || "").trim();
        var modelParam = (params.get("model") || "").trim();

        if (modelParam && sampleModel) {
          var hasModel = Array.from(sampleModel.options).some(function (opt) {
            return opt.value === modelParam;
          });
          if (hasModel) {
            sampleModel.value = modelParam;
            syncSampleLoraControl();
            renderSample();
          }
        }

        if (ch && CHANNEL_DATA[ch]) {
          sampleChannel.value = ch;
          syncChannelUI(ch, false);
          renderSample();
        }

        var loadedRel = false;
        if (rel && adaptRelease) {
          var hasRel = Array.from(adaptRelease.options).some(function (opt) {
            return opt.value === rel;
          });
          if (hasRel) {
            adaptRelease.value = rel;
            renderAdapt();
            loadedRel = true;
            if (!wf) wf = "adapt";
          }
        }

        var validTabs = {
          sample: "wf-tab-sample",
          adapt: "wf-tab-adapt",
          download: "wf-tab-download",
          convert: "wf-tab-convert",
          uq: "wf-tab-uq"
        };
        if (wf && validTabs[wf]) {
          var targetTab = document.getElementById(validTabs[wf]);
          if (targetTab) {
            targetTab.click();
          }
        }

        if (syncBanner && loadedRel && wf === "adapt") {
          syncBanner.hidden = false;
          syncBanner.innerHTML =
            "<span>Pre-loaded <code>" + rel + "</code> in the Adapt to data CLI and Python builders.</span>" +
            '<a class="inline-link" href="community.html#data-releases">Back to data releases <span aria-hidden="true">&#8594;</span></a>';
        } else if (syncBanner && ch && CHANNEL_DATA[ch] && (!wf || wf === "sample")) {
          syncBanner.hidden = false;
          syncBanner.innerHTML =
            "<span>Pre-loaded channel <code>" + ch + "</code> (" + CHANNEL_DATA[ch].eq + ") in Sample events.</span>" +
            '<a class="inline-link" href="#channels">Inspect channel matrix <span aria-hidden="true">&#8595;</span></a>';
        }
      })();
    }

    if (channelsRoot) {
      var channelBtns = Array.from(channelsRoot.querySelectorAll(".channel-cell"));
      channelBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          var code = btn.getAttribute("data-channel");
          syncChannelUI(code, true);
        });
      });
    }
  }

  function initClusterInstallers() {
    var root = document.getElementById("clusters");
    if (!root) return;

    var installerBtns = Array.from(root.querySelectorAll("[data-cluster-installer]"));
    var macTitle = document.getElementById("title-plat-macos");
    var macCode = document.getElementById("code-plat-macos");
    var cudaTitle = document.getElementById("title-plat-cuda");
    var cudaCode = document.getElementById("code-plat-cuda");
    if (!installerBtns.length || !macCode || !cudaCode) return;

    var SNIPPETS = {
      uv: {
        macTitle: "bash (macOS 13+ Apple Silicon or Intel with uv)",
        macCode: [
          "git clone https://github.com/NUTMEG-Generator/nutmeg.git",
          "cd nutmeg",
          "uv venv --python 3.12",
          "source .venv/bin/activate",
          'uv pip install -e ".[dev]"',
          "",
          "# 60-second offline verification (environment, synthetic M2 + Born + UQ smoke, CPU adapt demo)",
          "nutmeg info && python examples/smoke_synthetic_m2.py && nutmeg adapt demo",
          "",
          "# Optional: hybrid Apple Silicon MPS neural forward pass with exact FP64 CPU closure",
          "nutmeg sample --model NUTMEG-Generator/nutmeg-m2-50gev \\",
          "  --channel nu14_Ar40 --device mps --events 2000 --out ar40_mps.h5"
        ].join("\n"),
        cudaTitle: "bash (Linux x86_64 or aarch64 with NVIDIA CUDA 12.x and uv)",
        cudaCode: [
          "git clone https://github.com/NUTMEG-Generator/nutmeg.git",
          "cd nutmeg",
          "uv venv --python 3.12",
          "source .venv/bin/activate",
          "uv pip install torch --index-url https://download.pytorch.org/whl/cu124",
          'uv pip install -e ".[dev]"',
          "",
          "# 60-second offline verification + CUDA architecture check",
          "nutmeg info && python examples/smoke_synthetic_m2.py && nutmeg adapt demo",
          "python scripts/check_cuda_runtime.py",
          "",
          "# High-throughput 4-GPU DDP training with exact fast tier and Born T1 regularization",
          "M2_FAST_TIER=exact HDF5_USE_FILE_LOCKING=FALSE \\",
          "torchrun --standalone --nproc_per_node=4 \\",
          "  -m nutmeg.m2.trainer \\",
          "  --data-dir /path/to/m2_shards \\",
          "  --run-dir ./runs/my_m2_run \\",
          "  --k-backbone base \\",
          "  --updates 100000 \\",
          "  --global-batch 8192 \\",
          "  --microbatch 1024 \\",
          "  --theory-penalty-mode t1"
        ].join("\n")
      },
      pip: {
        macTitle: "bash (macOS 13+ Apple Silicon or Intel with venv + pip)",
        macCode: [
          "git clone https://github.com/NUTMEG-Generator/nutmeg.git",
          "cd nutmeg",
          "python3.12 -m venv .venv",
          "source .venv/bin/activate",
          "pip install --upgrade pip",
          'pip install -e ".[dev]"',
          "",
          "# 60-second offline verification (environment, synthetic M2 + Born + UQ smoke, CPU adapt demo)",
          "nutmeg info && python examples/smoke_synthetic_m2.py && nutmeg adapt demo",
          "",
          "# Optional: hybrid Apple Silicon MPS neural forward pass with exact FP64 CPU closure",
          "nutmeg sample --model NUTMEG-Generator/nutmeg-m2-50gev \\",
          "  --channel nu14_Ar40 --device mps --events 2000 --out ar40_mps.h5"
        ].join("\n"),
        cudaTitle: "bash (Linux x86_64 or aarch64 with NVIDIA CUDA 12.x and venv + pip)",
        cudaCode: [
          "git clone https://github.com/NUTMEG-Generator/nutmeg.git",
          "cd nutmeg",
          "python3.12 -m venv .venv",
          "source .venv/bin/activate",
          "pip install --upgrade pip",
          "pip install torch --index-url https://download.pytorch.org/whl/cu124",
          'pip install -e ".[dev]"',
          "",
          "# 60-second offline verification + CUDA architecture check",
          "nutmeg info && python examples/smoke_synthetic_m2.py && nutmeg adapt demo",
          "python scripts/check_cuda_runtime.py",
          "",
          "# High-throughput 4-GPU DDP training with exact fast tier and Born T1 regularization",
          "M2_FAST_TIER=exact HDF5_USE_FILE_LOCKING=FALSE \\",
          "torchrun --standalone --nproc_per_node=4 \\",
          "  -m nutmeg.m2.trainer \\",
          "  --data-dir /path/to/m2_shards \\",
          "  --run-dir ./runs/my_m2_run \\",
          "  --k-backbone base \\",
          "  --updates 100000 \\",
          "  --global-batch 8192 \\",
          "  --microbatch 1024 \\",
          "  --theory-penalty-mode t1"
        ].join("\n")
      }
    };

    function applyInstaller(mode) {
      var spec = SNIPPETS[mode] || SNIPPETS.uv;
      setSegmentedActive(installerBtns, "data-cluster-installer", mode);
      if (macTitle) macTitle.textContent = spec.macTitle;
      macCode.textContent = spec.macCode;
      if (cudaTitle) cudaTitle.textContent = spec.cudaTitle;
      cudaCode.textContent = spec.cudaCode;
    }

    installerBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyInstaller(btn.getAttribute("data-cluster-installer"));
      });
    });

    applyInstaller("uv");
  }

  function initHdf5SchemaBrowser() {
    var root = document.getElementById("hdf5-schema");
    if (!root) return;

    var nodes = Array.from(root.querySelectorAll("[data-schema-group]"));
    var detailPanel = document.getElementById("schema-detail");
    var pathEl = document.getElementById("schema-detail-path");
    var summaryEl = document.getElementById("schema-detail-summary");
    var metaEl = document.getElementById("schema-detail-meta");
    var rowsEl = document.getElementById("schema-detail-rows");
    var noteEl = document.getElementById("schema-detail-note");
    if (!nodes.length || !pathEl || !rowsEl) return;

    function renderGroup(key, moveFocus) {
      var data = SCHEMA_GROUPS[key];
      if (!data) return;

      nodes.forEach(function (node) {
        var active = node.getAttribute("data-schema-group") === key;
        node.classList.toggle("is-active", active);
        node.setAttribute("aria-selected", String(active));
        node.setAttribute("tabindex", active ? "0" : "-1");
        if (active && detailPanel && node.id) {
          detailPanel.setAttribute("aria-labelledby", node.id);
        }
        if (active && moveFocus) {
          node.focus();
        }
      });

      pathEl.textContent = data.path;
      summaryEl.textContent = data.summary;

      metaEl.textContent = "";
      data.meta.forEach(function (item) {
        var wrap = document.createElement("div");
        var dt = document.createElement("dt");
        dt.textContent = item.k;
        var dd = document.createElement("dd");
        dd.textContent = item.v;
        wrap.appendChild(dt);
        wrap.appendChild(dd);
        metaEl.appendChild(wrap);
      });

      rowsEl.textContent = "";
      data.rows.forEach(function (row) {
        var tr = document.createElement("tr");
        var tdPath = document.createElement("td");
        tdPath.className = "mono";
        tdPath.textContent = row[0];
        var tdType = document.createElement("td");
        tdType.className = "mono";
        tdType.textContent = row[1];
        var tdShape = document.createElement("td");
        tdShape.className = "mono";
        tdShape.textContent = row[2];
        var tdDesc = document.createElement("td");
        tdDesc.textContent = row[3];

        tr.appendChild(tdPath);
        tr.appendChild(tdType);
        tr.appendChild(tdShape);
        tr.appendChild(tdDesc);
        rowsEl.appendChild(tr);
      });

      noteEl.textContent = data.note;
    }

    nodes.forEach(function (node, idx) {
      node.addEventListener("click", function () {
        renderGroup(node.getAttribute("data-schema-group"), false);
      });

      node.addEventListener("keydown", function (e) {
        var nextIdx = -1;
        if (e.key === "ArrowDown" || e.key === "ArrowRight") {
          nextIdx = (idx + 1) % nodes.length;
        } else if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
          nextIdx = (idx - 1 + nodes.length) % nodes.length;
        } else if (e.key === "Home") {
          nextIdx = 0;
        } else if (e.key === "End") {
          nextIdx = nodes.length - 1;
        }
        if (nextIdx >= 0) {
          e.preventDefault();
          renderGroup(nodes[nextIdx].getAttribute("data-schema-group"), true);
        }
      });
    });

    renderGroup("root", false);
  }

  function initReleaseRegistry() {
    var root = document.getElementById("data-releases");
    if (!root) return;

    var filterBtns = Array.from(root.querySelectorAll("[data-release-filter]"));
    var rows = Array.from(root.querySelectorAll("#release-registry-body tr[data-release-category]"));
    var countEl = document.getElementById("release-filter-count");
    if (!filterBtns.length || !rows.length) return;

    function applyFilter(filterKey) {
      setSegmentedActive(filterBtns, "data-release-filter", filterKey);
      var visible = 0;
      rows.forEach(function (row) {
        var cat = row.getAttribute("data-release-category");
        var show = filterKey === "all" || cat === filterKey;
        row.hidden = !show;
        if (show) visible += 1;
      });
      if (countEl) {
        countEl.textContent = "Showing " + visible + " of " + rows.length + " releases";
      }
    }

    filterBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyFilter(btn.getAttribute("data-release-filter"));
      });
    });

    applyFilter("all");
  }

  function initCitationGenerator() {
    var root = document.getElementById("citation");
    if (!root) return;

    var formatBtns = Array.from(root.querySelectorAll("[data-citation-format]"));
    var provSelect = document.getElementById("citation-provenance");
    var revInput = document.getElementById("citation-revision");
    var ubooneWrap = document.getElementById("citation-uboone-wrap");
    var ubooneCheck = document.getElementById("citation-bundle-uboone");
    var downloadBtn = document.getElementById("citation-download-btn");
    var titleEl = document.getElementById("citation-panel-title");
    var outputEl = document.getElementById("citation-output");
    if (!formatBtns.length || !provSelect || !outputEl) return;

    var state = { format: "bibtex" };

    var PROVENANCE = {
      software: {
        label: "nutmeg-generator v0.1.0",
        bibtexKey: "barham_alzas_2026_nutmeg",
        bibtexNote: "Pretrained models and UQ bundles: https://huggingface.co/NUTMEG-Generator",
        cffUrl: "https://huggingface.co/NUTMEG-Generator",
        cffDesc: "",
        plainSuffix: "Repository: https://github.com/NUTMEG-Generator/nutmeg (Model Hub: https://huggingface.co/NUTMEG-Generator).",
        isMicroboone: false
      },
      "m2-50gev": {
        label: "nutmeg-m2-50gev (step 80k EMA)",
        bibtexKey: "barham_alzas_2026_nutmeg_m2_50gev",
        bibtexNote: "Model checkpoint: NUTMEG-Generator/nutmeg-m2-50gev (step 80,000 EMA, 0.11 to 50.0 GeV, slot_cap=120, QMAX=60.0 GeV), https://huggingface.co/NUTMEG-Generator/nutmeg-m2-50gev",
        cffUrl: "https://huggingface.co/NUTMEG-Generator/nutmeg-m2-50gev",
        cffDesc: "Includes checkpoint provenance NUTMEG-Generator/nutmeg-m2-50gev (step 80,000 EMA weights, 0.11 to 50.0 GeV, 18 channels, 16-world z manifold)",
        plainSuffix: "Model checkpoint: NUTMEG-Generator/nutmeg-m2-50gev (step 80,000 EMA, 0.11 to 50.0 GeV), https://huggingface.co/NUTMEG-Generator/nutmeg-m2-50gev.",
        isMicroboone: false
      },
      "microboone-lora": {
        label: "nutmeg-m2-microboone-tune (p2_bma_lora)",
        bibtexKey: "barham_alzas_2026_nutmeg_uboone_lora",
        bibtexNote: "Model checkpoint: NUTMEG-Generator/nutmeg-m2-microboone-tune (R10_full + p2_bma_lora EMA-merged model.pt, 688,693 LoRA params, jvp_release_112d.npz), https://huggingface.co/NUTMEG-Generator/nutmeg-m2-microboone-tune",
        cffUrl: "https://huggingface.co/NUTMEG-Generator/nutmeg-m2-microboone-tune",
        cffDesc: "Includes checkpoint provenance NUTMEG-Generator/nutmeg-m2-microboone-tune (R10_full + p2_bma_lora EMA-merged model.pt and 112D jvp_release_112d.npz)",
        plainSuffix: "Model checkpoint: NUTMEG-Generator/nutmeg-m2-microboone-tune (p2_bma_lora EMA-merged model.pt + jvp_release_112d.npz), https://huggingface.co/NUTMEG-Generator/nutmeg-m2-microboone-tune.",
        isMicroboone: true
      },
      "microboone-full": {
        label: "nutmeg-m2-microboone-tune (p2_bma_full)",
        bibtexKey: "barham_alzas_2026_nutmeg_uboone_full",
        bibtexNote: "Model checkpoint: NUTMEG-Generator/nutmeg-m2-microboone-tune (R10_full + p2_bma_full model_r10_bma_full.pt, jvp_release_112d_full.npz), https://huggingface.co/NUTMEG-Generator/nutmeg-m2-microboone-tune",
        cffUrl: "https://huggingface.co/NUTMEG-Generator/nutmeg-m2-microboone-tune",
        cffDesc: "Includes checkpoint provenance NUTMEG-Generator/nutmeg-m2-microboone-tune (R10_full + p2_bma_full model_r10_bma_full.pt and 112D jvp_release_112d_full.npz)",
        plainSuffix: "Model checkpoint: NUTMEG-Generator/nutmeg-m2-microboone-tune (p2_bma_full model_r10_bma_full.pt + jvp_release_112d_full.npz), https://huggingface.co/NUTMEG-Generator/nutmeg-m2-microboone-tune.",
        isMicroboone: true
      }
    };

    var UBOONE_BIBTEX = [
      "",
      "@article{microboone_2024_cc_incl,",
      "  author        = {{MicroBooNE Collaboration}},",
      "  title         = {First simultaneous measurement of differential muon-neutrino charged-current cross sections on argon for final states with and without protons using MicroBooNE data},",
      "  journal       = {Phys. Rev. D},",
      "  volume        = {110},",
      "  pages         = {013006},",
      "  year          = {2024},",
      "  eprint        = {2402.19216},",
      "  archivePrefix = {arXiv},",
      "  primaryClass  = {hep-ex}",
      "}",
      "",
      "@article{microboone_2026_cc0pi_np,",
      "  author        = {{MicroBooNE Collaboration}},",
      "  title         = {First double-differential cross-section measurements in proton multiplicity and kinematics for mesonless muon-neutrino charged-current interactions on argon using the MicroBooNE detector},",
      "  year          = {2026},",
      "  eprint        = {2609.40237},",
      "  archivePrefix = {arXiv},",
      "  primaryClass  = {hep-ex}",
      "}"
    ].join("\n");

    var UBOONE_CFF_REFS = [
      "references:",
      "  - type: article",
      '    title: "First simultaneous measurement of differential muon-neutrino charged-current cross sections on argon for final states with and without protons using MicroBooNE data"',
      "    authors:",
      '      - name: "MicroBooNE Collaboration"',
      '    journal: "Phys. Rev. D"',
      "    volume: 110",
      "    start: 13006",
      "    year: 2024",
      "    identifiers:",
      "      - type: other",
      '        value: "arXiv:2402.19216"',
      "  - type: article",
      '    title: "First double-differential cross-section measurements in proton multiplicity and kinematics for mesonless muon-neutrino charged-current interactions on argon using the MicroBooNE detector"',
      "    authors:",
      '      - name: "MicroBooNE Collaboration"',
      "    year: 2026",
      "    identifiers:",
      "      - type: other",
      '        value: "arXiv:2609.40237"'
    ];

    var UBOONE_PLAIN = [
      "",
      "Data releases used by nutmeg-m2-microboone-tune:",
      "- MicroBooNE Collaboration (2024). Phys. Rev. D 110, 013006, arXiv:2402.19216.",
      "- MicroBooNE Collaboration (2026). arXiv:2609.40237."
    ].join("\n");

    function renderCitation() {
      var provKey = provSelect.value || "software";
      var p = PROVENANCE[provKey] || PROVENANCE.software;
      var hasModel = provKey !== "software";

      if (revInput) {
        revInput.disabled = !hasModel;
      }
      if (ubooneWrap && ubooneCheck) {
        ubooneWrap.hidden = !p.isMicroboone;
        if (!p.isMicroboone) {
          ubooneCheck.checked = false;
        }
      }

      var rawRev = revInput && !revInput.disabled ? revInput.value.trim() : "";
      var cleanRev = rawRev ? cleanToken(rawRev, "") : "";
      var bundleUboone = Boolean(p.isMicroboone && ubooneCheck && ubooneCheck.checked);

      if (downloadBtn) {
        if (state.format === "bibtex") {
          downloadBtn.textContent = "Download .bib";
        } else if (state.format === "cff") {
          downloadBtn.textContent = "Download .cff";
        } else {
          downloadBtn.textContent = "Download .txt";
        }
      }

      if (state.format === "bibtex") {
        titleEl.textContent = "BibTeX (" + p.label + ")";
        var bibNote = p.bibtexNote + (cleanRev ? ", HF revision: " + cleanRev : "");
        var bibText = [
          "@software{" + p.bibtexKey + ",",
          "  author  = {Barham Alz{\\'a}s, Pablo and {NUTMEG Contributors}},",
          "  title   = {NUTMEG: A Neural Neutrino Event Generator},",
          "  version = {0.1.0},",
          "  year    = {2026},",
          "  license = {MIT},",
          "  url     = {https://github.com/NUTMEG-Generator/nutmeg},",
          "  note    = {" + bibNote + "}",
          "}"
        ].join("\n");
        if (bundleUboone) {
          bibText += "\n" + UBOONE_BIBTEX;
        }
        outputEl.textContent = bibText;
      } else if (state.format === "cff") {
        titleEl.textContent = "CITATION.cff (" + p.label + ")";
        var cffLines = [
          "cff-version: 1.2.0",
          'message: "If you use NUTMEG in your research, please cite this software and the specific model revision used."',
          'title: "NUTMEG: A Neural Neutrino Event Generator"',
          "type: software",
          "authors:",
          '  - family-names: "Barham Alz\u00e1s"',
          '    given-names: "Pablo"',
          'repository-code: "https://github.com/NUTMEG-Generator/nutmeg"',
          'url: "' + p.cffUrl + '"',
          "license: MIT",
          'version: "0.1.0"'
        ];
        if (p.cffDesc) {
          var absText = p.cffDesc + (cleanRev ? " at Hugging Face revision " + cleanRev : "") + ".";
          cffLines.push('abstract: "' + absText + '"');
        }
        cffLines = cffLines.concat([
          "keywords:",
          "  - neutrino physics",
          "  - event generator",
          "  - generative modeling",
          "  - uncertainty quantification",
          "  - high-energy physics"
        ]);
        if (bundleUboone) {
          cffLines = cffLines.concat(UBOONE_CFF_REFS);
        }
        outputEl.textContent = cffLines.join("\n");
      } else {
        titleEl.textContent = "Plain text (" + p.label + ")";
        var suffix = p.plainSuffix;
        if (cleanRev) {
          suffix = suffix.replace(/\.$/, "") + " (HF revision: " + cleanRev + ").";
        }
        var plainText =
          "Barham Alz\u00e1s, P., & NUTMEG Contributors (2026). " +
          "NUTMEG: A Neural Neutrino Event Generator (Version 0.1.0) [Computer software, MIT License]. " +
          suffix;
        if (bundleUboone) {
          plainText += "\n" + UBOONE_PLAIN;
        }
        outputEl.textContent = plainText;
      }
    }

    formatBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.format = btn.getAttribute("data-citation-format");
        setSegmentedActive(formatBtns, "data-citation-format", state.format);
        renderCitation();
      });
    });

    provSelect.addEventListener("change", renderCitation);
    if (revInput) {
      revInput.addEventListener("input", renderCitation);
      revInput.addEventListener("change", renderCitation);
    }
    if (ubooneCheck) {
      ubooneCheck.addEventListener("change", renderCitation);
    }

    if (downloadBtn) {
      downloadBtn.addEventListener("click", function () {
        var content = (outputEl.textContent || "").trim() + "\n";
        var fileMeta = {
          bibtex: { name: "nutmeg.bib", mime: "application/x-bibtex;charset=utf-8" },
          cff: { name: "CITATION.cff", mime: "text/yaml;charset=utf-8" },
          plain: { name: "nutmeg-citation.txt", mime: "text/plain;charset=utf-8" }
        }[state.format] || { name: "nutmeg.bib", mime: "text/plain;charset=utf-8" };

        var blob = new Blob([content], { type: fileMeta.mime });
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = fileMeta.name;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(function () {
          URL.revokeObjectURL(url);
        }, 1000);
      });
    }

    renderCitation();
  }

  function initBrandKit() {
    var root = document.getElementById("brand-kit");
    var showcase = document.getElementById("brand-showcase");
    if (!root || !showcase) return;

    var themeBtns = Array.from(root.querySelectorAll("[data-brand-theme]"));
    if (themeBtns.length) {
      function applyTheme(theme) {
        setSegmentedActive(themeBtns, "data-brand-theme", theme);
        showcase.setAttribute("data-brand-bg", theme);
      }

      themeBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          applyTheme(btn.getAttribute("data-brand-theme"));
        });
      });

      applyTheme("light");
    }

    var swatchBtns = Array.from(root.querySelectorAll(".swatch-btn[data-swatch-hex]"));
    swatchBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var hex = btn.getAttribute("data-swatch-hex") || "";
        var hexEl = btn.querySelector(".swatch-hex");
        if (!hex || !hexEl) return;

        var doCopy = window.NUTMEGCommon && typeof window.NUTMEGCommon.copyText === "function"
          ? window.NUTMEGCommon.copyText(hex)
          : (navigator.clipboard ? navigator.clipboard.writeText(hex) : Promise.reject(new Error("Clipboard unavailable")));

        doCopy.then(function () {
          btn.setAttribute("data-copied", "true");
          hexEl.textContent = "Copied " + hex;
          clearTimeout(btn._swatchTimer);
          btn._swatchTimer = setTimeout(function () {
            btn.removeAttribute("data-copied");
            hexEl.textContent = hex;
          }, 1600);
        }).catch(function () {
          hexEl.textContent = hex;
        });
      });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initToolsPage();
    initClusterInstallers();
    initHdf5SchemaBrowser();
    initReleaseRegistry();
    initCitationGenerator();
    initBrandKit();
  });
})();
