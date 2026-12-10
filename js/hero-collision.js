(function () {
  "use strict";

  var M_PROTON = 0.938272088;
  var M_NEUTRON = 0.939565420;
  var M_PI_CHG = 0.13957039;
  var M_PI_ZERO = 0.1349768;
  var M_MU = 0.1056583755;
  var M_E = 0.00051099895;

  var ELEMENTS = [
    "n", "H", "He", "Li", "Be", "B", "C", "N", "O", "F",
    "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca"
  ];

  var SUPERSCRIPTS = {
    "0": "\u2070", "1": "\u00b9", "2": "\u00b2", "3": "\u00b3", "4": "\u2074",
    "5": "\u2075", "6": "\u2076", "7": "\u2077", "8": "\u2078", "9": "\u2079"
  };

  function toSuperscript(num) {
    return String(num).split("").map(function (ch) {
      return SUPERSCRIPTS[ch] || ch;
    }).join("");
  }

  function nuclearMassGeV(Z, A) {
    if (A === 0 && Z === 0) return 0;
    if (A === 1 && Z === 1) return M_PROTON;
    if (A === 1 && Z === 0) return M_NEUTRON;
    if (A === 40 && Z === 18) return 37.215526;
    if (A === 12 && Z === 6) return 11.174863;
    if (A === 16 && Z === 8) return 14.895080;
    /* Bethe-Weizsacker semi-empirical mass formula (in MeV -> GeV) */
    var aV = 15.75, aS = 17.8, aC = 0.711, aA = 23.7, aP = 11.18;
    var delta = 0;
    if (A % 2 === 0) {
      delta = (Z % 2 === 0) ? (aP / Math.sqrt(A)) : (-aP / Math.sqrt(A));
    }
    var BMeV = aV * A
      - aS * Math.pow(A, 2 / 3)
      - aC * Z * (Z - 1) / Math.pow(A, 1 / 3)
      - aA * Math.pow(A - 2 * Z, 2) / A
      + delta;
    if (BMeV < 0) BMeV = 0;
    return Z * M_PROTON + (A - Z) * M_NEUTRON - BMeV * 0.001;
  }

  function nucleusLabel(Z, A) {
    if (A === 1 && Z === 1) return "p";
    if (A === 1 && Z === 0) return "n";
    var sym = ELEMENTS[Z] || ("Z" + Z);
    return toSuperscript(A) + sym;
  }

  var CHANNELS = {
    nu14_Ar40: {
      id: "nu14_Ar40",
      proj: "\u03bd\u03bc",
      tgt: "\u2074\u2070Ar",
      Z: 18, A: 40, M: 37.215526,
      lepSym: "\u03bc\u207b", lepM: M_MU, lepQ: -1,
      Lmu: 1, Le: 0, isAnti: false, rateScale: 1.00
    },
    "nu-14_Ar40": {
      id: "nu-14_Ar40",
      proj: "\u03bd\u0304\u03bc",
      tgt: "\u2074\u2070Ar",
      Z: 18, A: 40, M: 37.215526,
      lepSym: "\u03bc\u207a", lepM: M_MU, lepQ: 1,
      Lmu: -1, Le: 0, isAnti: true, rateScale: 1.00
    },
    nu12_Ar40: {
      id: "nu12_Ar40",
      proj: "\u03bde",
      tgt: "\u2074\u2070Ar",
      Z: 18, A: 40, M: 37.215526,
      lepSym: "e\u207b", lepM: M_E, lepQ: -1,
      Lmu: 0, Le: 1, isAnti: false, rateScale: 1.00
    },
    "nu-14_C12": {
      id: "nu-14_C12",
      proj: "\u03bd\u0304\u03bc",
      tgt: "\u00b9\u00b2C",
      Z: 6, A: 12, M: 11.174863,
      lepSym: "\u03bc\u207a", lepM: M_MU, lepQ: 1,
      Lmu: -1, Le: 0, isAnti: true, rateScale: 1.00
    },
    nu12_O16: {
      id: "nu12_O16",
      proj: "\u03bde",
      tgt: "\u00b9\u2076O",
      Z: 8, A: 16, M: 14.895080,
      lepSym: "e\u207b", lepM: M_E, lepQ: -1,
      Lmu: 0, Le: 1, isAnti: false, rateScale: 1.00
    },
    nu14_p: {
      id: "nu14_p",
      proj: "\u03bd\u03bc",
      tgt: "p",
      Z: 1, A: 1, M: M_PROTON,
      lepSym: "\u03bc\u207b", lepM: M_MU, lepQ: -1,
      Lmu: 1, Le: 0, isAnti: false, rateScale: 1.00
    }
  };

  var WORLDS = {
    genie_ha: {
      name: "GENIE G18_10a (hA)",
      sigmaMult: 1.00,
      fsiKick: 0.19,
      protonBias: 1.00,
      pionBias: 1.00,
      forwardBias: 1.00,
      llOffset: 0.0
    },
    genie_incl: {
      name: "GENIE G18_10c (INCL++)",
      sigmaMult: 1.02,
      fsiKick: 0.27,
      protonBias: 1.24,
      pionBias: 0.92,
      forwardBias: 0.96,
      llOffset: -0.35
    },
    nuwro_253: {
      name: "NuWro 25.3",
      sigmaMult: 0.98,
      fsiKick: 0.22,
      protonBias: 0.96,
      pionBias: 1.08,
      forwardBias: 1.07,
      llOffset: 0.18
    },
    neut_58: {
      name: "NEUT 5.8",
      sigmaMult: 0.97,
      fsiKick: 0.21,
      protonBias: 0.92,
      pionBias: 0.95,
      forwardBias: 1.04,
      llOffset: 0.11
    },
    gibuu_2025: {
      name: "GiBUU 2025",
      sigmaMult: 0.94,
      fsiKick: 0.16,
      protonBias: 0.84,
      pionBias: 0.87,
      forwardBias: 1.02,
      llOffset: 0.29
    },
    microboone_r10: {
      name: "MicroBooNE adapted",
      sigmaMult: 1.06,
      fsiKick: 0.23,
      protonBias: 1.12,
      pionBias: 0.94,
      forwardBias: 1.01,
      llOffset: -0.14
    }
  };

  var COLORS = {
    nu: "#60a5fa",
    lepton: "#ffc83d",
    proton: "#f87171",
    pion: "#4ade80",
    gamma: "#fde68a",
    neutron: "#94a3b8",
    remnant: "#2dd4bf"
  };

  /* Deterministic-capable PRNG for crisp reproducible samples */
  function createRng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6d2b79f5) >>> 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* Singularity-free exact float64 Lorentz boost from Q's rest frame into frame where cluster has 4-momentum Q */
  function lorentzBoost(p, Q, MQ) {
    var gamma = Q[0] / MQ;
    var ux = Q[1] / MQ;
    var uy = Q[2] / MQ;
    var uz = Q[3] / MQ;
    var pDotU = p[1] * ux + p[2] * uy + p[3] * uz;
    var factor = pDotU / (gamma + 1.0) + p[0];
    return [
      gamma * p[0] + pDotU,
      p[1] + factor * ux,
      p[2] + factor * uy,
      p[3] + factor * uz
    ];
  }

  /* Two-body breakup momentum in parent rest frame */
  function kallenMomentum(M, m1, m2) {
    var s = M * M;
    var a = s - (m1 + m2) * (m1 + m2);
    var b = s - (m1 - m2) * (m1 - m2);
    if (a <= 0 || b <= 0) return 0;
    return Math.sqrt(a * b) / (2.0 * M);
  }

  /* Cancellation-resistant invariant mass and on-shell residual */
  function invMass(p) {
    var pMag = Math.hypot(p[1], p[2], p[3]);
    var m2 = (p[0] - pMag) * (p[0] + pMag);
    return Math.sqrt(Math.max(m2, 0));
  }

  function onShellResidual(p, mTarget) {
    var pMag = Math.hypot(p[1], p[2], p[3]);
    if (mTarget === 0) {
      return Math.abs(p[0] - pMag);
    }
    var m2 = (p[0] - pMag) * (p[0] + pMag);
    var mCalc = Math.sqrt(Math.max(m2, 0));
    return Math.abs(mCalc - mTarget);
  }

  function sampleForwardCos(rng, concentration) {
    /* Truncated exponential on [-1, 1] peaked near +1 */
    var u = rng();
    var c = Math.max(0.2, concentration);
    var val = 1.0 + Math.log(1.0 - u * (1.0 - Math.exp(-2.0 * c))) / c;
    return Math.max(-0.999, Math.min(0.999, val));
  }

  function estimateCrossSection(ch, world, enu) {
    /* Inclusive (CC + NC) cross section in 10^-38 cm^2 / target.
     * Scales by full mass number A with realistic PDG isospin weighting
     * and exact high-E lepton-flavor universality (threshold difference purely from lepM). */
    var N = ch.A - ch.Z;
    var isoFactor = ch.isAnti
      ? (1.30 * ch.Z + 0.70 * N) / ch.A
      : (0.70 * ch.Z + 1.30 * N) / ch.A;
    var slope = ch.isAnti ? 0.455 : 0.825;
    var lowE = ch.isAnti ? 0.08 : 0.14;

    if (ch.A === 1 && ch.Z === 1) {
      var ncPart = 0.15 * enu * (1.0 - Math.exp(-enu / 0.35));
      var ccThresh = ch.lepM + M_PI_CHG;
      var ccEff = Math.max(enu - ccThresh, 0.0);
      var ccTurn = ccEff > 0 ? (1.0 - Math.exp(-ccEff / 0.55)) : 0.0;
      var ccPart = Math.max(0.0, (slope * isoFactor - 0.15) * enu + lowE * isoFactor * Math.sqrt(enu)) * ccTurn;
      return (ncPart + ccPart) * ch.rateScale * world.sigmaMult;
    }

    var effE = Math.max(enu - ch.lepM - 0.02, 0.005);
    var turnOn = 1.0 - Math.exp(-effE / 0.42);
    var perNucleon = (slope * enu + lowE * Math.sqrt(enu)) * turnOn;
    return perNucleon * ch.A * isoFactor * ch.rateScale * world.sigmaMult;
  }

  function selectComposition(ch, world, enu, rng) {
    /* Free proton special physics: CC requires RES/DIS (e.g. mu- + p + pi+) above 0.29 GeV */
    if (ch.A === 1 && ch.Z === 1) {
      if (enu < 0.30) {
        return {
          mode: "NC elastic",
          particles: [
            { sym: ch.proj, kind: "nu", m: 0, q: 0, b: 0, lmu: ch.Lmu, le: ch.Le, forward: 1.5 },
            { sym: "p", kind: "proton", m: M_PROTON, q: 1, b: 1, lmu: 0, le: 0, forward: 0.6 }
          ],
          remnant: null
        };
      }
      var listP = [
        { sym: ch.lepSym, kind: "lepton", m: ch.lepM, q: ch.lepQ, b: 0, lmu: ch.Lmu, le: ch.Le, forward: 3.5 * world.forwardBias },
        { sym: "p", kind: "proton", m: M_PROTON, q: 1, b: 1, lmu: 0, le: 0, forward: 1.4 },
        { sym: "\u03c0\u207a", kind: "pion", m: M_PI_CHG, q: 1, b: 0, lmu: 0, le: 0, forward: 1.1 }
      ];
      var modeP = "CC RES (\u0394\u207a\u207a)";
      if (enu > 2.4 && rng() < 0.55) {
        listP.push({ sym: "\u03c0\u2070", kind: "pi0", m: M_PI_ZERO, q: 0, b: 0, lmu: 0, le: 0, forward: 1.2 });
        modeP = "CC DIS";
      }
      if (enu > 6.0 && rng() < 0.65) {
        listP.push({ sym: "\u03c0\u207a", kind: "pion", m: M_PI_CHG, q: 1, b: 0, lmu: 0, le: 0, forward: 1.6 });
        listP.push({ sym: "\u03c0\u207b", kind: "pion", m: M_PI_CHG, q: -1, b: 0, lmu: 0, le: 0, forward: 1.4 });
        modeP = "CC DIS";
      }
      return { mode: modeP, particles: listP, remnant: null };
    }

    /* Nuclear targets: 40Ar, 12C, 16O */
    var particles = [
      { sym: ch.lepSym, kind: "lepton", m: ch.lepM, q: ch.lepQ, b: 0, lmu: ch.Lmu, le: ch.Le, forward: (2.2 + 0.55 * Math.log(1 + enu)) * world.forwardBias }
    ];

    var mode = "CCQE";
    var r = rng();
    var pRes = Math.min(0.45, Math.max(0.0, (enu - 0.55) * 0.28)) * world.pionBias;
    var pDis = Math.min(0.75, Math.max(0.0, (enu - 2.2) * 0.16));

    if (!ch.isAnti) {
      /* Neutrino CC: n -> p + l- */
      particles.push({ sym: "p", kind: "proton", m: M_PROTON, q: 1, b: 1, lmu: 0, le: 0, forward: 1.4 });
      if (r < 0.34 * world.protonBias && enu > 0.45) {
        mode = "CC 2p2h";
        particles.push(rng() < 0.58
          ? { sym: "p", kind: "proton", m: M_PROTON, q: 1, b: 1, lmu: 0, le: 0, forward: 0.7 }
          : { sym: "n", kind: "neutron", m: M_NEUTRON, q: 0, b: 1, lmu: 0, le: 0, forward: 0.6 }
        );
      }
      if (rng() < pRes) {
        mode = "CC RES";
        var piPick = rng();
        if (piPick < 0.52) {
          particles.push({ sym: "\u03c0\u207a", kind: "pion", m: M_PI_CHG, q: 1, b: 0, lmu: 0, le: 0, forward: 1.2 });
        } else {
          particles.push({ sym: "\u03c0\u2070", kind: "pi0", m: M_PI_ZERO, q: 0, b: 0, lmu: 0, le: 0, forward: 1.2 });
        }
      }
    } else {
      /* Antineutrino CC: p -> n + l+ */
      particles.push({ sym: "n", kind: "neutron", m: M_NEUTRON, q: 0, b: 1, lmu: 0, le: 0, forward: 1.3 });
      if (r < 0.30 * world.protonBias && enu > 0.5) {
        mode = "CC 2p2h";
        particles.push({ sym: "p", kind: "proton", m: M_PROTON, q: 1, b: 1, lmu: 0, le: 0, forward: 0.7 });
      }
      if (rng() < pRes) {
        mode = "CC RES";
        if (rng() < 0.58) {
          particles.push({ sym: "\u03c0\u207b", kind: "pion", m: M_PI_CHG, q: -1, b: 0, lmu: 0, le: 0, forward: 1.2 });
        } else {
          particles.push({ sym: "\u03c0\u2070", kind: "pi0", m: M_PI_ZERO, q: 0, b: 0, lmu: 0, le: 0, forward: 1.2 });
        }
      }
    }

    if (rng() < pDis) {
      mode = "CC DIS";
      var extraPairs = enu > 12 ? 2 : 1;
      for (var k = 0; k < extraPairs; k++) {
        var roll = rng();
        if (roll < 0.45) {
          particles.push({ sym: "\u03c0\u207a", kind: "pion", m: M_PI_CHG, q: 1, b: 0, lmu: 0, le: 0, forward: 1.5 });
          particles.push({ sym: "\u03c0\u207b", kind: "pion", m: M_PI_CHG, q: -1, b: 0, lmu: 0, le: 0, forward: 1.3 });
        } else if (roll < 0.78) {
          particles.push({ sym: "\u03c0\u2070", kind: "pi0", m: M_PI_ZERO, q: 0, b: 0, lmu: 0, le: 0, forward: 1.4 });
        } else {
          particles.push({ sym: "p", kind: "proton", m: M_PROTON, q: 1, b: 1, lmu: 0, le: 0, forward: 0.9 });
        }
      }
    }

    /* Enforce DP conservation feasibility & Fermi-spectator kinematic threshold strictly */
    function computeRemnant(list) {
      var qSum = 0, bSum = 0, mSum = 0;
      for (var i = 0; i < list.length; i++) {
        qSum += list[i].q;
        bSum += list[i].b;
        mSum += list[i].m;
      }
      var Zrem = ch.Z - qSum;
      var Arem = ch.A - bSum;
      if (Zrem < 0 || Arem < 0 || Zrem > Arem) return null;
      var Mrem = nuclearMassGeV(Zrem, Arem);
      var dM = ch.M - Mrem;
      /* Available active invariant mass for a spectator remnant near rest in Lab */
      var mActZero2 = (enu + dM) * (enu + dM) - enu * enu;
      if (mActZero2 <= 0) return null;
      var mActZero = Math.sqrt(mActZero2);
      if (mSum >= mActZero - 0.025) return null;
      return {
        sym: nucleusLabel(Zrem, Arem),
        kind: "remnant",
        m: Mrem,
        q: Zrem,
        b: Arem,
        lmu: 0,
        le: 0,
        Z: Zrem,
        A: Arem,
        forward: -0.4
      };
    }

    var rem = computeRemnant(particles);
    while (!rem && particles.length > 2) {
      particles.pop();
      rem = computeRemnant(particles);
    }
    if (!rem) {
      /* Fallback minimal exact CCQE */
      particles = [
        { sym: ch.lepSym, kind: "lepton", m: ch.lepM, q: ch.lepQ, b: 0, lmu: ch.Lmu, le: ch.Le, forward: 2.2 },
        ch.isAnti
          ? { sym: "n", kind: "neutron", m: M_NEUTRON, q: 0, b: 1, lmu: 0, le: 0, forward: 1.0 }
          : { sym: "p", kind: "proton", m: M_PROTON, q: 1, b: 1, lmu: 0, le: 0, forward: 1.0 }
      ];
      rem = computeRemnant(particles);
      mode = "CCQE";
    }

    return { mode: mode, particles: particles, remnant: rem };
  }

  /* Run exact float64 recursive Binary-Recoil Cascade in the rest frame of an active cluster of mass M_init */
  function runBrcCascade(activeSlots, M_init, ch, world, rng) {
    var n = activeSlots.length;
    var Q_cur = [M_init, 0, 0, 0];
    var M_cur = M_init;
    var momenta = new Array(n);
    var logDetJ = 0.0;
    var logPk = 0.0;

    for (var i = 0; i < n - 1; i++) {
      var mi = activeSlots[i].m;
      var mRestMin = 0;
      for (var j = i + 1; j < n; j++) mRestMin += activeSlots[j].m;

      var M_next;
      if (i === n - 2) {
        M_next = activeSlots[n - 1].m;
      } else {
        var avail = Math.max(M_cur - mi - mRestMin, 1e-6);
        var frac;
        if (i === 0 && activeSlots[0].kind === "lepton") {
          var yMean = ch.isAnti ? 0.34 : 0.44;
          frac = Math.min(0.84, Math.max(0.14, yMean + (rng() - 0.5) * 0.34));
          M_next = mRestMin + avail * (1.0 - frac * 0.62);
        } else {
          var spread = 0.25 + world.fsiKick;
          var u = Math.min(0.80, Math.max(0.12, rng() * spread + 0.15));
          M_next = mRestMin + avail * (1.0 - u);
        }
        M_next = Math.min(M_cur - mi - 1e-6, Math.max(mRestMin + 1e-6, M_next));
        logDetJ += Math.log(Math.max(avail, 1e-9));
      }

      var pStar = kallenMomentum(M_cur, mi, M_next);
      var cosTh = sampleForwardCos(rng, activeSlots[i].forward || 1.0);
      var sinTh = Math.sqrt(Math.max(0, 1.0 - cosTh * cosTh));
      var phi = rng() * Math.PI * 2.0;

      var px = pStar * sinTh * Math.cos(phi);
      var py = pStar * sinTh * Math.sin(phi);
      var pz = pStar * cosTh;
      var Ei = Math.sqrt(mi * mi + pStar * pStar);
      var Enext = Math.sqrt(M_next * M_next + pStar * pStar);

      var pStarVec = [Ei, px, py, pz];
      var qNextStar = [Enext, -px, -py, -pz];

      momenta[i] = lorentzBoost(pStarVec, Q_cur, M_cur);
      Q_cur = lorentzBoost(qNextStar, Q_cur, M_cur);

      /* Accumulate exact 2-body phase-space Jacobian using PARENT mass M_cur before updating */
      logDetJ += Math.log(Math.max(pStar / (4.0 * Math.PI * M_cur), 1e-12));
      logPk += -0.65 - 0.55 * (1.0 - cosTh) - 0.22 * Math.log(1.0 + pStar);

      M_cur = M_next;
    }

    momenta[n - 1] = Q_cur.slice();
    return {
      momenta: momenta,
      logDetJ: logDetJ,
      logPk: logPk
    };
  }

  function generateEvent(channelId, worldId, enu, seed) {
    var ch = CHANNELS[channelId] || CHANNELS.nu14_Ar40;
    var world = WORLDS[worldId] || WORLDS.genie_ha;
    var rng = createRng(seed);

    var comp = selectComposition(ch, world, enu, rng);
    var activeSlots = comp.particles.slice();
    var remSpec = comp.remnant;

    /* Lab & CM total 4-momentum (beam along +z) */
    var P_nu_lab = [enu, 0, 0, enu];
    var P_tgt_lab = [ch.M, 0, 0, 0];
    var P_tot_lab = [enu + ch.M, 0, 0, enu];
    var s = ch.M * ch.M + 2.0 * ch.M * enu;
    var sqrtS = Math.sqrt(s);

    /* Incoming neutrino & target boosted into global CM frame */
    var P_tot_inv = [P_tot_lab[0], -P_tot_lab[1], -P_tot_lab[2], -P_tot_lab[3]];
    var P_nu_cm = lorentzBoost(P_nu_lab, P_tot_inv, sqrtS);
    var P_tgt_cm = lorentzBoost(P_tgt_lab, P_tot_inv, sqrtS);

    var finalParticles = [];
    var pi0Masses = [];
    var logDetJ = 0.0;
    var logPk = 0.0;
    var remnantP = null;

    function pushParticleFromLab(spec, pLab) {
      if (spec.kind === "pi0") {
        var pGam = M_PI_ZERO * 0.5;
        var cG = 2.0 * rng() - 1.0;
        var sG = Math.sqrt(Math.max(0, 1.0 - cG * cG));
        var phG = rng() * Math.PI * 2.0;
        var g1Star = [pGam, pGam * sG * Math.cos(phG), pGam * sG * Math.sin(phG), pGam * cG];
        var g2Star = [pGam, -g1Star[1], -g1Star[2], -g1Star[3]];
        var g1Lab = lorentzBoost(g1Star, pLab, M_PI_ZERO);
        var g2Lab = lorentzBoost(g2Star, pLab, M_PI_ZERO);
        var g1Cm = lorentzBoost(g1Lab, P_tot_inv, sqrtS);
        var g2Cm = lorentzBoost(g2Lab, P_tot_inv, sqrtS);
        var pairLab = [
          g1Lab[0] + g2Lab[0],
          g1Lab[1] + g2Lab[1],
          g1Lab[2] + g2Lab[2],
          g1Lab[3] + g2Lab[3]
        ];
        var mgg = invMass(pairLab);
        pi0Masses.push({ mgg: mgg, dm: Math.abs(mgg - M_PI_ZERO) });
        finalParticles.push({
          sym: "\u03b3", kind: "gamma", m: 0, q: 0, b: 0, lmu: 0, le: 0,
          pCm: g1Cm, pLab: g1Lab, fromPi0: true
        });
        finalParticles.push({
          sym: "\u03b3", kind: "gamma", m: 0, q: 0, b: 0, lmu: 0, le: 0,
          pCm: g2Cm, pLab: g2Lab, fromPi0: true
        });
      } else {
        var pCm = lorentzBoost(pLab, P_tot_inv, sqrtS);
        finalParticles.push({
          sym: spec.sym, kind: spec.kind, m: spec.m,
          q: spec.q, b: spec.b, lmu: spec.lmu, le: spec.le,
          pCm: pCm, pLab: pLab, fromPi0: false
        });
      }
    }

    if (remSpec) {
      /* Split off spectator nuclear remnant first at physical Fermi momentum (~0.15 to 0.35 GeV/c) */
      var Mrem = remSpec.m;
      var mActMin = 0;
      for (var j = 0; j < activeSlots.length; j++) mActMin += activeSlots[j].m;

      var cosRem = 2.0 * rng() - 1.0;
      var sinRem = Math.sqrt(Math.max(0, 1.0 - cosRem * cosRem));
      var phiRem = rng() * Math.PI * 2.0;
      var ux = sinRem * Math.cos(phiRem);
      var uy = sinRem * Math.sin(phiRem);
      var uz = cosRem;
      var pF = 0.15 + rng() * (0.14 + 0.22 * world.fsiKick);

      function evalSplit(pMag, dirZ) {
        var rx = pMag * ux;
        var ry = pMag * uy;
        var rz = pMag * dirZ;
        var rE = Math.sqrt(Mrem * Mrem + pMag * pMag);
        var qE = P_tot_lab[0] - rE;
        var qx = P_tot_lab[1] - rx;
        var qy = P_tot_lab[2] - ry;
        var qz = P_tot_lab[3] - rz;
        var qMag = Math.hypot(qx, qy, qz);
        var m2 = (qE - qMag) * (qE + qMag);
        return {
          pRemLab: [rE, rx, ry, rz],
          QActLab: [qE, qx, qy, qz],
          mAct: (qE > 0 && m2 > 0) ? Math.sqrt(m2) : 0,
          pMag: pMag
        };
      }

      var minAllowedMAct = mActMin + 0.012;
      var split = evalSplit(pF, uz);
      if (split.mAct < minAllowedMAct) {
        /* Flip recoil longitudinal sign forward to maximize struck-system invariant mass */
        uz = Math.abs(uz);
        split = evalSplit(pF, uz);
      }
      if (split.mAct < minAllowedMAct) {
        /* Gently reduce Fermi momentum until strictly feasible */
        var scale = 0.85;
        for (var step = 0; step < 12 && split.mAct < minAllowedMAct; step++) {
          split = evalSplit(pF * scale, uz);
          scale *= 0.65;
        }
      }
      if (split.mAct < minAllowedMAct) {
        /* Exact threshold fallback: remnant at rest in CM (maximizes M_active = sqrtS - Mrem) */
        var pRemFallback = lorentzBoost([Mrem, 0, 0, 0], P_tot_lab, sqrtS);
        var qFallback = [
          P_tot_lab[0] - pRemFallback[0],
          P_tot_lab[1] - pRemFallback[1],
          P_tot_lab[2] - pRemFallback[2],
          P_tot_lab[3] - pRemFallback[3]
        ];
        split = {
          pRemLab: pRemFallback,
          QActLab: qFallback,
          mAct: invMass(qFallback),
          pMag: Math.hypot(pRemFallback[1], pRemFallback[2], pRemFallback[3])
        };
      }

      var pRemLab = split.pRemLab;
      var QActLab = split.QActLab;
      var M_act = split.mAct;
      remnantP = split.pMag;

      /* Exact parent-mass Jacobian for initial P_tot -> p_rem + Q_active split */
      var pStarRem = kallenMomentum(sqrtS, Mrem, M_act);
      var availRem = Math.max(sqrtS - Mrem - mActMin, 1e-6);
      logDetJ += Math.log(availRem) + Math.log(Math.max(pStarRem / (4.0 * Math.PI * sqrtS), 1e-12));
      logPk += -0.58 - 0.35 * (remnantP / 0.25) * (remnantP / 0.25);

      /* Run exact BRC cascade on struck leptonic + hadronic system, then boost to Lab */
      var brc = runBrcCascade(activeSlots, M_act, ch, world, rng);
      logDetJ += brc.logDetJ;
      logPk += brc.logPk;

      for (var idx = 0; idx < activeSlots.length; idx++) {
        var pLabAct = lorentzBoost(brc.momenta[idx], QActLab, M_act);
        pushParticleFromLab(activeSlots[idx], pLabAct);
      }
      pushParticleFromLab(remSpec, pRemLab);
    } else {
      /* Free-proton target: run exact BRC directly in global CM frame, then boost to Lab */
      var brcFree = runBrcCascade(activeSlots, sqrtS, ch, world, rng);
      logDetJ += brcFree.logDetJ;
      logPk += brcFree.logPk;

      for (var fIdx = 0; fIdx < activeSlots.length; fIdx++) {
        var pLabFree = lorentzBoost(brcFree.momenta[fIdx], P_tot_lab, sqrtS);
        pushParticleFromLab(activeSlots[fIdx], pLabFree);
      }
    }

    /* Exact conservation audit computed directly from final particle 4-vectors */
    var sumE = 0, sumPx = 0, sumPy = 0, sumPz = 0;
    var sumQ = 0, sumB = 0, sumLmu = 0, sumLe = 0;
    var maxDm = 0;
    for (var k = 0; k < finalParticles.length; k++) {
      var fp = finalParticles[k];
      sumE += fp.pLab[0];
      sumPx += fp.pLab[1];
      sumPy += fp.pLab[2];
      sumPz += fp.pLab[3];
      sumQ += fp.q;
      sumB += fp.b;
      sumLmu += fp.lmu;
      sumLe += fp.le;
      var dm = onShellResidual(fp.pLab, fp.m);
      if (dm > maxDm) maxDm = dm;
    }

    var maxDpLab = Math.max(
      Math.abs(sumE - P_tot_lab[0]),
      Math.abs(sumPx - P_tot_lab[1]),
      Math.abs(sumPy - P_tot_lab[2]),
      Math.abs(sumPz - P_tot_lab[3])
    );

    var dQ = sumQ - ch.Z;
    var dB = sumB - ch.A;
    var dLmu = sumLmu - ch.Lmu;
    var dLe = sumLe - ch.Le;

    var logPc = -(1.15 + 0.62 * (finalParticles.length - 2)) + world.llOffset;
    var sigmaTot = estimateCrossSection(ch, world, enu);

    /* Build clean reaction equation string */
    var rhsList = finalParticles.map(function (fp) { return fp.sym; });
    var reactionStr = ch.proj + " + " + ch.tgt + " \u2192 " + rhsList.join(" + ");

    return {
      channel: ch,
      world: world,
      enu: enu,
      mode: comp.mode,
      P_nu_lab: P_nu_lab,
      P_nu_cm: P_nu_cm,
      P_tgt_lab: P_tgt_lab,
      P_tgt_cm: P_tgt_cm,
      particles: finalParticles,
      reactionStr: reactionStr,
      audit: {
        dQ: dQ,
        dB: dB,
        dLmu: dLmu,
        dLe: dLe,
        maxDpLab: maxDpLab,
        maxDm: maxDm,
        P_init_lab: P_tot_lab,
        P_sum_lab: [sumE, sumPx, sumPy, sumPz],
        pi0Masses: pi0Masses,
        remnantP: remnantP
      },
      likelihood: {
        logPc: logPc,
        logPk: logPk,
        logDetJ: logDetJ,
        total: logPc + logPk + logDetJ,
        sigmaTot: sigmaTot
      }
    };
  }

  function formatSci(val) {
    if (val === 0) return "0.00e+0 GeV";
    return val.toExponential(2) + " GeV";
  }

  function formatFourVec(v) {
    return "(" + v[0].toFixed(3) + ", " + v[1].toFixed(3) + ", " + v[2].toFixed(3) + ", " + v[3].toFixed(3) + ") GeV";
  }

  function formatEnergy(val) {
    return val < 10 ? val.toFixed(2) + " GeV" : val.toFixed(1) + " GeV";
  }

  function distToSegment(px, py, x1, y1, x2, y2) {
    var dx = x2 - x1;
    var dy = y2 - y1;
    var l2 = dx * dx + dy * dy;
    if (l2 === 0) return Math.hypot(px - x1, py - y1);
    var t = ((px - x1) * dx + (py - y1) * dy) / l2;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }

  function drawRoundedRect(ctx, x, y, width, height, radius) {
    var r = Math.min(radius, width * 0.5, height * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + width - r, y);
    ctx.quadraticCurveTo(x + width, y, x + width, y + r);
    ctx.lineTo(x + width, y + height - r);
    ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
    ctx.lineTo(x + r, y + height);
    ctx.quadraticCurveTo(x, y + height, x, y + height - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function initHeroCollision() {
    var canvas = document.getElementById("hero-collision-canvas");
    if (!canvas) return;
    var ctx = canvas.getContext("2d");
    if (!ctx) return;

    var channelSelect = document.getElementById("stage-channel");
    var worldSelect = document.getElementById("stage-world");
    var energySlider = document.getElementById("stage-energy");
    var energyReadout = document.getElementById("stage-energy-readout");
    var sampleBtn = document.getElementById("stage-sample-btn");
    var frameButtons = Array.from(document.querySelectorAll("[data-frame-mode]"));
    var inspectEl = document.getElementById("particle-inspect");

    var elReaction = document.getElementById("ledger-reaction");
    var elQuantum = document.getElementById("ledger-quantum");
    var elDp = document.getElementById("ledger-dp");
    var elMode = document.getElementById("ledger-mode");
    var elLogPc = document.getElementById("ledger-logpc");
    var elLogPk = document.getElementById("ledger-logpk");
    var elLogDetJ = document.getElementById("ledger-logdetj");
    var elSigma = document.getElementById("ledger-sigma");
    var elAuditBody = document.getElementById("ledger-audit-body");

    var reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    var state = {
      channel: channelSelect ? channelSelect.value : "nu14_Ar40",
      world: worldSelect ? worldSelect.value : "genie_ha",
      enu: 1.5,
      frame: "lab",
      seed: 20260419,
      event: null,
      progress: 1.0,
      animFrame: null,
      hoveredIndex: -1,
      tracks: []
    };

    function sliderToEnergy(val) {
      var frac = Number(val) / 1000.0;
      return 0.2 * Math.pow(50.0 / 0.2, frac);
    }

    function updateEnergyDisplay() {
      state.enu = sliderToEnergy(energySlider ? energySlider.value : 365);
      if (energyReadout) {
        energyReadout.textContent = formatEnergy(state.enu);
      }
    }

    function updateLedger() {
      var ev = state.event;
      if (!ev) return;

      if (elReaction) elReaction.textContent = ev.reactionStr;
      if (elMode) elMode.textContent = ev.mode + " (" + ev.particles.length + " final particles)";
      if (elQuantum) {
        elQuantum.textContent = "\u0394Q=" + ev.audit.dQ + "  \u0394B=" + ev.audit.dB + "  \u0394L\u03bc=" + ev.audit.dLmu + "  \u0394Le=" + ev.audit.dLe;
      }
      if (elDp) {
        elDp.textContent = formatSci(ev.audit.maxDpLab);
      }
      if (elLogPc) elLogPc.textContent = ev.likelihood.logPc.toFixed(2);
      if (elLogPk) elLogPk.textContent = ev.likelihood.logPk.toFixed(2);
      if (elLogDetJ) elLogDetJ.textContent = ev.likelihood.logDetJ.toFixed(2);
      if (elSigma) {
        elSigma.textContent = ev.likelihood.sigmaTot.toFixed(2) + " \u00d7 10\u207b\u00b3\u2078 cm\u00b2";
      }

      if (elAuditBody) {
        var rows = [
          "P_init = " + formatFourVec(ev.audit.P_init_lab),
          "\u03a3p_f   = " + formatFourVec(ev.audit.P_sum_lab),
          "max |m_lab \u2212 m_PDG| = " + formatSci(ev.audit.maxDm)
        ];
        if (ev.audit.remnantP !== null) {
          rows.push("Remnant recoil |p_rem| = " + ev.audit.remnantP.toFixed(3) + " GeV/c");
        }
        if (ev.audit.pi0Masses.length > 0) {
          var pi0Str = ev.audit.pi0Masses.map(function (item) {
            return item.mgg.toFixed(6) + " GeV";
          }).join(", ");
          rows.push("\u03c0\u2070 \u2192 \u03b3\u03b3 m_\u03b3\u03b3 = " + pi0Str);
        }
        elAuditBody.innerHTML = "";
        rows.forEach(function (line) {
          var div = document.createElement("div");
          div.textContent = line;
          elAuditBody.appendChild(div);
        });
      }
    }

    function updateInspectBar() {
      if (!inspectEl || !state.event) return;
      if (state.hoveredIndex < 0 || state.hoveredIndex >= state.tracks.length) {
        inspectEl.textContent = "Hover or tap any particle track to inspect its exact 4-momentum (" + (state.frame === "lab" ? "Lab" : "CM") + " frame)";
        return;
      }
      var tr = state.tracks[state.hoveredIndex];
      var p = tr.vec;
      var pMag = Math.hypot(p[1], p[2], p[3]);
      var thetaDeg = pMag > 1e-12 ? (Math.acos(Math.max(-1, Math.min(1, p[3] / pMag))) * 180 / Math.PI) : 0;
      var frameName = state.frame === "lab" ? "Lab" : "CM";
      inspectEl.textContent =
        tr.sym + " (" + frameName + "): E=" + p[0].toFixed(3) + " GeV, |p|=" + pMag.toFixed(3) +
        " GeV/c, \u03b8=" + thetaDeg.toFixed(1) + "\u00b0, m=" + tr.m.toFixed(4) + " GeV";
    }

    function resizeCanvas() {
      var rect = canvas.getBoundingClientRect();
      var dpr = Math.min(window.devicePixelRatio || 1, 2);
      var w = Math.max(300, Math.round(rect.width));
      var h = Math.max(260, Math.round(rect.height));
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { w: w, h: h };
    }

    function drawArrow(x1, y1, x2, y2, color, width, dashed, alpha, highlight) {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = highlight ? width + 1.8 : width;
      ctx.lineCap = "round";

      if (highlight) {
        ctx.shadowColor = color;
        ctx.shadowBlur = 14;
      }

      if (dashed) {
        ctx.setLineDash([6, 5]);
      } else {
        ctx.setLineDash([]);
      }

      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      /* Crisp arrowhead */
      var angle = Math.atan2(y2 - y1, x2 - x1);
      var headLen = highlight ? 10 : 8;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - headLen * Math.cos(angle - 0.36), y2 - headLen * Math.sin(angle - 0.36));
      ctx.lineTo(x2 - headLen * Math.cos(angle + 0.36), y2 - headLen * Math.sin(angle + 0.36));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    function render() {
      var ev = state.event;
      if (!ev) return;

      var dims = resizeCanvas();
      var w = dims.w;
      var h = dims.h;

      ctx.clearRect(0, 0, w, h);

      var vx = state.frame === "lab" ? w * 0.27 : w * 0.50;
      var vy = h * 0.54;
      var topSafeY = 44;
      var maxR = Math.max(60, Math.min(
        w * (state.frame === "lab" ? 0.62 : 0.41),
        vy - (topSafeY + 6),
        h - vy - 22
      ));

      /* Subtle radial detector drift rings & longitudinal beam axis */
      ctx.save();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.13)";
      ctx.lineWidth = 1;
      [0.34, 0.67, 1.0].forEach(function (frac) {
        ctx.beginPath();
        ctx.arc(vx, vy, maxR * frac, 0, Math.PI * 2);
        ctx.stroke();
      });

      ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.moveTo(18, vy);
      ctx.lineTo(w - 18, vy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      /* Incoming neutrino beam track */
      var pNu = state.frame === "lab" ? ev.P_nu_lab : ev.P_nu_cm;
      var beamStartX = 22;
      var beamEndX = vx - 8;
      var tracks = [];

      tracks.push({
        sym: ev.channel.proj + " (beam)",
        m: 0,
        vec: pNu,
        x1: beamStartX,
        y1: vy,
        x2: beamEndX,
        y2: vy
      });

      var isBeamHovered = state.hoveredIndex === 0;
      drawArrow(beamStartX, vy, beamEndX, vy, COLORS.nu, 2.4, true, 0.92, isBeamHovered);

      /* Place beam label below the axis if any track heads into the upper-left quadrant near the beam */
      var beamUpperCrowded = ev.particles.some(function (fp) {
        var v = state.frame === "lab" ? fp.pLab : fp.pCm;
        return v[1] > 0 && v[3] < Math.abs(v[1]) * 1.4;
      });
      var beamLabelY = beamUpperCrowded ? (vy + 22) : (vy - 12);

      ctx.save();
      ctx.font = '600 13px "JetBrains Mono", monospace';
      var beamLabel = ev.channel.proj + " (" + formatEnergy(pNu[0]) + ")";
      ctx.lineWidth = 3.5;
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(15, 23, 42, 0.88)";
      ctx.strokeText(beamLabel, beamStartX, beamLabelY);
      ctx.fillStyle = COLORS.nu;
      ctx.fillText(beamLabel, beamStartX, beamLabelY);
      ctx.restore();

      /* Incoming recoiling target arrow from the right in CM frame */
      if (state.frame === "cm") {
        var tgtStartX = w - 22;
        var tgtEndX = vx + 8;
        var tgtTrackIdx = tracks.length;
        tracks.push({
          sym: ev.channel.tgt + " (target)",
          m: ev.channel.M,
          vec: ev.P_tgt_cm,
          x1: tgtStartX,
          y1: vy,
          x2: tgtEndX,
          y2: vy
        });
        var isTgtHovered = state.hoveredIndex === tgtTrackIdx;
        drawArrow(tgtStartX, vy, tgtEndX, vy, COLORS.remnant, 2.4, true, 0.88, isTgtHovered);

        ctx.save();
        ctx.font = '600 13px "JetBrains Mono", monospace';
        ctx.textAlign = "right";
        var pStarMag = Math.abs(ev.P_tgt_cm[3]);
        var pStarStr = pStarMag < 10 ? pStarMag.toFixed(2) : pStarMag.toFixed(1);
        var tgtLabel = ev.channel.tgt + " (-p*=" + pStarStr + " GeV/c)";
        ctx.lineWidth = 3.5;
        ctx.lineJoin = "round";
        ctx.strokeStyle = "rgba(15, 23, 42, 0.88)";
        ctx.strokeText(tgtLabel, tgtStartX, vy - 12);
        ctx.fillStyle = COLORS.remnant;
        ctx.fillText(tgtLabel, tgtStartX, vy - 12);
        ctx.restore();
      }

      /* Target nucleus interaction vertex glow */
      ctx.save();
      var grad = ctx.createRadialGradient(vx, vy, 2, vx, vy, 22);
      grad.addColorStop(0, "rgba(255, 200, 61, 0.75)");
      grad.addColorStop(0.45, "rgba(45, 212, 191, 0.25)");
      grad.addColorStop(1, "rgba(15, 23, 42, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(vx, vy, 22, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#fffcf2";
      ctx.beginPath();
      ctx.arc(vx, vy, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      /* Compute track endpoints with logarithmic momentum scaling and strict HUD clearance */
      var prog = state.progress;
      var easeProg = 1.0 - Math.pow(1.0 - prog, 3);
      var maxP = 0.25;
      ev.particles.forEach(function (fp) {
        var vec = state.frame === "lab" ? fp.pLab : fp.pCm;
        var pm = Math.hypot(vec[1], vec[2], vec[3]);
        if (pm > maxP) maxP = pm;
      });

      var placedLabels = [];

      ev.particles.forEach(function (fp) {
        var vec = state.frame === "lab" ? fp.pLab : fp.pCm;
        var pMag = Math.hypot(vec[1], vec[2], vec[3]);
        var dirX = vec[3];
        var dirY = -vec[1];
        var planeMag = Math.hypot(dirX, dirY);
        if (planeMag < 1e-6) {
          dirX = 1;
          dirY = 0;
          planeMag = 1;
        }
        var nx = dirX / planeMag;
        var ny = dirY / planeMag;

        var normLen = Math.log(1.0 + 4.5 * (pMag / maxP)) / Math.log(5.5);
        var minLen = fp.kind === "remnant" ? 28 : 44;
        var targetMaxR = (fp.kind === "remnant" && state.frame === "lab")
          ? Math.min(maxR * 0.42, 74)
          : maxR;
        var len = (minLen + normLen * Math.max(targetMaxR - minLen, 10)) * easeProg;

        /* Strictly keep track endpoints inside chamber bounds and below top-left HUD pill */
        if (ny < -1e-4) {
          var maxUp = (vy - (topSafeY + 4)) / (-ny);
          if (len > maxUp) len = Math.max(16, maxUp);
        }
        if (ny > 1e-4) {
          var maxDown = (h - 18 - vy) / ny;
          if (len > maxDown) len = Math.max(16, maxDown);
        }
        if (nx < -1e-4) {
          var maxLeft = (vx - 18) / (-nx);
          if (len > maxLeft) len = Math.max(16, maxLeft);
        }
        if (nx > 1e-4) {
          var maxRight = (w - 22 - vx) / nx;
          if (len > maxRight) len = Math.max(16, maxRight);
        }

        var ex = vx + nx * len;
        var ey = vy + ny * len;

        /* Subtle 3D depth cue from out-of-plane py */
        var depthFrac = pMag > 1e-6 ? Math.abs(vec[2]) / pMag : 0;
        var alpha = 0.96 - depthFrac * 0.24;

        var color = COLORS[fp.kind] || "#e2e8f0";
        var dashed = fp.kind === "neutron" || fp.kind === "nu";
        var lineW = fp.kind === "lepton" ? 3.2 : (fp.kind === "remnant" ? 2.8 : 2.3);
        var trackIndex = tracks.length;
        var hovered = state.hoveredIndex === trackIndex;

        tracks.push({
          sym: fp.sym,
          m: fp.m,
          vec: vec,
          x1: vx,
          y1: vy,
          x2: ex,
          y2: ey
        });

        drawArrow(vx, vy, ex, ey, color, lineW, dashed, hovered ? 1.0 : alpha, hovered);

        if (easeProg > 0.72) {
          var lx = ex + (nx >= 0 ? 8 : -32);
          var ly = ey + (ny >= 0 ? 15 : -8);
          lx = Math.max(12, Math.min(w - 52, lx));
          ly = Math.max(topSafeY + 12, Math.min(h - 14, ly));

          /* Simple collision avoidance for crisp labels */
          for (var attempt = 0; attempt < 6; attempt++) {
            var collides = false;
            for (var pIdx = 0; pIdx < placedLabels.length; pIdx++) {
              if (Math.abs(lx - placedLabels[pIdx].x) < 38 && Math.abs(ly - placedLabels[pIdx].y) < 16) {
                collides = true;
                break;
              }
            }
            if (!collides) break;
            ly += (attempt % 2 === 0 ? 17 : -17);
            ly = Math.max(topSafeY + 12, Math.min(h - 14, ly));
          }
          placedLabels.push({ x: lx, y: ly });

          ctx.save();
          ctx.font = (hovered ? "700 " : "600 ") + '13px "JetBrains Mono", monospace';
          ctx.lineWidth = 3.5;
          ctx.lineJoin = "round";
          ctx.strokeStyle = "rgba(15, 23, 42, 0.88)";
          ctx.strokeText(fp.sym, lx, ly);
          ctx.fillStyle = hovered ? "#ffffff" : color;
          ctx.fillText(fp.sym, lx, ly);
          ctx.restore();
        }
      });

      /* Draw top-left frame label last over subtle dark pill backdrop so it stays razor-sharp */
      ctx.save();
      var hudText = (state.frame === "lab" ? "Lab frame" : "Center-of-mass frame") + "  |  " + ev.world.name;
      ctx.font = '600 13px "DM Sans", sans-serif';
      var hudW = Math.min(w - 20, Math.ceil(ctx.measureText(hudText).width) + 22);
      drawRoundedRect(ctx, 10, 8, hudW, 26, 6);
      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.fill();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(hudText, 21, 25);
      ctx.restore();

      state.tracks = tracks;
    }

    function animateNewEvent() {
      if (state.animFrame) {
        cancelAnimationFrame(state.animFrame);
        state.animFrame = null;
      }

      if (reducedMotion) {
        state.progress = 1.0;
        render();
        return;
      }

      var start = performance.now();
      var duration = 420;
      state.progress = 0.05;

      function tick(now) {
        var t = Math.min(1.0, (now - start) / duration);
        state.progress = t;
        render();
        if (t < 1.0) {
          state.animFrame = requestAnimationFrame(tick);
        } else {
          state.animFrame = null;
        }
      }

      state.animFrame = requestAnimationFrame(tick);
    }

    function resample(nextSeed) {
      state.seed = nextSeed !== undefined ? nextSeed : ((state.seed * 1664525 + 1013904223) >>> 0);
      state.hoveredIndex = -1;
      state.event = generateEvent(state.channel, state.world, state.enu, state.seed);
      updateLedger();
      updateInspectBar();
      animateNewEvent();
    }

    if (channelSelect) {
      channelSelect.addEventListener("change", function () {
        state.channel = channelSelect.value;
        resample();
      });
    }

    if (worldSelect) {
      worldSelect.addEventListener("change", function () {
        state.world = worldSelect.value;
        resample();
      });
    }

    if (energySlider) {
      energySlider.addEventListener("input", function () {
        updateEnergyDisplay();
        resample(state.seed);
      });
    }

    if (sampleBtn) {
      sampleBtn.addEventListener("click", function () {
        resample();
      });
    }

    frameButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var mode = btn.getAttribute("data-frame-mode");
        if (mode !== "lab" && mode !== "cm") return;
        state.frame = mode;
        state.hoveredIndex = -1;
        frameButtons.forEach(function (b) {
          var active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        updateInspectBar();
        render();
      });
    });

    function handlePointer(clientX, clientY) {
      var rect = canvas.getBoundingClientRect();
      var x = clientX - rect.left;
      var y = clientY - rect.top;
      var bestIdx = -1;
      var bestDist = 18;
      for (var i = 0; i < state.tracks.length; i++) {
        var tr = state.tracks[i];
        var d = distToSegment(x, y, tr.x1, tr.y1, tr.x2, tr.y2);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      if (bestIdx !== state.hoveredIndex) {
        state.hoveredIndex = bestIdx;
        updateInspectBar();
        render();
      }
    }

    canvas.addEventListener("mousemove", function (e) {
      handlePointer(e.clientX, e.clientY);
    });

    canvas.addEventListener("mouseleave", function () {
      if (state.hoveredIndex !== -1) {
        state.hoveredIndex = -1;
        updateInspectBar();
        render();
      }
    });

    canvas.addEventListener("click", function (e) {
      handlePointer(e.clientX, e.clientY);
    });

    if (typeof ResizeObserver !== "undefined") {
      var ro = new ResizeObserver(function () {
        render();
      });
      ro.observe(canvas);
    } else {
      window.addEventListener("resize", render);
    }

    updateEnergyDisplay();
    resample(20260419);
  }

  /* Expose physics kernel for automated verification and tooling */
  if (typeof window !== "undefined") {
    window.NUTMEGHeroPhysics = {
      CHANNELS: CHANNELS,
      WORLDS: WORLDS,
      generateEvent: generateEvent,
      estimateCrossSection: estimateCrossSection
    };
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      CHANNELS: CHANNELS,
      WORLDS: WORLDS,
      generateEvent: generateEvent,
      estimateCrossSection: estimateCrossSection
    };
  }

  if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", initHeroCollision);
  }
})();
