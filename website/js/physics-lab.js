(function () {
  "use strict";

  var M_P = 0.938272088;
  var M_N = 0.939565420;
  var M_NUC_AVG = 0.938918754;
  var M_MU = 0.1056583755;
  var M_E = 0.00051099895;
  var M_PI = 0.13957039;
  var M_PI0 = 0.1349768;
  var M_DELTA = 1.232;

  var REDUCED_MOTION = false;
  if (typeof window !== "undefined" && window.matchMedia) {
    REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  var COLORS = {
    bg: "#0f172a",
    grid: "rgba(148, 163, 184, 0.16)",
    axis: "rgba(203, 213, 225, 0.52)",
    ink: "#f8fafc",
    muted: "#cbd5e1",
    dim: "#94a3b8",
    nu: "#60a5fa",
    lep: "#ffc83d",
    boson: "#fde68a",
    hadron: "#f87171",
    pion: "#4ade80",
    remnant: "#2dd4bf",
    genie: "#60a5fa",
    neut: "#f87171",
    nuwro: "#2dd4bf",
    gibuu: "#ffc83d"
  };

  var ELEMENTS = [
    "n", "H", "He", "Li", "Be", "B", "C", "N", "O", "F",
    "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca"
  ];

  var SUPERSCRIPTS = {
    "0": "\u2070", "1": "\u00b9", "2": "\u00b2", "3": "\u00b3", "4": "\u2074",
    "5": "\u2075", "6": "\u2076", "7": "\u2077", "8": "\u2078", "9": "\u2079"
  };

  function toSup(num) {
    return String(num).split("").map(function (c) {
      return SUPERSCRIPTS[c] || c;
    }).join("");
  }

  function formatNucleus(Z, A) {
    if (A <= 0) return "0";
    if (A === 1 && Z === 1) return "p";
    if (A === 1 && Z === 0) return "n";
    var sym = ELEMENTS[Z] || ("Z" + Z);
    return toSup(A) + sym;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function formatSigned(val, decimals) {
    var d = decimals == null ? 2 : decimals;
    var s = Math.abs(val).toFixed(d);
    if (val < -0.5 * Math.pow(10, -d)) return "\u2212" + s;
    return "+" + s;
  }

  function setupHiDPICanvas(canvas) {
    var rect = canvas.getBoundingClientRect();
    var dpr = Math.min((typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1, 2);
    var w = Math.max(240, Math.round(rect.width));
    var h = Math.max(240, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function drawTextWithHalo(ctx, text, x, y, align, fgColor, haloColor, lineWidth) {
    ctx.save();
    ctx.textAlign = align || "left";
    ctx.lineJoin = "round";
    ctx.miterLimit = 2;
    ctx.strokeStyle = haloColor || "rgba(15, 23, 42, 0.94)";
    ctx.lineWidth = lineWidth || 4.2;
    ctx.strokeText(text, x, y);
    ctx.fillStyle = fgColor;
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  function drawPillLabel(ctx, text, x, y, align, fgColor, bgColor, borderColor, padX, padY) {
    var px = padX == null ? 7 : padX;
    var py = padY == null ? 4 : padY;
    var tw = ctx.measureText(text).width;
    var boxW = tw + px * 2;
    var boxH = 21 + (py - 4) * 2;
    var rx = x;
    if (align === "center") rx = x - boxW * 0.5;
    else if (align === "right") rx = x - boxW;
    var ry = y - boxH * 0.5;

    ctx.save();
    ctx.fillStyle = bgColor || "rgba(15, 23, 42, 0.90)";
    ctx.beginPath();
    ctx.roundRect(rx, ry, boxW, boxH, 5);
    ctx.fill();
    if (borderColor) {
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    ctx.fillStyle = fgColor;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(text, rx + px, ry + boxH * 0.5 + 0.5);
    ctx.restore();
    return { x: rx, y: ry, w: boxW, h: boxH };
  }

  function boxesOverlap(a, b, pad) {
    var p = pad || 2;
    return !(a.x + a.w + p < b.x || b.x + b.w + p < a.x || a.y + a.h + p < b.y || b.y + b.h + p < a.y);
  }

  function solve3x3(M, rhs) {
    var a00 = M[0][0], a01 = M[0][1], a02 = M[0][2];
    var a10 = M[1][0], a11 = M[1][1], a12 = M[1][2];
    var a20 = M[2][0], a21 = M[2][1], a22 = M[2][2];
    var c00 = a11 * a22 - a12 * a21;
    var c01 = -(a10 * a22 - a12 * a20);
    var c02 = a10 * a21 - a11 * a20;
    var c10 = -(a01 * a22 - a02 * a21);
    var c11 = a00 * a22 - a02 * a20;
    var c12 = -(a00 * a21 - a01 * a20);
    var c20 = a01 * a12 - a02 * a11;
    var c21 = -(a00 * a12 - a02 * a10);
    var c22 = a00 * a11 - a01 * a10;
    var det = a00 * c00 + a01 * c01 + a02 * c02;
    if (Math.abs(det) < 1e-24) return [NaN, NaN, NaN];
    var inv = 1.0 / det;
    return [
      (c00 * rhs[0] + c10 * rhs[1] + c20 * rhs[2]) * inv,
      (c01 * rhs[0] + c11 * rhs[1] + c21 * rhs[2]) * inv,
      (c02 * rhs[0] + c12 * rhs[1] + c22 * rhs[2]) * inv
    ];
  }

  /* =========================================================================
   * 1. INTERACTIVE SCATTERING KINEMATICS & FINITE-MASS POSITIVITY CONE
   * ========================================================================= */

  var FLAVORS = {
    numu_cc: {
      proj: "\u03bd\u03bc",
      lep: "\u03bc\u207b",
      boson: "W\u207a",
      mLep: M_MU,
      eta: 1,
      qShift: 1,
      isNC: false
    },
    numubar_cc: {
      proj: "\u03bd\u0304\u03bc",
      lep: "\u03bc\u207a",
      boson: "W\u207b",
      mLep: M_MU,
      eta: -1,
      qShift: -1,
      isNC: false
    },
    nue_cc: {
      proj: "\u03bde",
      lep: "e\u207b",
      boson: "W\u207a",
      mLep: M_E,
      eta: 1,
      qShift: 1,
      isNC: false
    },
    nuebar_cc: {
      proj: "\u03bd\u0304e",
      lep: "e\u207a",
      boson: "W\u207b",
      mLep: M_E,
      eta: -1,
      qShift: -1,
      isNC: false
    },
    numu_nc: {
      proj: "\u03bd\u03bc",
      lep: "\u03bd\u03bc",
      boson: "Z\u2070",
      mLep: 0.0,
      eta: 1,
      qShift: 0,
      isNC: true
    }
  };

  var TARGETS = {
    Ar40: { sym: "\u2074\u2070Ar", Z: 18, A: 40, M: 37.215526, MN: M_NUC_AVG, isNucleus: true, kF: 0.251 },
    C12: { sym: "\u00b9\u00b2C", Z: 6, A: 12, M: 11.174863, MN: M_NUC_AVG, isNucleus: true, kF: 0.221 },
    O16: { sym: "\u00b9\u2076O", Z: 8, A: 16, M: 14.895080, MN: M_NUC_AVG, isNucleus: true, kF: 0.225 },
    p: { sym: "p", Z: 1, A: 1, M: M_P, MN: M_P, isNucleus: false, kF: 0.0 },
    n: { sym: "n", Z: 0, A: 1, M: M_N, MN: M_N, isNucleus: false, kF: 0.0 }
  };

  /* Exact finite-lepton-mass polarization rays, convex lower envelope, pure-massless closed
   * triangle, Born kinematic floor, and 3x3 helicity projection matching
   * nutmeg/theory/positivity_cone.py and born_basis.py in float64.
   */
  function exactConeGeometry(qMag, omega, mLep, eta) {
    var m2 = mLep * mLep;
    var q2 = qMag * qMag;
    var Q2 = Math.max(q2 - omega * omega, 1e-18);
    var c0 = Q2 + m2;
    var et = Math.abs(eta) < 0.5 ? 1.0 : eta;

    /* Exact Born kinematic energy floor E_min(|q|, omega, m_l) */
    var eMinBorn = 0.5 * (qMag + omega) + m2 / (2.0 * Math.max(qMag - omega, 1e-18));

    /* Exact finite-m_l transverse points p_- and p_+ in affine slice (B/C, A/C) */
    var xm = -omega * c0 / Q2 - qMag;
    var ym = (c0 / (4.0 * Q2)) * (2.0 * q2 - c0 + 2.0 * omega * qMag);
    var xp = -omega * c0 / Q2 + qMag;
    var yp = (c0 / (4.0 * Q2)) * (2.0 * q2 - c0 - 2.0 * omega * qMag);

    var isMassless = m2 <= 1e-14 * Q2;

    /* Exact pure-massless (m_l = 0) closed triangle vertices and upper s_S >= 0 chord */
    var xm0 = -omega - qMag;
    var ym0 = 0.25 * (qMag + omega) * (qMag + omega);
    var xp0 = -omega + qMag;
    var yp0 = 0.25 * (qMag - omega) * (qMag - omega);
    var xL0 = -omega;
    var yL0 = -0.25 * Q2;

    var sTriL0 = (yL0 - ym0) / Math.max(xL0 - xm0, 1e-18);
    var sTriR0 = (yp0 - yL0) / Math.max(xp0 - xL0, 1e-18);

    function yTri0(x) {
      return x <= xL0 ? (ym0 + sTriL0 * (x - xm0)) : (yL0 + sTriR0 * (x - xL0));
    }

    function yUp0(x) {
      return 0.25 * Q2 - 0.5 * omega * x;
    }

    var yParabMin = -0.25 * c0;

    /* Exact longitudinal ray p_LL = r_LL / C_LL */
    var xLL = -omega * c0 / Q2;
    var yLL = (c0 / (4.0 * Q2 * Q2)) * (omega * omega * m2 - Q2 * Q2);

    var a = isMassless ? 0.0 : (c0 / (4.0 * m2));
    var b = 0.25 * c0;
    var dTan = isMassless ? 0.0 : (qMag * Math.abs(1.0 - m2 / Q2));
    var tmL = xm - dTan;
    var tmR = xm + dTan;
    var tpL = xp - dTan;
    var tpR = xp + dTan;
    var chordBelow = !isMassless && (m2 >= 2.0 * Q2);

    function parabola(x) {
      if (isMassless) return Infinity;
      return a * (x + omega) * (x + omega) - b;
    }

    function dParabola(x) {
      return 2.0 * a * (x + omega);
    }

    var sML = dParabola(tmL);
    var sMR = dParabola(tmR);
    var sPL = dParabola(tpL);
    var sPR = dParabola(tpR);
    var chordSlope = (yp - ym) / Math.max(xp - xm, 1e-18);

    function yEnv(x) {
      if (isMassless) {
        return yTri0(x);
      }
      if (x <= tmL) return parabola(x);
      if (x <= xm) return ym + sML * (x - xm);
      if (x < xp) {
        if (chordBelow) return ym + chordSlope * (x - xm);
        if (x <= tmR) return ym + sMR * (x - xm);
        if (x < tpL) return parabola(x);
        return yp + sPL * (x - xp);
      }
      if (x < tpR) return yp + sPR * (x - xp);
      return parabola(x);
    }

    /* Exact global minimum of the lower envelope y_env(x) */
    var yMinEnv = isMassless
      ? yL0
      : ((chordBelow || tpL <= -omega) ? Math.min(ym, yp) : yParabMin);

    /* Exact polarization rays r_pp, r_mm, r_LL, r_00, r_L0 matching positivity_cone.py */
    var cTr = Q2 / q2;
    var bSym = -omega * c0 / q2;
    var bAnti = et * (Q2 / qMag);
    var aSym = 0.5 * c0 - (c0 * c0) / (4.0 * q2);
    var aAnti = -et * (omega * c0 / (2.0 * qMag));

    var rPP = [cTr, bSym + bAnti, aSym + aAnti];
    var rMM = [cTr, bSym - bAnti, aSym - aAnti];
    var rLL = [
      2.0 * Q2 / q2,
      -2.0 * omega * c0 / q2,
      (omega * omega * c0 * c0) / (2.0 * q2 * Q2) - 0.5 * c0
    ];
    var r00 = [0.0, 0.0, c0 * m2 / (2.0 * Q2)];
    var rL0 = [0.0, -2.0 * m2 / qMag, omega * c0 * m2 / (qMag * Q2)];

    var scale = q2 / Q2;
    var Mmat = [
      [rPP[0] * scale, rMM[0] * scale, rLL[0] * scale],
      [rPP[1] * scale, rMM[1] * scale, rLL[1] * scale],
      [rPP[2] * scale, rMM[2] * scale, rLL[2] * scale]
    ];

    /* Pure-massless (cone96) 3x3 basis matrix M_0 */
    var M0mat = [
      [1.0, 1.0, 2.0],
      [-omega + et * qMag, -omega - et * qMag, -2.0 * omega],
      [0.25 * (qMag - et * omega) * (qMag - et * omega), 0.25 * (qMag + et * omega) * (qMag + et * omega), -0.5 * Q2]
    ];

    function cbaToHelicity(x, y, useMassless) {
      var res = solve3x3(useMassless ? M0mat : Mmat, [1.0, x, y]);
      return { sL: res[0], sR: res[1], sS: res[2] };
    }

    /* Representative physical PSD hadronic tensor point (xPhys, yPhys) strictly inside K
     * (and inside massless triangle when m_l = 0 since r_00 = r_L0 = 0).
     */
    var wPP = et > 0 ? 0.44 : 0.22;
    var wMM = et > 0 ? 0.22 : 0.44;
    var wLL = 0.30;
    var w00 = 0.18;
    var wL0 = isMassless ? 0.0 : 0.14;

    var C = wPP * rPP[0] + wMM * rMM[0] + wLL * rLL[0];
    var B = wPP * rPP[1] + wMM * rMM[1] + wLL * rLL[1] + wL0 * rL0[1];
    var A = wPP * rPP[2] + wMM * rMM[2] + wLL * rLL[2] + w00 * r00[2] + wL0 * rL0[2];

    var xPhys = B / C;
    var yPhys = A / C;

    /* Exact rank-1 PSD hadronic tensor W = v v^dagger with nonzero W_00, W_L0 that lies
     * strictly INSIDE K(|q|, omega, m_l) while violating the naive massless cone96 upper
     * s_S >= 0 face (proving massless cone96 false-positive rejection on valid muon tensors).
     */
    function buildRank1MuOutsideMassless() {
      if (isMassless) {
        return { x: xPhys, y: yPhys, isRank1Mu: false };
      }
      var vp = et > 0 ? 0.30 : 0.16;
      var vm = et > 0 ? 0.16 : 0.30;
      var vL = 1.0;
      var wppR = vp * vp;
      var wmmR = vm * vm;
      var wllR = vL * vL;
      var cR = wppR * rPP[0] + wmmR * rMM[0] + wllR * rLL[0];
      var b0R = wppR * rPP[1] + wmmR * rMM[1] + wllR * rLL[1];
      var a0R = wppR * rPP[2] + wmmR * rMM[2] + wllR * rLL[2];

      var triHeight = Math.max(0.25, Math.max(ym0, yp0) - yL0);
      var targetExcess = 0.36 * triHeight;
      var quadA = r00[2] / cR;
      var quadB = (vL * rL0[2] + 0.5 * omega * vL * rL0[1]) / cR;
      var quadC = a0R / cR - (0.25 * Q2 - 0.5 * omega * b0R / cR);
      var disc = Math.max(0.0, quadB * quadB - 4.0 * quadA * (quadC - targetExcess));
      var v0 = (-quadB + Math.sqrt(disc)) / Math.max(2.0 * quadA, 1e-18);

      var w00R = v0 * v0;
      var wL0R = vL * v0;
      var bR = b0R + wL0R * rL0[1];
      var aR = a0R + w00R * r00[2] + wL0R * rL0[2];
      return {
        x: bR / cR,
        y: aR / cR,
        v0: v0,
        w00: w00R,
        wL0: wL0R,
        isRank1Mu: true
      };
    }

    function evaluateProbe(px, py) {
      var hel = cbaToHelicity(px, py, isMassless);
      var helMassless = cbaToHelicity(px, py, true);
      if (isMassless) {
        var xLoViol = px < xm0 - 1e-6;
        var xHiViol = px > xp0 + 1e-6;
        var lowMargin = py - yTri0(px);
        var upMargin = yUp0(px) - py;
        var inside0 = !xLoViol && !xHiViol && lowMargin >= -1e-6 && upMargin >= -1e-6;
        var violKind = "none";
        if (xLoViol) violKind = "x_lo";
        else if (xHiViol) violKind = "x_hi";
        else if (upMargin < -1e-6) violKind = "upper_sS";
        else if (lowMargin < -1e-6) violKind = "lower_env";
        return {
          inside: inside0,
          outsideMassless: !inside0,
          violKind: violKind,
          margin: Math.min(lowMargin, upMargin),
          lowMargin: lowMargin,
          upMargin: upMargin,
          hel: hel,
          helMassless: helMassless
        };
      }
      var envMargin = py - yEnv(px);
      var insideM = envMargin >= -1e-6;
      var outX = px < xm0 - 1e-6 || px > xp0 + 1e-6;
      var outUp = py > yUp0(px) + 1e-6;
      var outLow = py < yTri0(px) - 1e-6;
      var outMassless = outX || outUp || outLow;
      var masslessReason = "";
      if (outUp) masslessReason = "s_S < 0 in massless cone96";
      else if (outLow) masslessReason = "below massless triangle";
      else if (outX) masslessReason = "outside massless [x\u2212, x+]";
      return {
        inside: insideM,
        outsideMassless: outMassless,
        masslessReason: masslessReason,
        violKind: insideM ? "none" : "lower_env",
        margin: envMargin,
        lowMargin: envMargin,
        upMargin: yUp0(px) - py,
        hel: hel,
        helMassless: helMassless
      };
    }

    return {
      Q2: Q2,
      m2: m2,
      c0: c0,
      eMinBorn: eMinBorn,
      isMassless: isMassless,
      xm: xm,
      ym: ym,
      xp: xp,
      yp: yp,
      xm0: xm0,
      ym0: ym0,
      xp0: xp0,
      yp0: yp0,
      xL0: xL0,
      yL0: yL0,
      xLL: xLL,
      yLL: yLL,
      yParabMin: yParabMin,
      yMinEnv: yMinEnv,
      tmL: tmL,
      tmR: tmR,
      tpL: tpL,
      tpR: tpR,
      chordBelow: chordBelow,
      parabola: parabola,
      yEnv: yEnv,
      yTri0: yTri0,
      yUp0: yUp0,
      cbaToHelicity: cbaToHelicity,
      evaluateProbe: evaluateProbe,
      buildRank1MuOutsideMassless: buildRank1MuOutsideMassless,
      xPhys: xPhys,
      yPhys: yPhys
    };
  }

  function classifyRegime(kin, target, flavor) {
    /* Strict charge (Delta Q = 0) and baryon (Delta B = 0) conservation across all
     * (flavor x target x E_nu x omega x theta) points, with exact free-nucleon thresholds.
     */
    if (!target.isNucleus) {
      var reqQ = target.Z + flavor.qShift;
      var noElasticNuP = (flavor.qShift === 1 && target.Z === 1 && target.A === 1);
      var noElasticNubarN = (flavor.qShift === -1 && target.Z === 0 && target.A === 1);

      /* Free p + CC nu (Q_had = +2) and Free n + CC nubar (Q_had = -1): NO CCQE channel! */
      if (noElasticNuP || noElasticNubarN) {
        var piThresh = noElasticNuP ? (M_P + M_PI) : (M_N + M_PI);
        var piPair = noElasticNuP ? "p + \u03c0\u207a" : "n + \u03c0\u207b";
        var sisPair = noElasticNuP ? "p + \u03c0\u207a + \u03c0\u2070" : "n + \u03c0\u207b + \u03c0\u2070";
        var deltaLbl = noElasticNuP ? "\u0394\u207a\u207a(1232) Resonance" : "\u0394\u207b(1232) Resonance";
        if (isNaN(kin.W) || kin.W < piThresh) {
          return {
            code: "sub",
            forbidden: true,
            label: "Below single-pion threshold (" + (noElasticNuP ? "\u03bd + p" : "\u03bd\u0304 + n") + " needs W \u2265 " + piThresh.toFixed(3) + " GeV)",
            hadron: "Forbidden (below " + piPair + " threshold)",
            qHad: reqQ,
            aHad: 1,
            inclusive: true
          };
        }
        if (kin.W < 1.185) {
          return {
            code: "res",
            forbidden: false,
            label: "Near-threshold single-pion (" + (noElasticNuP ? "\u03bd + p" : "\u03bd\u0304 + n") + ")",
            hadron: piPair,
            qHad: reqQ,
            aHad: 1,
            inclusive: false
          };
        }
        if (kin.W < 1.46) {
          return {
            code: "res",
            forbidden: false,
            label: deltaLbl,
            hadron: piPair,
            qHad: reqQ,
            aHad: 1,
            inclusive: false
          };
        }
        if (kin.W < 2.0) {
          return {
            code: "sis",
            forbidden: false,
            label: "Higher resonances / SIS",
            hadron: sisPair,
            qHad: reqQ,
            aHad: 1,
            inclusive: false
          };
        }
        return {
          code: "dis",
          forbidden: false,
          label: "Deep inelastic scattering (DIS)",
          hadron: "X (hadronic system)",
          qHad: reqQ,
          aHad: 1,
          inclusive: true
        };
      }

      /* Free nucleon WITH 2-body elastic channel (nu+n->l-+p, nubar+p->l++n, NC p, NC n).
       * Strictly NO nuclear -0.09 GeV Fermi motion; W >= M_N strictly required, and
       * M_N < W < M_N + m_pi0 without elastic kinematics is a forbidden mass gap!
       */
      var finalNuc = reqQ === 1 ? "p" : "n";
      var mFinalNuc = reqQ === 1 ? M_P : M_N;
      var wElasticFloor = Math.max(target.MN, mFinalNuc);
      var wPionThresh = mFinalNuc + M_PI0;

      if (isNaN(kin.W) || kin.W < wElasticFloor - 1e-6) {
        return {
          code: "sub",
          forbidden: true,
          label: "Below free-nucleon elastic threshold (W < M_N)",
          hadron: "Forbidden (free N, x > 1)",
          qHad: reqQ,
          aHad: 1,
          inclusive: true
        };
      }
      if (kin.W <= wElasticFloor + 0.015) {
        return {
          code: "qe",
          forbidden: false,
          label: flavor.isNC ? "Neutral-current elastic (NCE)" : "Free-nucleon elastic (CCQE)",
          hadron: finalNuc,
          qHad: reqQ,
          aHad: 1,
          inclusive: false
        };
      }
      if (kin.W < wPionThresh) {
        return {
          code: "sub",
          forbidden: true,
          label: "Forbidden free-nucleon gap (M_N < W < M_N + m_\u03c00)",
          hadron: "Forbidden (below " + finalNuc + " + \u03c0\u2070 threshold)",
          qHad: reqQ,
          aHad: 1,
          inclusive: true
        };
      }
      if (kin.W < 1.185) {
        return {
          code: "res",
          forbidden: false,
          label: "Near-threshold pion production",
          hadron: finalNuc + " + \u03c0\u2070",
          qHad: reqQ,
          aHad: 1,
          inclusive: false
        };
      }
      if (kin.W < 1.46) {
        return {
          code: "res",
          forbidden: false,
          label: "\u0394(1232) Resonance",
          hadron: finalNuc + " + \u03c0\u2070",
          qHad: reqQ,
          aHad: 1,
          inclusive: false
        };
      }
      if (kin.W < 2.0) {
        return {
          code: "sis",
          forbidden: false,
          label: "Higher resonances / SIS",
          hadron: finalNuc + " + \u03c0\u207a + \u03c0\u207b",
          qHad: reqQ,
          aHad: 1,
          inclusive: false
        };
      }
      return {
        code: "dis",
        forbidden: false,
        label: "Deep inelastic scattering (DIS)",
        hadron: "X (hadronic system)",
        qHad: reqQ,
        aHad: 1,
        inclusive: true
      };
    }

    /* Nuclear targets (Ar40, C12, O16): Fermi motion allows sub-QE tail & 2p2h dip */
    if (isNaN(kin.W) || kin.W < target.MN - 0.09) {
      var subHad = flavor.isNC ? "p" : (flavor.qShift > 0 ? "p" : "n");
      var subQ = (flavor.isNC || flavor.qShift > 0) ? 1 : 0;
      return {
        code: "sub",
        forbidden: false,
        label: "Sub-QE nuclear Fermi tail (x > 1)",
        hadron: subHad,
        qHad: subQ,
        aHad: 1,
        inclusive: false
      };
    }
    if (kin.W < 1.095 && Math.abs(kin.dOmega) <= 0.13) {
      if (flavor.isNC) {
        return { code: "qe", forbidden: false, label: "Neutral-current elastic (NCE)", hadron: "p", qHad: 1, aHad: 1, inclusive: false };
      }
      if (flavor.qShift > 0) {
        return { code: "qe", forbidden: false, label: "Quasielastic (CCQE)", hadron: "p", qHad: 1, aHad: 1, inclusive: false };
      }
      return { code: "qe", forbidden: false, label: "Quasielastic (CCQE)", hadron: "n", qHad: 0, aHad: 1, inclusive: false };
    }
    if (kin.W < 1.185) {
      if (flavor.isNC) {
        return { code: "2p2h", forbidden: false, label: "2p2h / Meson-exchange dip", hadron: "p + n", qHad: 1, aHad: 2, inclusive: false };
      }
      if (flavor.qShift > 0) {
        return { code: "2p2h", forbidden: false, label: "2p2h / Meson-exchange dip", hadron: "p + p", qHad: 2, aHad: 2, inclusive: false };
      }
      return { code: "2p2h", forbidden: false, label: "2p2h / Meson-exchange dip", hadron: "n + n", qHad: 0, aHad: 2, inclusive: false };
    }
    if (kin.W < 1.46) {
      if (flavor.isNC) {
        return { code: "res", forbidden: false, label: "\u0394(1232) Resonance", hadron: "p + \u03c0\u2070", qHad: 1, aHad: 1, inclusive: false };
      }
      if (flavor.qShift > 0) {
        return { code: "res", forbidden: false, label: "\u0394(1232) Resonance", hadron: "p + \u03c0\u207a", qHad: 2, aHad: 1, inclusive: false };
      }
      return { code: "res", forbidden: false, label: "\u0394(1232) Resonance", hadron: "n + \u03c0\u207b", qHad: -1, aHad: 1, inclusive: false };
    }
    if (kin.W < 2.0) {
      if (flavor.isNC) {
        return { code: "sis", forbidden: false, label: "Higher resonances / SIS", hadron: "p + \u03c0\u207a + \u03c0\u207b", qHad: 1, aHad: 1, inclusive: false };
      }
      if (flavor.qShift > 0) {
        return { code: "sis", forbidden: false, label: "Higher resonances / SIS", hadron: "p + \u03c0\u207a + \u03c0\u2070", qHad: 2, aHad: 1, inclusive: false };
      }
      return { code: "sis", forbidden: false, label: "Higher resonances / SIS", hadron: "n + \u03c0\u207b + \u03c0\u2070", qHad: -1, aHad: 1, inclusive: false };
    }
    return {
      code: "dis",
      forbidden: false,
      label: "Deep inelastic scattering (DIS)",
      hadron: "X (hadronic system)",
      qHad: target.Z + flavor.qShift,
      aHad: target.A,
      inclusive: true
    };
  }

  function initKinematicsSandbox() {
    var canvas = document.getElementById("kinematics-canvas");
    if (!canvas) return;

    var flavorEl = document.getElementById("kin-flavor");
    var targetEl = document.getElementById("kin-target");
    var enuEl = document.getElementById("kin-enu");
    var omegaEl = document.getElementById("kin-omega");
    var thetaEl = document.getElementById("kin-theta");

    var enuValEl = document.getElementById("kin-enu-val");
    var omegaValEl = document.getElementById("kin-omega-val");
    var omegaMinEl = document.getElementById("kin-omega-min");
    var omegaMaxEl = document.getElementById("kin-omega-max");
    var thetaValEl = document.getElementById("kin-theta-val");

    var coneBarEl = document.getElementById("kin-cone-bar");
    var rank1Btn = document.getElementById("kin-load-rank1-mu");
    var resetProbeBtn = document.getElementById("kin-reset-probe");

    var legendEl = document.getElementById("kin-legend");
    var captionEl = document.getElementById("kin-canvas-caption");
    var regimeEl = document.getElementById("kin-regime-label");
    var reactionEl = document.getElementById("kin-reaction-eq");
    var lepEl = document.getElementById("kin-lep");
    var q2El = document.getElementById("kin-q2");
    var qmagEl = document.getElementById("kin-qmag");
    var wEl = document.getElementById("kin-w");
    var xbjEl = document.getElementById("kin-xbj");
    var domegaEl = document.getElementById("kin-domega");
    var bornEl = document.getElementById("kin-born");
    var helicityEl = document.getElementById("kin-helicity");
    var coneStatusEl = document.getElementById("kin-cone-status");

    var viewButtons = Array.from(document.querySelectorAll("[data-kin-view]"));

    var E_MIN = 0.2;
    var E_MAX = 20.0;

    function sliderToEnu(v) {
      return E_MIN * Math.pow(E_MAX / E_MIN, v / 1000.0);
    }

    function enuToSlider(E) {
      return Math.round(1000.0 * Math.log(clamp(E, E_MIN, E_MAX) / E_MIN) / Math.log(E_MAX / E_MIN));
    }

    var state = {
      flavorKey: "numu_cc",
      targetKey: "Ar40",
      Enu: 1.20,
      omega: 0.20,
      thetaDeg: 32.0,
      view: "geometry",
      customProbe: null,
      planePlotBox: null,
      conePlotBox: null,
      dragging: false
    };

    enuEl.value = String(enuToSlider(state.Enu));
    thetaEl.value = String(state.thetaDeg);

    function getOmegaBounds() {
      var fl = FLAVORS[state.flavorKey];
      var wMin = 0.02;
      var wMax = Math.max(wMin + 0.01, state.Enu - fl.mLep - 0.002);
      return { min: wMin, max: wMax };
    }

    function syncOmegaSliderFromValue() {
      var b = getOmegaBounds();
      state.omega = clamp(state.omega, b.min, b.max);
      var frac = (state.omega - b.min) / Math.max(b.max - b.min, 1e-6);
      omegaEl.value = String(Math.round(clamp(frac, 0, 1) * 1000));
      omegaMinEl.textContent = b.min.toFixed(2) + " GeV";
      omegaMaxEl.textContent = b.max.toFixed(2) + " GeV";
    }

    function computeState() {
      var fl = FLAVORS[state.flavorKey];
      var tg = TARGETS[state.targetKey];
      var Enu = state.Enu;
      var omega = state.omega;
      var mL = fl.mLep;
      var El = Math.max(mL + 1e-6, Enu - omega);
      var pl = Math.sqrt(Math.max(0.0, El * El - mL * mL));
      var thetaRad = state.thetaDeg * Math.PI / 180.0;
      var sHalf = Math.sin(0.5 * thetaRad);
      var q2Min = mL > 0 ? (mL * mL * (2.0 * Enu - El - pl) / (El + pl)) : 0.0;
      var Q2 = q2Min + 4.0 * Enu * pl * sHalf * sHalf;
      var qMag = Math.sqrt(Q2 + omega * omega);
      var xbj = Q2 / (2.0 * tg.MN * omega);
      var W2 = tg.MN * tg.MN + 2.0 * tg.MN * omega - Q2;
      var W = W2 >= 0 ? Math.sqrt(W2) : NaN;
      var omegaQE = Math.sqrt(tg.MN * tg.MN + qMag * qMag) - tg.MN;
      var dOmega = omega - omegaQE;
      var cone = exactConeGeometry(qMag, omega, mL, fl.eta);

      var kin = {
        flavor: fl,
        target: tg,
        Enu: Enu,
        omega: omega,
        thetaDeg: state.thetaDeg,
        thetaRad: thetaRad,
        El: El,
        pl: pl,
        q2Min: q2Min,
        Q2: Q2,
        qMag: qMag,
        xbj: xbj,
        W2: W2,
        W: W,
        omegaQE: omegaQE,
        dOmega: dOmega,
        eMinBorn: cone.eMinBorn,
        cone: cone
      };
      kin.regime = classifyRegime(kin, tg, fl);
      return kin;
    }

    function buildReactionString(kin) {
      var fl = kin.flavor;
      var tg = kin.target;
      var reg = kin.regime;
      if (reg.forbidden) {
        return fl.proj + " + " + tg.sym + " \u2192 " + reg.hadron;
      }
      if (reg.inclusive || !tg.isNucleus) {
        return fl.proj + " + " + tg.sym + " \u2192 " + fl.lep + " + " + reg.hadron;
      }
      var remA = tg.A - reg.aHad;
      var remZ = tg.Z + fl.qShift - reg.qHad;
      var remStr = remA > 0 ? (" + " + formatNucleus(remZ, remA)) : "";
      return fl.proj + " + " + tg.sym + " \u2192 " + fl.lep + " + " + reg.hadron + remStr;
    }

    function updateLegendAndCaption(kin) {
      if (coneBarEl) coneBarEl.hidden = state.view !== "cone";
      if (resetProbeBtn) resetProbeBtn.hidden = !state.customProbe;

      if (state.view === "geometry") {
        legendEl.innerHTML = [
          '<span class="legend-item"><span class="legend-swatch legend-swatch-dashed swatch-nu"></span>\u03bd beam</span>',
          '<span class="legend-item"><span class="legend-swatch swatch-lep"></span>Lepton ' + kin.flavor.lep + "</span>",
          '<span class="legend-item"><span class="legend-swatch swatch-boson"></span>' + kin.flavor.boson + " exchange</span>",
          '<span class="legend-item"><span class="legend-swatch swatch-hadron"></span>Hadronic / FSI</span>',
          '<span class="legend-item"><span class="legend-swatch swatch-remnant"></span>Remnant (A\u2032, Z\u2032)</span>'
        ].join("");
        captionEl.textContent = "Switch views to drag on the (\u03c9, |q|) plane or probe K(|q|, \u03c9, m_l)";
      } else if (state.view === "plane") {
        legendEl.innerHTML = [
          '<span class="legend-item"><span class="legend-swatch swatch-nu"></span>Allowed envelope</span>',
          '<span class="legend-item"><span class="legend-swatch swatch-lep"></span>QE (W = M_N)</span>',
          '<span class="legend-item"><span class="legend-swatch swatch-hadron"></span>\u0394(1232)</span>',
          '<span class="legend-item"><span class="legend-swatch swatch-pion"></span>DIS (W = 2 GeV)</span>'
        ].join("");
        captionEl.textContent = "Click or drag inside the blue envelope to move (\u03c9, \u03b8_l) directly";
      } else {
        legendEl.innerHTML = kin.cone.isMassless
          ? [
              '<span class="legend-item"><span class="legend-swatch swatch-remnant"></span>Closed massless cone (s_L, s_R, s_S \u2265 0)</span>'
            ].join("")
          : [
              '<span class="legend-item"><span class="legend-swatch swatch-remnant"></span>Exact C\u00b9 envelope y_env(x)</span>',
              '<span class="legend-item"><span class="legend-swatch swatch-lep"></span>(L, 0) parabola P(x)</span>',
              '<span class="legend-item"><span class="legend-swatch legend-swatch-dashed swatch-dim"></span>Massless closed triangle</span>'
            ].join("");
        captionEl.textContent = "Click or drag on the (B/C, A/C) slice to test positivity against K(|q|, \u03c9, m_l)";
      }
    }

    function updateReadouts(kin) {
      enuValEl.textContent = kin.Enu.toFixed(2) + " GeV";
      omegaValEl.textContent = kin.omega.toFixed(3) + " GeV";
      thetaValEl.textContent = kin.thetaDeg.toFixed(1) + "\u00b0";

      regimeEl.textContent = kin.regime.label;
      reactionEl.textContent = buildReactionString(kin);

      lepEl.textContent = kin.El.toFixed(3) + ", " + kin.pl.toFixed(3) + " GeV";
      q2El.textContent = kin.Q2.toFixed(3) + " (" + kin.q2Min.toFixed(3) + ") GeV\u00b2";
      qmagEl.textContent = kin.qMag.toFixed(3) + " GeV";
      wEl.textContent = isNaN(kin.W) ? "Sub-threshold" : (kin.W.toFixed(3) + " GeV");
      xbjEl.textContent = kin.xbj.toFixed(3);

      var dMeV = kin.dOmega * 1000.0;
      domegaEl.textContent = (dMeV >= 0 ? "+" : "\u2212") + Math.abs(dMeV).toFixed(0) + " MeV";

      bornEl.textContent = "E_min = " + kin.eMinBorn.toFixed(3) + " GeV (E\u03bd = " + kin.Enu.toFixed(2) + ") | y_min = " +
        (kin.cone.yMinEnv < 0 ? "\u2212" : "") + Math.abs(kin.cone.yMinEnv).toFixed(3) + " GeV\u00b2";

      var px = state.customProbe ? state.customProbe.x : kin.cone.xPhys;
      var py = state.customProbe ? state.customProbe.y : kin.cone.yPhys;
      var evalRes = kin.cone.evaluateProbe(px, py);

      if (helicityEl) {
        var hShow = evalRes.hel;
        helicityEl.textContent = "s_L = " + formatSigned(hShow.sL, 2) +
          ", s_R = " + formatSigned(hShow.sR, 2) +
          ", s_S = " + formatSigned(hShow.sS, 2);
      }

      coneStatusEl.classList.remove("ledger-exact", "ledger-warn", "ledger-alert");
      if (!evalRes.inside) {
        coneStatusEl.classList.add("ledger-alert");
        var violMsg = "";
        if (evalRes.violKind === "upper_sS") {
          violMsg = "s_S < 0, y \u2212 y_up = +" + Math.abs(evalRes.upMargin).toFixed(3) + " GeV\u00b2";
        } else if (evalRes.violKind === "x_lo" || evalRes.violKind === "x_hi") {
          violMsg = "outside massless [x\u2212, x+]";
        } else {
          violMsg = "y \u2212 y_env = \u2212" + Math.abs(evalRes.lowMargin).toFixed(3) + " GeV\u00b2";
        }
        coneStatusEl.textContent = "Violates W_\u03bc\u03bd \u2265 0 (" + violMsg + ")";
      } else if (evalRes.outsideMassless) {
        coneStatusEl.classList.add("ledger-warn");
        var prefix = (state.customProbe && state.customProbe.isRank1Mu) ? "Rank-1 \u03bc PSD valid" : "Valid finite-m_l PSD";
        coneStatusEl.textContent = prefix + " (+" + evalRes.lowMargin.toFixed(3) + " GeV\u00b2; " + evalRes.masslessReason + ")";
      } else {
        coneStatusEl.classList.add("ledger-exact");
        var mText = kin.cone.isMassless
          ? ("Inside closed massless K (margin +" + evalRes.margin.toFixed(3) + " GeV\u00b2)")
          : ("Inside K (y \u2212 y_env = +" + evalRes.lowMargin.toFixed(3) + " GeV\u00b2, PSD W_\u03bc\u03bd \u2265 0)");
        coneStatusEl.textContent = mText;
      }
      updateLegendAndCaption(kin);
    }

    function drawWavyLine(ctx, x0, y0, x1, y1, amp, cycles, color) {
      var dx = x1 - x0;
      var dy = y1 - y0;
      var len = Math.hypot(dx, dy);
      if (len < 1) return;
      var ux = dx / len;
      var uy = dy / len;
      var nx = -uy;
      var ny = ux;
      var steps = Math.max(24, Math.round(len / 3));
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (var i = 0; i <= steps; i++) {
        var t = i / steps;
        var wave = Math.sin(t * cycles * Math.PI * 2) * amp * Math.sin(t * Math.PI);
        var x = x0 + dx * t + nx * wave;
        var y = y0 + dy * t + ny * wave;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }

    function drawArrow(ctx, x0, y0, x1, y1, color, width, dashed) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = width || 2.4;
      if (dashed) ctx.setLineDash([7, 5]);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
      ctx.setLineDash([]);

      var ang = Math.atan2(y1 - y0, x1 - x0);
      var head = 9;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - head * Math.cos(ang - 0.38), y1 - head * Math.sin(ang - 0.38));
      ctx.lineTo(x1 - head * Math.cos(ang + 0.38), y1 - head * Math.sin(ang + 0.38));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    function drawGeometryView(ctx, w, h, kin) {
      /* Subtle detector coordinate grid */
      ctx.save();
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      var step = 44;
      for (var gx = step; gx < w; gx += step) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }
      for (var gy = step; gy < h; gy += step) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }
      ctx.restore();

      var vx = Math.round(w * (w < 430 ? 0.39 : 0.37));
      var vy = Math.round(h * 0.45);
      var nucCx = Math.round(w * 0.48);
      var nucCy = Math.round(h * 0.64);
      var nucR = kin.target.isNucleus
        ? clamp(Math.round(Math.pow(kin.target.A, 1 / 3) * (w < 460 ? 11.0 : 14.5)), 26, 60)
        : 18;

      /* Target nuclear volume */
      ctx.save();
      var grad = ctx.createRadialGradient(nucCx - nucR * 0.25, nucCy - nucR * 0.25, 4, nucCx, nucCy, nucR);
      grad.addColorStop(0, "rgba(45, 212, 191, 0.28)");
      grad.addColorStop(0.75, "rgba(45, 212, 191, 0.11)");
      grad.addColorStop(1, "rgba(45, 212, 191, 0.03)");
      ctx.fillStyle = grad;
      ctx.strokeStyle = "rgba(45, 212, 191, 0.55)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(nucCx, nucCy, nucR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      /* Deterministic nucleon positions inside target nucleus */
      if (kin.target.isNucleus) {
        var count = Math.min(kin.target.A, 22);
        for (var i = 0; i < count; i++) {
          var phi = i * 2.3999632;
          var rad = nucR * 0.78 * Math.sqrt((i + 0.5) / count);
          var nx = nucCx + rad * Math.cos(phi);
          var ny = nucCy + rad * Math.sin(phi);
          ctx.fillStyle = (i % 2 === 0) ? "rgba(248, 113, 113, 0.35)" : "rgba(148, 163, 184, 0.32)";
          ctx.beginPath();
          ctx.arc(nx, ny, 3.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.font = '600 13px "DM Sans", sans-serif';
      drawTextWithHalo(ctx, kin.target.sym + " target", nucCx, Math.min(h - 10, nucCy + nucR + 18), "center", COLORS.remnant);
      ctx.restore();

      /* Reference beamline z-axis dashed continuation */
      ctx.save();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.3)";
      ctx.setLineDash([4, 5]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(vx, vy);
      ctx.lineTo(w - 24, vy);
      ctx.stroke();
      ctx.restore();

      /* Incoming neutrino */
      var beamStartX = 18;
      drawArrow(ctx, beamStartX, vy, vx - 7, vy, COLORS.nu, 2.5, true);
      ctx.save();
      ctx.font = '600 13px "JetBrains Mono", monospace';
      drawTextWithHalo(ctx, kin.flavor.proj + " E\u03bd=" + kin.Enu.toFixed(2) + " GeV", beamStartX + 2, vy - 12, "left", COLORS.nu);
      ctx.restore();

      /* Outgoing lepton at exact angle theta_l (drawn upward from beamline) */
      var lepScale = clamp(74 + (kin.pl / Math.max(kin.Enu, 0.25)) * Math.min(w * 0.32, 160), 70, Math.min(w * 0.40, 200));
      var lepAng = -kin.thetaRad;
      var lepX = vx + lepScale * Math.cos(lepAng);
      var lepY = vy + lepScale * Math.sin(lepAng);
      lepX = clamp(lepX, 24, w - 24);
      lepY = clamp(lepY, 26, h - 24);
      drawArrow(ctx, vx, vy, lepX, lepY, COLORS.lep, 2.8, kin.flavor.isNC);

      /* Scattering angle arc */
      ctx.save();
      var arcR = 34;
      ctx.strokeStyle = "rgba(255, 200, 61, 0.72)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(vx, vy, arcR, lepAng, 0, false);
      ctx.stroke();
      var midAng = lepAng * 0.5;
      ctx.font = '600 13px "JetBrains Mono", monospace';
      drawTextWithHalo(
        ctx,
        "\u03b8_l=" + kin.thetaDeg.toFixed(0) + "\u00b0",
        vx + (arcR + 8) * Math.cos(midAng),
        vy + (arcR + 8) * Math.sin(midAng) + 4,
        "left",
        COLORS.lep
      );

      /* Lepton endpoint label (kept clear of top-left banner) */
      ctx.font = '700 13px "JetBrains Mono", monospace';
      var lepTxt = kin.flavor.lep + " (" + kin.El.toFixed(2) + " GeV)";
      var lepTw = ctx.measureText(lepTxt).width;
      var lepAlign = lepX >= vx ? "left" : "right";
      var lepLabelX = lepX + (lepX >= vx ? 8 : -8);
      if (lepAlign === "left") lepLabelX = clamp(lepLabelX, 16, w - lepTw - 12);
      else lepLabelX = clamp(lepLabelX, lepTw + 16, w - 12);
      var lepLabelY = clamp(lepY + (lepY < vy ? -8 : 16), 24, h - 18);
      if (lepLabelY < 76 && (lepAlign === "left" ? lepLabelX : lepLabelX - lepTw) < Math.min(w - 28, 320)) {
        lepLabelY = Math.max(lepLabelY, 80);
      }
      drawTextWithHalo(ctx, lepTxt, lepLabelX, lepLabelY, lepAlign, COLORS.lep);
      ctx.restore();

      /* Virtual weak boson exchange W+/- or Z0 from leptonic vertex to struck nucleon */
      var hitX = nucCx - nucR * 0.2;
      var hitY = nucCy - nucR * 0.25;
      drawWavyLine(ctx, vx, vy, hitX, hitY, 5.5, 5, COLORS.boson);

      /* Offset boson label cleanly left (-18px) with dark #0f172a pill backdrop */
      ctx.save();
      ctx.font = '600 13px "JetBrains Mono", monospace';
      var bosonLbl = kin.flavor.boson + " (\u03c9=" + kin.omega.toFixed(2) + ", |q|=" + kin.qMag.toFixed(2) + ")";
      var bTw = ctx.measureText(bosonLbl).width + 14;
      var bAnchorX = (vx + hitX) * 0.5 - 18;
      var bAnchorY = (vy + hitY) * 0.5 + 12;
      if (bAnchorX - bTw < 10) {
        drawPillLabel(ctx, bosonLbl, 10, bAnchorY, "left", COLORS.boson, "rgba(15, 23, 42, 0.90)", "rgba(253, 230, 138, 0.32)");
      } else {
        drawPillLabel(ctx, bosonLbl, bAnchorX, bAnchorY, "right", COLORS.boson, "rgba(15, 23, 42, 0.90)", "rgba(253, 230, 138, 0.32)");
      }
      ctx.restore();

      /* Compute lab direction of 3-momentum transfer q = p_nu - p_l */
      var qz = kin.Enu - kin.pl * Math.cos(kin.thetaRad);
      var qt = -kin.pl * Math.sin(kin.thetaRad);
      var qAngle = Math.atan2(-qt, qz);
      var baseLen = clamp(84 + Math.log(1 + kin.qMag) * 78, 80, Math.min(w * 0.34, 170));

      /* Regime-dependent hadronic final state + FSI */
      var code = kin.regime.code;
      if (kin.regime.forbidden) {
        /* Kinematically forbidden free-nucleon state: mark clearly without bogus outgoing track */
        ctx.save();
        ctx.strokeStyle = COLORS.hadron;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(hitX - 8, hitY - 8);
        ctx.lineTo(hitX + 8, hitY + 8);
        ctx.moveTo(hitX + 8, hitY - 8);
        ctx.lineTo(hitX - 8, hitY + 8);
        ctx.stroke();
        ctx.font = '600 13px "JetBrains Mono", monospace';
        var fTxt = "Kinematically forbidden";
        var fX = clamp(hitX + 18, 16, w - ctx.measureText(fTxt).width - 20);
        var fY = clamp(hitY + 6, 80, h - 22);
        drawPillLabel(ctx, fTxt, fX, fY, "left", COLORS.hadron, "rgba(15, 23, 42, 0.90)", "rgba(248, 113, 113, 0.45)");
        ctx.restore();
      } else if (code === "qe" || code === "sub") {
        var hx = clamp(hitX + baseLen * Math.cos(qAngle), 30, w - 26);
        var hy = clamp(hitY + baseLen * Math.sin(qAngle), 30, h - 24);
        var isNeutron = kin.regime.hadron === "n";
        drawArrow(ctx, hitX, hitY, hx, hy, isNeutron ? COLORS.dim : COLORS.hadron, 2.6, isNeutron);
        ctx.font = '600 13px "JetBrains Mono", monospace';
        drawTextWithHalo(ctx, kin.regime.hadron, clamp(hx + 7, 30, w - 70), clamp(hy + 4, 26, h - 14), "left", isNeutron ? COLORS.muted : COLORS.hadron);
      } else if (code === "2p2h") {
        var a1 = qAngle - 0.22;
        var a2 = qAngle + 0.30;
        var isPP = kin.regime.hadron === "p + p";
        var isNN = kin.regime.hadron === "n + n";
        var c1 = isNN ? COLORS.dim : COLORS.hadron;
        var d1 = isNN;
        var c2 = isPP ? COLORS.hadron : COLORS.dim;
        var d2 = !isPP;
        var x1 = clamp(hitX + baseLen * 0.92 * Math.cos(a1), 30, w - 26);
        var y1 = clamp(hitY + baseLen * 0.92 * Math.sin(a1), 30, h - 24);
        var x2 = clamp(hitX + baseLen * 0.78 * Math.cos(a2), 30, w - 26);
        var y2 = clamp(hitY + baseLen * 0.78 * Math.sin(a2), 30, h - 24);
        drawArrow(ctx, hitX, hitY, x1, y1, c1, 2.5, d1);
        drawArrow(ctx, hitX, hitY, x2, y2, c2, 2.3, d2);
        ctx.font = '600 13px "JetBrains Mono", monospace';
        var lbl2p = "2p2h (" + kin.regime.hadron + ")";
        var tw2p = ctx.measureText(lbl2p).width;
        drawTextWithHalo(ctx, lbl2p, clamp(x1 + 6, 30, w - tw2p - 10), clamp(y1, 26, h - 16), "left", isNN ? COLORS.muted : COLORS.hadron);
      } else if (code === "res") {
        var dx = hitX + 34 * Math.cos(qAngle);
        var dy = hitY + 34 * Math.sin(qAngle);
        ctx.save();
        ctx.strokeStyle = "#fb923c";
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(hitX, hitY);
        ctx.lineTo(dx, dy);
        ctx.stroke();
        ctx.restore();
        var pa = qAngle - 0.24;
        var pia = qAngle + 0.28;
        var px1 = clamp(dx + baseLen * 0.82 * Math.cos(pa), 30, w - 26);
        var py1 = clamp(dy + baseLen * 0.82 * Math.sin(pa), 30, h - 24);
        var px2 = clamp(dx + baseLen * 0.75 * Math.cos(pia), 30, w - 26);
        var py2 = clamp(dy + baseLen * 0.75 * Math.sin(pia), 30, h - 24);
        var resIsNeutron = kin.regime.hadron.indexOf("n ") === 0;
        drawArrow(ctx, dx, dy, px1, py1, resIsNeutron ? COLORS.dim : COLORS.hadron, 2.5, resIsNeutron);
        drawArrow(ctx, dx, dy, px2, py2, COLORS.pion, 2.3, false);
        ctx.font = '600 13px "JetBrains Mono", monospace';
        drawTextWithHalo(ctx, resIsNeutron ? "n" : "p", clamp(px1 + 7, 30, w - 24), clamp(py1 + 4, 26, h - 16), "left", resIsNeutron ? COLORS.muted : COLORS.hadron);
        var piSym = kin.regime.hadron.indexOf("\u03c0\u207a") >= 0 ? "\u03c0\u207a" : (kin.regime.hadron.indexOf("\u03c0\u207b") >= 0 ? "\u03c0\u207b" : "\u03c0\u2070");
        drawTextWithHalo(ctx, piSym, clamp(px2 + 7, 30, w - 28), clamp(py2 + 4, 26, h - 16), "left", COLORS.pion);
      } else {
        var nTracks = code === "dis" ? 5 : 3;
        var trackColors = [COLORS.hadron, COLORS.pion, COLORS.pion, COLORS.boson, COLORS.dim];
        for (var j = 0; j < nTracks; j++) {
          var spread = (j - (nTracks - 1) * 0.5) * 0.20;
          var tLen = baseLen * (0.72 + (j % 2) * 0.25);
          var tx = clamp(hitX + tLen * Math.cos(qAngle + spread), 30, w - 24);
          var ty = clamp(hitY + tLen * Math.sin(qAngle + spread), 30, h - 24);
          drawArrow(ctx, hitX, hitY, tx, ty, trackColors[j % trackColors.length], 2.1, j === 4);
        }
        ctx.font = '600 13px "JetBrains Mono", monospace';
        var jetTxt = code === "dis" ? "DIS hadronic shower" : "SIS multi-pion";
        var jetTw = ctx.measureText(jetTxt).width;
        drawTextWithHalo(
          ctx,
          jetTxt,
          clamp(hitX + baseLen * 0.76 * Math.cos(qAngle - 0.35), 30, w - jetTw - 12),
          clamp(hitY + baseLen * 0.76 * Math.sin(qAngle - 0.35) - 6, 28, h - 16),
          "left",
          COLORS.pion
        );
      }

      /* Recoiling residual nucleus */
      if (kin.target.isNucleus) {
        var remAng = qAngle + Math.PI * 0.62;
        var rx = clamp(nucCx + 42 * Math.cos(remAng), 26, w - 26);
        var ry = clamp(nucCy + 42 * Math.sin(remAng), 26, h - 24);
        drawArrow(ctx, nucCx, nucCy, rx, ry, COLORS.remnant, 2.2, false);
      }

      /* Vertices */
      ctx.save();
      ctx.fillStyle = COLORS.ink;
      ctx.beginPath();
      ctx.arc(vx, vy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = COLORS.hadron;
      ctx.beginPath();
      ctx.arc(hitX, hitY, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      /* Dynamic-width corner physics summary banner (never overflows border) */
      ctx.save();
      var maxBoxW = w - 28;
      var line1 = kin.regime.label;
      var line2 = "Q\u00b2=" + kin.Q2.toFixed(3) + " GeV\u00b2  W=" + (isNaN(kin.W) ? "sub" : kin.W.toFixed(2) + " GeV");
      ctx.font = '700 13px "DM Sans", sans-serif';
      while (line1.length > 12 && ctx.measureText(line1).width + 24 > maxBoxW) {
        line1 = line1.slice(0, -2) + "\u2026";
      }
      var w1 = ctx.measureText(line1).width;
      ctx.font = '500 13px "JetBrains Mono", monospace';
      var w2 = ctx.measureText(line2).width;
      var boxW = Math.min(maxBoxW, Math.max(w1, w2) + 24);

      ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.38)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(14, 14, boxW, 52, 6);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = COLORS.ink;
      ctx.font = '700 13px "DM Sans", sans-serif';
      ctx.textAlign = "left";
      ctx.fillText(line1, 26, 34);
      ctx.fillStyle = COLORS.muted;
      ctx.font = '500 13px "JetBrains Mono", monospace';
      ctx.fillText(line2, 26, 54);
      ctx.restore();
    }

    function drawPlaneView(ctx, w, h, kin) {
      var pad = { left: 62, right: 24, top: 28, bottom: 48 };
      var pw = w - pad.left - pad.right;
      var ph = h - pad.top - pad.bottom;

      var Enu = kin.Enu;
      var mL = kin.flavor.mLep;
      var wMaxData = Math.max(0.5, Enu - mL);
      var qMaxData = Math.max(1.0, Math.min(2.05 * Enu, Enu + Math.sqrt(Math.max(0, (Enu - 0.02) * (Enu - 0.02) - mL * mL))) * 1.06);
      var wAxisMax = Math.max(wMaxData * 1.12, 0.75);
      var qAxisMax = Math.max(qMaxData, wAxisMax * 1.15);

      state.planePlotBox = {
        pad: pad, pw: pw, ph: ph, qAxisMax: qAxisMax, wAxisMax: wAxisMax
      };

      function toX(q) { return pad.left + (q / qAxisMax) * pw; }
      function toY(om) { return pad.top + ph - (om / wAxisMax) * ph; }

      /* Grid & axes */
      ctx.save();
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      var nTicks = 5;
      ctx.fillStyle = COLORS.muted;
      ctx.font = '500 13px "JetBrains Mono", monospace';

      for (var i = 0; i <= nTicks; i++) {
        var qv = (qAxisMax * i) / nTicks;
        var gx = toX(qv);
        ctx.beginPath();
        ctx.moveTo(gx, pad.top);
        ctx.lineTo(gx, pad.top + ph);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(qv.toFixed(qv < 2 ? 2 : 1), gx, pad.top + ph + 19);

        var wv = (wAxisMax * i) / nTicks;
        var gy = toY(wv);
        ctx.beginPath();
        ctx.moveTo(pad.left, gy);
        ctx.lineTo(pad.left + pw, gy);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(wv.toFixed(wv < 2 ? 2 : 1), pad.left - 8, gy + 4);
      }

      /* Clip plot interior */
      ctx.beginPath();
      ctx.rect(pad.left, pad.top, pw, ph);
      ctx.clip();

      /* Forbidden timelike region omega > |q| (Q^2 < 0) */
      ctx.fillStyle = "rgba(15, 23, 42, 0.65)";
      ctx.beginPath();
      ctx.moveTo(toX(0), toY(0));
      ctx.lineTo(toX(wAxisMax), toY(wAxisMax));
      ctx.lineTo(toX(0), toY(wAxisMax));
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(toX(0), toY(0));
      ctx.lineTo(toX(wAxisMax), toY(wAxisMax));
      ctx.stroke();
      ctx.setLineDash([]);

      /* Shaded finite-lepton-mass allowed envelope for chosen Enu and m_l */
      var steps = 120;
      var wUpper = Math.max(0.02, Enu - mL - 1e-4);
      var leftPts = [];
      var rightPts = [];
      for (var k = 0; k <= steps; k++) {
        var om = (wUpper * k) / steps;
        var el = Math.max(mL, Enu - om);
        var pl = Math.sqrt(Math.max(0, el * el - mL * mL));
        var qLo = Math.abs(Enu - pl);
        var qHi = Enu + pl;
        leftPts.push([toX(qLo), toY(om)]);
        rightPts.push([toX(qHi), toY(om)]);
      }

      ctx.fillStyle = "rgba(96, 165, 250, 0.16)";
      ctx.strokeStyle = COLORS.nu;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (var a = 0; a < leftPts.length; a++) {
        if (a === 0) ctx.moveTo(leftPts[a][0], leftPts[a][1]);
        else ctx.lineTo(leftPts[a][0], leftPts[a][1]);
      }
      for (var b = rightPts.length - 1; b >= 0; b--) {
        ctx.lineTo(rightPts[b][0], rightPts[b][1]);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      /* Optional nuclear Fermi-broadened QE band */
      var MN = kin.target.MN;
      if (kin.target.isNucleus) {
        ctx.save();
        ctx.fillStyle = "rgba(255, 200, 61, 0.11)";
        ctx.beginPath();
        var bandTop = [];
        var bandBot = [];
        for (var fs = 0; fs <= 80; fs++) {
          var qf = (qAxisMax * fs) / 80;
          var wqe = Math.sqrt(MN * MN + qf * qf) - MN;
          var spread = Math.min(0.14, 0.03 + 0.16 * qf * kin.target.kF);
          bandTop.push([toX(qf), toY(Math.min(wAxisMax, wqe + spread))]);
          bandBot.push([toX(qf), toY(Math.max(0, wqe - spread * 0.7))]);
        }
        for (var u = 0; u < bandTop.length; u++) {
          if (u === 0) ctx.moveTo(bandTop[u][0], bandTop[u][1]);
          else ctx.lineTo(bandTop[u][0], bandTop[u][1]);
        }
        for (var d = bandBot.length - 1; d >= 0; d--) {
          ctx.lineTo(bandBot[d][0], bandBot[d][1]);
        }
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      /* Constant-W curves with staggered label anchors + dark stroke halo */
      var placedCurveLabels = [];
      function drawWCurve(Wval, color, label, targetQFrac, yOff) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.1;
        ctx.beginPath();
        var started = false;
        var visPts = [];
        for (var s = 0; s <= 120; s++) {
          var q = (qAxisMax * s) / 120;
          var om = Math.sqrt(Wval * Wval + q * q) - MN;
          if (om < 0 || om > wAxisMax) continue;
          var x = toX(q);
          var y = toY(om);
          if (!started) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
          visPts.push({ q: q, x: x, y: y });
        }
        ctx.stroke();

        if (visPts.length > 2) {
          var targetQ = qAxisMax * targetQFrac;
          var chosen = visPts[Math.floor(visPts.length * 0.55)];
          var bestDiff = Infinity;
          for (var vi = 0; vi < visPts.length; vi++) {
            var diff = Math.abs(visPts[vi].q - targetQ);
            if (diff < bestDiff) {
              bestDiff = diff;
              chosen = visPts[vi];
            }
          }
          ctx.font = '700 13px "DM Sans", sans-serif';
          var tw = ctx.measureText(label).width;
          var lx = clamp(chosen.x + 4, pad.left + 8, pad.left + pw - tw - 10);
          var ly = clamp(chosen.y + yOff, pad.top + 36, pad.top + ph - 10);
          var candidateBox = { x: lx, y: ly - 13, w: tw, h: 16 };
          for (var pi = 0; pi < placedCurveLabels.length; pi++) {
            if (boxesOverlap(candidateBox, placedCurveLabels[pi], 4)) {
              ly = clamp(ly + (yOff >= 0 ? 20 : -20), pad.top + 36, pad.top + ph - 10);
              candidateBox.y = ly - 13;
            }
          }
          placedCurveLabels.push(candidateBox);
          drawTextWithHalo(ctx, label, lx, ly, "left", color, "rgba(15, 23, 42, 0.94)", 4.4);
        }
        ctx.restore();
      }

      drawWCurve(MN, COLORS.lep, "QE (W = M_N)", 0.58, 22);
      drawWCurve(M_DELTA, COLORS.hadron, "\u0394(1232)", 0.44, -12);
      drawWCurve(2.0, COLORS.pion, "DIS (W = 2 GeV)", 0.28, -11);

      /* Current kinematic state crosshair */
      var cx = toX(kin.qMag);
      var cy = toY(kin.omega);
      ctx.strokeStyle = "rgba(248, 250, 252, 0.45)";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx, pad.top);
      ctx.lineTo(cx, pad.top + ph);
      ctx.moveTo(pad.left, cy);
      ctx.lineTo(pad.left + pw, cy);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "rgba(255, 200, 61, 0.25)";
      ctx.beginPath();
      ctx.arc(cx, cy, 12, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = COLORS.lep;
      ctx.strokeStyle = COLORS.bg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      /* Q^2 < 0 label in top-left dark backdrop */
      ctx.font = '600 13px "JetBrains Mono", monospace';
      drawPillLabel(ctx, "Q\u00b2 < 0 (forbidden)", pad.left + 8, pad.top + 16, "left", COLORS.muted, "rgba(15, 23, 42, 0.85)", "rgba(148, 163, 184, 0.28)");

      ctx.restore();

      /* Axis borders and labels */
      ctx.save();
      ctx.strokeStyle = COLORS.axis;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(pad.left, pad.top, pw, ph);

      ctx.fillStyle = COLORS.ink;
      ctx.font = '600 13px "DM Sans", sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Three-momentum transfer |q| [GeV]", pad.left + pw * 0.5, h - 10);

      ctx.translate(18, pad.top + ph * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("Energy transfer \u03c9 [GeV]", 0, 0);
      ctx.restore();
    }

    function drawConeView(ctx, w, h, kin) {
      var cone = kin.cone;
      var pad = { left: 72, right: 22, top: 30, bottom: 48 };
      var pw = w - pad.left - pad.right;
      var ph = h - pad.top - pad.bottom;

      var xCenter = 0.5 * (cone.xm + cone.xp);
      var xHalf = Math.max(0.65 * (cone.xp - cone.xm), 0.35);
      var xMin = xCenter - xHalf * 1.45;
      var xMax = xCenter + xHalf * 1.45;

      var yLow = Math.min(cone.yMinEnv, cone.yL0, cone.ym, cone.yp, cone.ym0, cone.yp0);
      var yHigh = Math.max(cone.ym, cone.yp, cone.ym0, cone.yp0, cone.yPhys);
      if (state.customProbe && state.customProbe.isRank1Mu) {
        yHigh = Math.max(yHigh, state.customProbe.y);
      }
      var ySpan = Math.max(0.4, yHigh - yLow);
      var yMin = yLow - ySpan * 0.35;
      var yMax = yHigh + ySpan * 0.95;

      state.conePlotBox = {
        pad: pad, pw: pw, ph: ph, xMin: xMin, xMax: xMax, yMin: yMin, yMax: yMax
      };

      function toX(x) { return pad.left + ((x - xMin) / (xMax - xMin)) * pw; }
      function toY(y) { return pad.top + ph - ((y - yMin) / (yMax - yMin)) * ph; }

      /* Grid & ticks */
      ctx.save();
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.fillStyle = COLORS.muted;
      ctx.font = '500 13px "JetBrains Mono", monospace';
      var nTicks = 5;
      for (var i = 0; i <= nTicks; i++) {
        var xv = xMin + ((xMax - xMin) * i) / nTicks;
        var gx = toX(xv);
        ctx.beginPath();
        ctx.moveTo(gx, pad.top);
        ctx.lineTo(gx, pad.top + ph);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(xv.toFixed(2), gx, pad.top + ph + 19);

        var yv = yMin + ((yMax - yMin) * i) / nTicks;
        var gy = toY(yv);
        ctx.beginPath();
        ctx.moveTo(pad.left, gy);
        ctx.lineTo(pad.left + pw, gy);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(yv.toFixed(2), pad.left - 8, gy + 4);
      }

      /* Clip interior */
      ctx.beginPath();
      ctx.rect(pad.left, pad.top, pw, ph);
      ctx.clip();

      /* Shaded physical cone K(|q|, omega, m_l):
       * - Massless (m_l = 0): exact CLOSED bounded triangle p_-^(0) -> p_LL^(0) -> p_+^(0) -> p_-^(0)
       * - Massive (m_l > 0): unbounded epigraph y >= y_env(x)
       */
      var steps = 160;
      ctx.fillStyle = "rgba(45, 212, 191, 0.16)";
      ctx.beginPath();
      if (cone.isMassless) {
        ctx.moveTo(toX(cone.xm0), toY(cone.ym0));
        ctx.lineTo(toX(cone.xL0), toY(cone.yL0));
        ctx.lineTo(toX(cone.xp0), toY(cone.yp0));
        ctx.closePath();
      } else {
        ctx.moveTo(toX(xMin), toY(yMax));
        for (var s = 0; s <= steps; s++) {
          var xs = xMin + ((xMax - xMin) * s) / steps;
          ctx.lineTo(toX(xs), toY(Math.min(yMax + ySpan, cone.yEnv(xs))));
        }
        ctx.lineTo(toX(xMax), toY(yMax));
        ctx.closePath();
      }
      ctx.fill();

      /* Dashed pure-massless closed triangle reference when m_l > 0 (including upper s_S >= 0 chord) */
      if (!cone.isMassless) {
        ctx.save();
        ctx.strokeStyle = "rgba(148, 163, 184, 0.78)";
        ctx.setLineDash([5, 5]);
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(toX(cone.xm0), toY(cone.ym0));
        ctx.lineTo(toX(cone.xL0), toY(cone.yL0));
        ctx.lineTo(toX(cone.xp0), toY(cone.yp0));
        ctx.closePath();
        ctx.stroke();
        ctx.restore();

        /* Exact (L, 0)-block parabolic epigraph P(x) */
        ctx.save();
        ctx.strokeStyle = "rgba(255, 200, 61, 0.88)";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        var startedP = false;
        for (var p = 0; p <= steps; p++) {
          var xpS = xMin + ((xMax - xMin) * p) / steps;
          var ypS = cone.parabola(xpS);
          if (ypS > yMax + ySpan * 2) continue;
          if (!startedP) {
            ctx.moveTo(toX(xpS), toY(ypS));
            startedP = true;
          } else {
            ctx.lineTo(toX(xpS), toY(ypS));
          }
        }
        ctx.stroke();
        ctx.restore();
      }

      /* Exact cone boundary stroke */
      ctx.save();
      ctx.strokeStyle = COLORS.remnant;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      if (cone.isMassless) {
        ctx.moveTo(toX(cone.xm0), toY(cone.ym0));
        ctx.lineTo(toX(cone.xL0), toY(cone.yL0));
        ctx.lineTo(toX(cone.xp0), toY(cone.yp0));
        ctx.closePath();
      } else {
        for (var e = 0; e <= steps; e++) {
          var xe = xMin + ((xMax - xMin) * e) / steps;
          var ye = cone.yEnv(xe);
          if (e === 0) ctx.moveTo(toX(xe), toY(ye));
          else ctx.lineTo(toX(xe), toY(ye));
        }
      }
      ctx.stroke();
      ctx.restore();

      /* Key vertices p_-, p_+, p_LL / P_min */
      function drawVertex(vx, vy, color, label, dx, dy) {
        var sx = toX(vx);
        var sy = toY(vy);
        ctx.fillStyle = color;
        ctx.strokeStyle = COLORS.bg;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(sx, sy, 4.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.font = '700 13px "JetBrains Mono", monospace';
        drawTextWithHalo(ctx, label, sx + dx, sy + dy, dx >= 0 ? "left" : "right", color, "rgba(15, 23, 42, 0.92)", 4.0);
      }

      if (cone.isMassless) {
        drawVertex(cone.xm0, cone.ym0, COLORS.nu, "p\u2212", -8, -8);
        drawVertex(cone.xp0, cone.yp0, COLORS.nu, "p+", 8, -8);
        drawVertex(cone.xL0, cone.yL0, COLORS.lep, "p_LL", 8, 16);
      } else {
        drawVertex(cone.xm, cone.ym, COLORS.nu, "p\u2212", -8, -8);
        drawVertex(cone.xp, cone.yp, COLORS.nu, "p+", 8, -8);
        drawVertex(cone.xL0, cone.yParabMin, COLORS.lep, "P_min", 8, 16);
      }

      /* Active Born state or user probe point */
      var px = state.customProbe ? state.customProbe.x : cone.xPhys;
      var py = state.customProbe ? state.customProbe.y : cone.yPhys;
      var evalRes = cone.evaluateProbe(px, py);

      if (!evalRes.inside) {
        ctx.save();
        ctx.strokeStyle = COLORS.hadron;
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(toX(px), toY(py));
        if (evalRes.violKind === "upper_sS") {
          ctx.lineTo(toX(px), toY(cone.yUp0(px)));
        } else if (evalRes.violKind === "x_lo") {
          ctx.lineTo(toX(cone.xm0), toY(cone.ym0));
        } else if (evalRes.violKind === "x_hi") {
          ctx.lineTo(toX(cone.xp0), toY(cone.yp0));
        } else {
          ctx.lineTo(toX(px), toY(cone.yEnv(px)));
        }
        ctx.stroke();
        ctx.restore();
      }

      var psx = toX(px);
      var psy = toY(py);
      var pCol = !evalRes.inside ? "#f87171" : (evalRes.outsideMassless ? "#fbbf24" : "#4ade80");
      var pHalo = !evalRes.inside ? "rgba(248, 113, 113, 0.26)" : (evalRes.outsideMassless ? "rgba(251, 191, 36, 0.28)" : "rgba(74, 222, 128, 0.24)");
      ctx.fillStyle = pHalo;
      ctx.beginPath();
      ctx.arc(psx, psy, 12, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = pCol;
      ctx.strokeStyle = COLORS.bg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(psx, psy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      /* Top-left title pill in clear dark backdrop (never slashed by yellow parabola P(x)) */
      ctx.font = '700 13px "DM Sans", sans-serif';
      var titleStr = cone.isMassless
        ? "Closed massless cone K(|q|, \u03c9, 0)"
        : "Allowed PSD cone K(|q|, \u03c9, m_l)";
      var titlePill = drawPillLabel(
        ctx,
        titleStr,
        pad.left + 10,
        pad.top + 18,
        "left",
        COLORS.remnant,
        "rgba(15, 23, 42, 0.92)",
        "rgba(45, 212, 191, 0.42)"
      );

      /* Probe label positioned cleanly clear of title pill */
      ctx.font = '700 13px "JetBrains Mono", monospace';
      var probePrefix = (state.customProbe && state.customProbe.isRank1Mu)
        ? "Rank-1 \u03bc PSD "
        : (state.customProbe ? "Probe " : "PSD state ");
      var probeLbl = probePrefix + "(" + px.toFixed(2) + ", " + py.toFixed(2) + ")";
      var lblHalfW = ctx.measureText(probeLbl).width * 0.5 + 8;
      var lblX = clamp(psx, pad.left + lblHalfW + 4, pad.left + pw - lblHalfW - 4);
      var lblY = clamp(psy - 20, pad.top + 20, pad.top + ph - 16);
      var probeBox = { x: lblX - lblHalfW, y: lblY - 10, w: lblHalfW * 2, h: 21 };
      if (boxesOverlap(probeBox, titlePill, 4)) {
        lblY = clamp(psy + 24, titlePill.y + titlePill.h + 14, pad.top + ph - 16);
      }
      drawPillLabel(ctx, probeLbl, lblX, lblY, "center", COLORS.ink, "rgba(15, 23, 42, 0.88)", "rgba(148, 163, 184, 0.30)");

      ctx.restore();

      /* Axis frame & labels */
      ctx.save();
      ctx.strokeStyle = COLORS.axis;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(pad.left, pad.top, pw, ph);

      ctx.fillStyle = COLORS.ink;
      ctx.font = '600 13px "DM Sans", sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Affine Born coordinate x = B / C [GeV]", pad.left + pw * 0.5, h - 10);

      ctx.translate(15, pad.top + ph * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("y = A / C [GeV\u00b2]", 0, 0);
      ctx.restore();
    }

    function render() {
      syncOmegaSliderFromValue();
      var kin = computeState();
      updateReadouts(kin);

      var env = setupHiDPICanvas(canvas);
      env.ctx.clearRect(0, 0, env.w, env.h);

      if (state.view === "geometry") {
        drawGeometryView(env.ctx, env.w, env.h, kin);
      } else if (state.view === "plane") {
        drawPlaneView(env.ctx, env.w, env.h, kin);
      } else {
        drawConeView(env.ctx, env.w, env.h, kin);
      }
    }

    function handlePointerAt(clientX, clientY) {
      var rect = canvas.getBoundingClientRect();
      var x = clientX - rect.left;
      var y = clientY - rect.top;

      if (state.view === "plane" && state.planePlotBox) {
        var b = state.planePlotBox;
        var q = clamp(((x - b.pad.left) / b.pw) * b.qAxisMax, 0.01, b.qAxisMax);
        var om = clamp(((b.pad.top + b.ph - y) / b.ph) * b.wAxisMax, 0.02, b.wAxisMax);
        var bounds = getOmegaBounds();
        om = clamp(om, bounds.min, bounds.max);
        var fl = FLAVORS[state.flavorKey];
        var El = Math.max(fl.mLep + 1e-6, state.Enu - om);
        var pl = Math.sqrt(Math.max(0, El * El - fl.mLep * fl.mLep));
        if (pl > 1e-6) {
          var cosT = (state.Enu * state.Enu + pl * pl - q * q) / (2.0 * state.Enu * pl);
          cosT = clamp(cosT, -1.0, 1.0);
          var deg = clamp(Math.acos(cosT) * 180.0 / Math.PI, 2.0, 175.0);
          state.omega = om;
          state.thetaDeg = Math.round(deg * 2) / 2;
          thetaEl.value = String(state.thetaDeg);
          state.customProbe = null;
          render();
        }
      } else if (state.view === "cone" && state.conePlotBox) {
        var cb = state.conePlotBox;
        var bx = cb.xMin + clamp((x - cb.pad.left) / cb.pw, 0, 1) * (cb.xMax - cb.xMin);
        var by = cb.yMin + clamp((cb.pad.top + cb.ph - y) / cb.ph, 0, 1) * (cb.yMax - cb.yMin);
        state.customProbe = { x: bx, y: by, isRank1Mu: false };
        render();
      }
    }

    canvas.addEventListener("pointerdown", function (e) {
      if (state.view === "geometry") return;
      state.dragging = true;
      canvas.setPointerCapture(e.pointerId);
      handlePointerAt(e.clientX, e.clientY);
    });

    canvas.addEventListener("pointermove", function (e) {
      if (!state.dragging) return;
      handlePointerAt(e.clientX, e.clientY);
    });

    canvas.addEventListener("pointerup", function () {
      state.dragging = false;
    });

    canvas.addEventListener("pointercancel", function () {
      state.dragging = false;
    });

    flavorEl.addEventListener("change", function () {
      state.flavorKey = flavorEl.value;
      state.customProbe = null;
      render();
    });

    targetEl.addEventListener("change", function () {
      state.targetKey = targetEl.value;
      state.customProbe = null;
      render();
    });

    enuEl.addEventListener("input", function () {
      state.Enu = sliderToEnu(Number(enuEl.value));
      state.customProbe = null;
      render();
    });

    omegaEl.addEventListener("input", function () {
      var b = getOmegaBounds();
      state.omega = b.min + (Number(omegaEl.value) / 1000.0) * (b.max - b.min);
      state.customProbe = null;
      render();
    });

    thetaEl.addEventListener("input", function () {
      state.thetaDeg = Number(thetaEl.value);
      state.customProbe = null;
      render();
    });

    viewButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.view = btn.getAttribute("data-kin-view") || "geometry";
        viewButtons.forEach(function (b) {
          var active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        render();
      });
    });

    if (rank1Btn) {
      rank1Btn.addEventListener("click", function () {
        /* Switch to muon CC if currently on massless NC or electron CC so finite m_mu is active */
        if (state.flavorKey !== "numu_cc" && state.flavorKey !== "numubar_cc") {
          state.flavorKey = "numu_cc";
          flavorEl.value = "numu_cc";
        }
        state.view = "cone";
        viewButtons.forEach(function (b) {
          var active = b.getAttribute("data-kin-view") === "cone";
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        syncOmegaSliderFromValue();
        var kin = computeState();
        state.customProbe = kin.cone.buildRank1MuOutsideMassless();
        render();
      });
    }

    if (resetProbeBtn) {
      resetProbeBtn.addEventListener("click", function () {
        state.customProbe = null;
        render();
      });
    }

    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(render).observe(canvas);
    } else {
      window.addEventListener("resize", render);
    }

    render();
  }

  /* =========================================================================
   * 2. STAGE 1 DP CONSERVATION MASK STEPPER
   * ========================================================================= */

  function initDpStepper() {
    var btns = Array.from(document.querySelectorAll("[data-dp-step]"));
    var ledgerEl = document.getElementById("dp-ledger-readout");
    var tbodyEl = document.getElementById("dp-mask-rows");
    if (!btns.length || !ledgerEl || !tbodyEl) return;

    /* Exact AME2020 CM budgets for E_nu = 1.20 GeV on 40Ar (sqrt(s) = 38.396779 GeV)
     * and genuine NTOK=32 grammar tokens from stock_open_catalog_v1.json.
     */
    var steps = [
      {
        ledger: "Prefix: [BOS] | Remaining: Q=+18, B=40, L\u03bc=+1, Le=0 | Free budget: 1.181 GeV",
        rows: [
          ["\u03bc\u207b (PDG 13)", true, "Satisfies L\u03bc=+1; leaves (Q=+19, B=40) reachable via AME2020 remnants"],
          ["\u03bd\u03bc (PDG 14)", true, "Neutral-current branch; leaves (Q=+18, B=40) reachable"],
          ["e\u207b (PDG 11)", false, "Violates Le=0 and leaves L\u03bc=+1 impossible without an extra lepton"],
          ["\u03bc\u207a (PDG -13)", false, "Requires L\u03bc=+2 completion not supported in single-interaction CC/NC"],
          ["EOS (close)", false, "Cannot close while lepton number L\u03bc=+1 remains open"]
        ]
      },
      {
        ledger: "Prefix: [BOS, \u03bc\u207b] | Remaining: Q=+19, B=40, L\u03bc=0, Le=0 | Free budget: 1.075 GeV",
        rows: [
          ["p (PDG 2212)", true, "Leaves (Q=+18, B=39) reachable (\u00b3\u2079Ar or further pion emission)"],
          ["\u03c0\u207a (PDG 211)", true, "Leaves (Q=+18, B=40) reachable (\u2074\u2070Ar ground or excited recoil)"],
          ["EOS (close)", true, "Closes directly to \u2074\u2070K remnant (Q=+19, B=40, AME2020 mass)"],
          ["\u03bc\u207b (PDG 13)", false, "L\u03bc is already balanced at 0"],
          ["D\u207a (PDG 411)", false, "Mass 1.869 GeV exceeds remaining CM budget 1.075 GeV"]
        ]
      },
      {
        ledger: "Prefix: [BOS, \u03bc\u207b, p] | Remaining: Q=+18, B=39, L\u03bc=0, Le=0 | Free budget: 1.067 GeV",
        rows: [
          ["\u03c0\u207a (PDG 211)", true, "Leaves (Q=+17, B=39) -> \u00b3\u2079Cl remnant within mass budget"],
          ["n (PDG 2112)", true, "Leaves (Q=+18, B=38) -> \u00b3\u2078Ar remnant (2p2h / FSI knockout)"],
          ["\u03c0\u2070 (PDG 111)", true, "Neutral meson; preserves (Q=+18, B=39) with 0.932 GeV remaining"],
          ["EOS (close)", true, "Closes cleanly to \u00b3\u2079Ar remnant (CCQE topology)"],
          ["\u039b_c\u207a (PDG 4122)", false, "Mass 2.285 GeV exceeds remaining CM budget 1.067 GeV"]
        ]
      },
      {
        ledger: "Closed: [\u03bc\u207b, p, \u03c0\u207a, \u00b3\u2079Cl] | Residual: \u0394Q=0, \u0394B=0, \u0394L\u03bc=0, \u0394Le=0 | ledger_exact_frac = 1.000",
        rows: [
          ["\u00b3\u2079Cl (Z=17, A=39)", true, "Assigned to canonical closure slot n \u2212 1 with exact AME2020 mass"],
          ["Stage 2 BRC handoff", true, "Four-momenta sampled in CM frame; lab closure < 10\u207b\u00b9\u00b3 GeV in float64"]
        ]
      }
    ];

    function renderStep(idx) {
      var st = steps[idx] || steps[0];
      ledgerEl.textContent = st.ledger;
      tbodyEl.innerHTML = st.rows.map(function (r) {
        var cls = r[1] ? "dp-state-open" : "dp-state-pruned";
        var lbl = r[1] ? "Allowed" : "Pruned";
        return '<tr><td class="mono">' + r[0] + '</td><td class="' + cls + '">' + lbl + "</td><td>" + r[2] + "</td></tr>";
      }).join("");

      btns.forEach(function (b, i) {
        var active = i === idx;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
    }

    btns.forEach(function (b) {
      b.addEventListener("click", function () {
        renderStep(Number(b.getAttribute("data-dp-step")) || 0);
      });
    });

    renderStep(0);
  }

  /* =========================================================================
   * 3. INTERACTIVE 16D GENERATOR LATENT SPACE EXPLORER (SLIDE 3 & SLIDE 4)
   * ========================================================================= */

  /* Faithful 2D Euclidean MDS coordinates matching published Slide 3 (55 pairs, r=0.967, rho=0.944) */
  var CORE_MODELS = [
    {
      id: "genie_ha",
      name: "GENIE G18_10a (hA)",
      shortName: "GENIE G18_10a",
      family: "GENIE",
      x: -0.52,
      y: 0.15,
      lx: 10,
      ly: -10,
      align: "left",
      initialState: "Valencia Local Fermi Gas + Nieves 2p2h",
      fsi: "Empirical hA2018 intranuclear cascade",
      role: "Primary GENIE baseline anchor; host for geodesic (+30 MeV) and Chimera surgery (\u27e8Tp\u27e9 = 218 MeV)."
    },
    {
      id: "genie_base",
      name: "GENIE G18_10a (base)",
      shortName: "G18_10a (base)",
      family: "GENIE",
      x: -0.69,
      y: -0.22,
      lx: -10,
      ly: 16,
      align: "right",
      initialState: "Valencia LFG prior to 02_11a CCQE/2p2h tune",
      fsi: "hA2018 effective cascade",
      role: "Baseline GENIE G18_10a branch capturing pre-tune normalization and QE-to-2p2h separation."
    },
    {
      id: "genie_nores",
      name: "GENIE G18_10a (no-res)",
      shortName: "G18_10a (no-res)",
      family: "GENIE",
      x: -0.57,
      y: -0.34,
      lx: 10,
      ly: 12,
      align: "left",
      initialState: "Valencia LFG with resonant pion production turned off",
      fsi: "hA2018 cascade",
      role: "Controlled ablation isolating QE/2p2h and DIS structure along the GENIE axis."
    },
    {
      id: "genie_hn",
      name: "GENIE G18_10b (hN)",
      shortName: "GENIE G18_10b (hN)",
      family: "GENIE",
      x: -0.49,
      y: 0.84,
      lx: 10,
      ly: 4,
      align: "left",
      initialState: "Valencia LFG + Nieves 2p2h (identical to G18_10a)",
      fsi: "Full microscopic hN2018 intranuclear cascade",
      role: "Isolates microscopic cascade FSI variation vertically in latent coordinate 2."
    },
    {
      id: "genie_incl",
      name: "GENIE G18_10c (INCL++)",
      shortName: "GENIE G18_10c (INCL++)",
      family: "GENIE",
      x: 0.33,
      y: 1.13,
      lx: 10,
      ly: 4,
      align: "left",
      initialState: "Valencia LFG + Nieves 2p2h",
      fsi: "Liege intranuclear cascade (INCL++)",
      role: "Upper-manifold FSI anchor with enhanced nucleon knockout and softer recoil tails."
    },
    {
      id: "genie_crpa",
      name: "GENIE CRPA21",
      shortName: "GENIE CRPA21",
      family: "GENIE",
      x: -0.82,
      y: 0.14,
      lx: -10,
      ly: -12,
      align: "right",
      initialState: "Hartree-Fock Continuum Random Phase Approximation (CRPA21_04a)",
      fsi: "hA2018 cascade",
      role: "Captures low-energy collective nuclear excitations; highest trained QE peak (+32.5 MeV) and 15% weight in GiBUU zero-shot hull."
    },
    {
      id: "neut_58",
      name: "NEUT 5.8",
      shortName: "NEUT 5.8",
      family: "NEUT",
      x: 0.07,
      y: -0.80,
      lx: 11,
      ly: -2,
      align: "left",
      initialState: "LFG / Benhar Spectral Function + Nieves 2p2h",
      fsi: "NEUT pion/nucleon intranuclear cascade",
      role: "T2K and Super-Kamiokande production generator anchor; contributes 20% to zero-shot GiBUU hull."
    },
    {
      id: "neut_dcc",
      name: "NEUT 5.8 DCC",
      shortName: "NEUT 5.8 DCC",
      family: "NEUT",
      x: 0.11,
      y: -0.94,
      lx: 11,
      ly: 12,
      align: "left",
      initialState: "NEUT 5.8 nuclear ground state + Dynamical Coupled-Channels single-pion model",
      fsi: "NEUT intranuclear cascade",
      role: "Probes resonant pion-production theory differences tightly clustered with NEUT 5.8."
    },
    {
      id: "nuwro_253",
      name: "NuWro 25.3",
      shortName: "NuWro 25.3",
      family: "NuWro",
      x: 0.72,
      y: 0.31,
      lx: 10,
      ly: -6,
      align: "left",
      initialState: "Local Fermi Gas + Nieves 2p2h + Adler-Rarita-Schwinger RES",
      fsi: "Oset-Salcedo intranuclear cascade",
      role: "Modern NuWro production default; dominant anchor (58% weight) in zero-shot held-out GiBUU transfer."
    },
    {
      id: "nuwro_lfg",
      name: "NuWro LFG+RPA",
      shortName: "NuWro LFG+RPA",
      family: "NuWro",
      x: 0.52,
      y: 0.06,
      lx: -10,
      ly: 16,
      align: "right",
      initialState: "NuWro 19.02 Local Fermi Gas with Random Phase Approximation screening",
      fsi: "NuWro Oset-Salcedo cascade",
      role: "Bridges GENIE and NuWro 25.3 through long-range RPA low-Q^2 nuclear screening."
    },
    {
      id: "gibuu_2025",
      name: "GiBUU 2025",
      shortName: "GiBUU 2025",
      family: "GiBUU",
      x: 1.34,
      y: -0.34,
      lx: 0,
      ly: 22,
      align: "center",
      initialState: "Consistent nuclear mean-field potential (GiBUU 2025p1)",
      fsi: "Boltzmann-Uehling-Uhlenbeck quantum-kinetic transport (\u27e8Tp\u27e9 = 173 MeV)",
      role: "Distinct transport-theory family ingested as CC-only via KV-cached option3; serves as held-out zero-shot target and Chimera FSI donor."
    }
  ];

  /* Stream A v2 expanded roster additions (all 5 Stream A v2 models; approximate 2D neighborhood placements) */
  var STREAM_A_MODELS = [
    {
      id: "genie_ar23",
      name: "GENIE AR23 (Stream A v2)",
      shortName: "GENIE AR23",
      family: "GENIE",
      x: -0.30,
      y: 0.38,
      lx: 10,
      ly: -8,
      align: "left",
      isStreamA: true,
      initialState: "GENIE 3.4.0 AR23_20i_00_000 (updated LFG + Valencia 2p2h + tuned dipole/axial)",
      fsi: "hA2018 cascade",
      role: "Stream A v2 expanded-roster addition (approximate neighborhood overlay; flagship 50 GeV embeds 16 worlds)."
    },
    {
      id: "genie_susa",
      name: "GENIE SuSAv2 (Stream A v2)",
      shortName: "GENIE SuSAv2",
      family: "GENIE",
      x: -0.79,
      y: 0.56,
      lx: -10,
      ly: -8,
      align: "right",
      isStreamA: true,
      initialState: "GENIE 3.4.0 G21_11a_00_000 superscaling relativistic mean-field QE + 2p2h",
      fsi: "hN2018 / SuSAv2 cascade",
      role: "Stream A v2 expanded-roster addition adding relativistic superscaling ground-state physics."
    },
    {
      id: "genie_g18_02a",
      name: "GENIE 3.0.6 G18_02a_02_11a (Stream A v2)",
      shortName: "G18_02a",
      family: "GENIE",
      x: -0.94,
      y: -0.52,
      lx: 10,
      ly: 12,
      align: "left",
      isStreamA: true,
      initialState: "Bodek-Ritchie Relativistic Fermi Gas (RFG) + empirical 2p2h + Rein-Sehgal RES",
      fsi: "hA2018 effective cascade",
      role: "Stream A v2 expanded-roster addition (Pittsburgh_Tensions2019 CC-only bank with has_abs_rate=False; approximate 2D placement)."
    },
    {
      id: "nuwro_sf",
      name: "NuWro SF (Stream A v2)",
      shortName: "NuWro SF",
      family: "NuWro",
      x: 0.94,
      y: -0.10,
      lx: 10,
      ly: 6,
      align: "left",
      isStreamA: true,
      initialState: "NuWro 19.02.2 Benhar Spectral Function nuclear initial state",
      fsi: "NuWro intranuclear cascade",
      role: "Stream A v2 expanded-roster addition expanding spectral-function coverage across the NuWro sector."
    },
    {
      id: "neut_pitt",
      name: "NEUT Pittsburgh2019 (Stream A v2)",
      shortName: "NEUT Pitt2019",
      family: "NEUT",
      x: -0.25,
      y: -0.78,
      lx: -10,
      ly: 4,
      align: "right",
      isStreamA: true,
      initialState: "NEUT 5.4.0 Pittsburgh2019 configuration",
      fsi: "NEUT 5.4 intranuclear cascade",
      role: "Stream A v2 expanded-roster addition extending NEUT historical coverage in the 17-world bank."
    }
  ];

  /* Schematic 2D projection of the 16D Fisher-Rao geodesic extrapolation trajectory */
  var GEODESIC_POINTS = [
    { s: 0.00, dw: 30, x: -0.52, y: 0.15 },
    { s: 0.65, dw: 58, x: -0.72, y: 0.25 },
    { s: 1.30, dw: 104, x: -0.89, y: 0.37 },
    { s: 1.94, dw: 120, x: -1.03, y: 0.50 },
    { s: 3.36, dw: 173, x: -1.16, y: 0.78 }
  ];

  function familyColor(fam) {
    if (fam === "GENIE") return COLORS.genie;
    if (fam === "NEUT") return COLORS.neut;
    if (fam === "NuWro") return COLORS.nuwro;
    return COLORS.gibuu;
  }

  /* 2D monotone-chain convex hull */
  function convexHull(pts) {
    var sorted = pts.slice().sort(function (a, b) {
      return a.x === b.x ? a.y - b.y : a.x - b.x;
    });
    function cross(o, a, b) {
      return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    }
    var lower = [];
    for (var i = 0; i < sorted.length; i++) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], sorted[i]) <= 0) {
        lower.pop();
      }
      lower.push(sorted[i]);
    }
    var upper = [];
    for (var j = sorted.length - 1; j >= 0; j--) {
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], sorted[j]) <= 0) {
        upper.pop();
      }
      upper.push(sorted[j]);
    }
    lower.pop();
    upper.pop();
    return lower.concat(upper);
  }

  function interpGeodesic(s) {
    var pts = GEODESIC_POINTS;
    if (s <= pts[0].s) return pts[0];
    if (s >= pts[pts.length - 1].s) return pts[pts.length - 1];
    for (var i = 0; i < pts.length - 1; i++) {
      if (s >= pts[i].s && s <= pts[i + 1].s) {
        var t = (s - pts[i].s) / (pts[i + 1].s - pts[i].s);
        return {
          s: s,
          dw: pts[i].dw + t * (pts[i + 1].dw - pts[i].dw),
          x: pts[i].x + t * (pts[i + 1].x - pts[i].x),
          y: pts[i].y + t * (pts[i + 1].y - pts[i].y)
        };
      }
    }
    return pts[pts.length - 1];
  }

  function initManifoldExplorer() {
    var canvas = document.getElementById("manifold-canvas");
    if (!canvas) return;

    var modeButtons = Array.from(document.querySelectorAll("[data-manifold-mode]"));
    var geoFocusButtons = Array.from(document.querySelectorAll("[data-geo-focus]"));
    var streamAToggle = document.getElementById("manifold-stream-a");

    var barInspect = document.getElementById("manifold-bar-inspect");
    var barInterp = document.getElementById("manifold-bar-interpolate");
    var barZero = document.getElementById("manifold-bar-zeroshot");
    var barGeo = document.getElementById("manifold-bar-geodesic");

    var modelSelect = document.getElementById("manifold-model-select");
    var genASelect = document.getElementById("manifold-gen-a");
    var genBSelect = document.getElementById("manifold-gen-b");
    var alphaEl = document.getElementById("manifold-alpha");
    var alphaValEl = document.getElementById("manifold-alpha-val");
    var geoStepEl = document.getElementById("manifold-geo-step");
    var geoValEl = document.getElementById("manifold-geo-val");

    var coordsEl = document.getElementById("manifold-coords");
    var kickerEl = document.getElementById("manifold-panel-kicker");
    var titleEl = document.getElementById("manifold-panel-title");
    var descEl = document.getElementById("manifold-panel-desc");
    var metricsEl = document.getElementById("manifold-panel-metrics");

    var state = {
      mode: "inspect",
      showStreamA: false,
      selectedId: "genie_ha",
      hoverId: null,
      genAId: "genie_ha",
      genBId: "nuwro_253",
      alpha: 0.50,
      geoStep: 3.36,
      geoFocus: "both",
      plotBox: null
    };

    function activeModels() {
      return state.showStreamA ? CORE_MODELS.concat(STREAM_A_MODELS) : CORE_MODELS;
    }

    function findModel(id) {
      var all = CORE_MODELS.concat(STREAM_A_MODELS);
      for (var i = 0; i < all.length; i++) {
        if (all[i].id === id) return all[i];
      }
      return CORE_MODELS[0];
    }

    function populateSelects() {
      var list = activeModels();
      modelSelect.innerHTML = list.map(function (m) {
        return '<option value="' + m.id + '">' + m.name + "</option>";
      }).join("");
      if (!list.some(function (m) { return m.id === state.selectedId; })) {
        state.selectedId = "genie_ha";
      }
      modelSelect.value = state.selectedId;

      if (!genASelect.options.length) {
        var opts = CORE_MODELS.map(function (m) {
          return '<option value="' + m.id + '">' + m.name + "</option>";
        }).join("");
        genASelect.innerHTML = opts;
        genBSelect.innerHTML = opts;
        genASelect.value = state.genAId;
        genBSelect.value = state.genBId;
      }
    }

    /* Discrete-anchor penalty model calibrated directly to Slide 4A */
    function estimateDiscretePenalty(mA, mB, alpha) {
      var d = Math.hypot(mA.x - mB.x, mA.y - mB.y);
      var peak = 1.80 * d;
      if ((mA.id === "genie_ha" && mB.id === "nuwro_253") || (mA.id === "nuwro_253" && mB.id === "genie_ha")) {
        peak = 2.25;
      } else if ((mA.id === "neut_58" && mB.id === "genie_incl") || (mA.id === "genie_incl" && mB.id === "neut_58")) {
        peak = 2.05;
      } else if ((mA.id === "genie_ha" && mB.id === "genie_hn") || (mA.id === "genie_hn" && mB.id === "genie_ha")) {
        peak = 1.15;
      }
      var tent = 2.0 * Math.min(alpha, 1.0 - alpha);
      return peak * tent;
    }

    function renderInspector() {
      var rows = [];
      if (state.mode === "inspect") {
        var m = findModel(state.hoverId || state.selectedId);
        kickerEl.textContent = m.family + " family" + (m.isStreamA ? " (Stream A v2 roster)" : " (calibrated Slide 3 anchor)");
        titleEl.textContent = m.name;
        descEl.textContent = m.role;

        var nearest = null;
        var minDist = Infinity;
        CORE_MODELS.forEach(function (other) {
          if (other.id === m.id) return;
          var dist = Math.hypot(other.x - m.x, other.y - m.y);
          if (dist < minDist) {
            minDist = dist;
            nearest = other;
          }
        });

        rows = [
          ["Initial nuclear state", m.initialState],
          ["Final-state interaction", m.fsi],
          ["2D MDS coordinates", "(" + m.x.toFixed(2) + ", " + m.y.toFixed(2) + ")"],
          ["Nearest core neighbor", nearest ? (nearest.shortName + " (d = " + minDist.toFixed(2) + ")") : "None"],
          ["Manifold metric (55 pairs)", "Pearson r = 0.967, Spearman \u03c1 = 0.944"]
        ];
      } else if (state.mode === "interpolate") {
        var mA = findModel(state.genAId);
        var mB = findModel(state.genBId);
        var al = state.alpha;
        var zx = (1.0 - al) * mA.x + al * mB.x;
        var zy = (1.0 - al) * mA.y + al * mB.y;
        var distAB = Math.hypot(mB.x - mA.x, mB.y - mA.y);
        var discPen = estimateDiscretePenalty(mA, mB, al);
        var nutmegDelta = 0.06 * Math.sin(Math.PI * al) - 0.03 * Math.sin(2 * Math.PI * al);

        kickerEl.textContent = "Continuous linear path z\u2032(\u03b1) = (1 \u2212 \u03b1) z\u2032_A + \u03b1 z\u2032_B";
        titleEl.textContent = mA.shortName + " \u2194 " + mB.shortName;
        descEl.textContent = "Convex-mixture supervision (10% mixed rows during training) removes dead valleys between discrete generator anchors across the entire 16D manifold.";

        rows = [
          ["Current mixing \u03b1", al.toFixed(2) + " (" + Math.round((1 - al) * 100) + "% A / " + Math.round(al * 100) + "% B)"],
          ["Path coordinate z\u2032(\u03b1)", "(" + zx.toFixed(2) + ", " + zy.toFixed(2) + ")"],
          ["Anchor separation ||z_B \u2212 z_A||", distAB.toFixed(2) + " (MDS units)"],
          ["NUTMEG excess NLL", (nutmegDelta >= 0 ? "+" : "\u2212") + Math.abs(nutmegDelta).toFixed(2) + " nats/ev (within \u00b10.15)"],
          ["Best discrete-anchor penalty", "+" + discPen.toFixed(2) + " nats/ev (up to +2.25)"]
        ];
      } else if (state.mode === "zeroshot") {
        kickerEl.textContent = "Zero GiBUU training events (16D convex-hull fit on 384 \u03bd\u03bc-Ar events)";
        titleEl.textContent = "Zero-shot transfer to held-out GiBUU 2025";
        descEl.textContent = "Fitting only the 16D convex hull coordinate z*_hull on 384 \u03bd\u03bc on \u2074\u2070Ar events recovers a smooth blend (58% NuWro, 20% NEUT, 15% CRPA21) that reduces held-out NLL across every unseen flavor and target nucleus.";

        rows = [
          ["Learned hull blend z*_hull", "58% NuWro, 20% NEUT, 15% CRPA21"],
          ["\u03bd\u03bc on \u2074\u2070Ar (fit: 384 ev)", "\u22120.41 nats/ev vs best anchor"],
          ["\u03bd\u0304\u03bc on \u2074\u2070Ar (unseen flavor)", "\u22120.95 nats/ev"],
          ["\u03bde on \u2074\u2070Ar (unseen flavor)", "\u22120.85 nats/ev"],
          ["\u03bd\u03bc on \u00b9\u00b2C / \u03bd\u0304e on \u00b9\u2076O (unseen)", "\u22121.02 / \u22120.65 nats/ev"]
        ];
      } else {
        var gp = interpGeodesic(state.geoStep);
        kickerEl.textContent = "Schematic 2D projection of 16D geodesic and 112D Chimera surgery";
        titleEl.textContent = "Beyond the training hull at 100% validity";
        descEl.textContent = "Fisher-Rao geodesics (shown in schematic 2D projection) push the QE binding peak past all 17 training worlds while preserving RPA, Fermi \u03b4pT, and topology ratios. Modular 112D tangent surgery transplants GiBUU FSI onto GENIE G18_10a while holding the QE peak invariant.";

        rows = [
          ["Geodesic step s", gp.s.toFixed(2) + "\u03c3 (\u0394\u03c9 = +" + Math.round(gp.dw) + " MeV)"],
          ["17-world training span", "+16 to +32.5 MeV (CRPA21 max)"],
          ["Geodesic sample validity", "100.0% across 1.31M draws/curve"],
          ["Chimera FSI graft (\u27e8Tp\u27e9)", "218 \u2192 192 MeV (<100 MeV: 31% \u2192 39%)"],
          ["Host QE & lepton invariance", "\u0394\u03c9 locked, p_lep TVD = 3.9%"]
        ];
      }

      function esc(str) {
        return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
      }

      metricsEl.innerHTML = rows.map(function (r) {
        return '<li><span class="manifold-metric-key">' + esc(r[0]) + '</span><span class="manifold-metric-val">' + esc(r[1]) + "</span></li>";
      }).join("");
    }

    function drawMarker(ctx, family, x, y, r, hollow, highlight) {
      var col = familyColor(family);
      ctx.save();
      if (highlight) {
        ctx.fillStyle = "rgba(255, 255, 255, 0.16)";
        ctx.beginPath();
        ctx.arc(x, y, r + 7, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = hollow ? COLORS.bg : col;
      ctx.strokeStyle = hollow ? col : COLORS.bg;
      ctx.lineWidth = hollow ? 2.2 : 1.8;
      if (hollow) ctx.setLineDash([3, 2]);

      ctx.beginPath();
      if (family === "GENIE") {
        ctx.arc(x, y, r, 0, Math.PI * 2);
      } else if (family === "NEUT") {
        ctx.rect(x - r, y - r, r * 2, r * 2);
      } else if (family === "NuWro") {
        ctx.moveTo(x, y - r * 1.2);
        ctx.lineTo(x + r * 1.15, y + r * 0.95);
        ctx.lineTo(x - r * 1.15, y + r * 0.95);
        ctx.closePath();
      } else {
        ctx.moveTo(x, y - r * 1.25);
        ctx.lineTo(x + r * 1.25, y);
        ctx.lineTo(x, y + r * 1.25);
        ctx.lineTo(x - r * 1.25, y);
        ctx.closePath();
      }
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    function renderCanvas() {
      var env = setupHiDPICanvas(canvas);
      var ctx = env.ctx;
      var w = env.w;
      var h = env.h;
      ctx.clearRect(0, 0, w, h);

      var pad = { left: 58, right: 24, top: 26, bottom: 46 };
      var pw = w - pad.left - pad.right;
      var ph = h - pad.top - pad.bottom;

      var xMin = -1.35;
      var xMax = 1.75;
      var yMin = -1.25;
      var yMax = 1.45;

      state.plotBox = { pad: pad, pw: pw, ph: ph, xMin: xMin, xMax: xMax, yMin: yMin, yMax: yMax };

      function toX(mx) { return pad.left + ((mx - xMin) / (xMax - xMin)) * pw; }
      function toY(my) { return pad.top + ph - ((my - yMin) / (yMax - yMin)) * ph; }

      /* Grid and ticks */
      ctx.save();
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.fillStyle = COLORS.muted;
      ctx.font = '500 13px "JetBrains Mono", monospace';

      var xTicks = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
      xTicks.forEach(function (xt) {
        var gx = toX(xt);
        ctx.beginPath();
        ctx.moveTo(gx, pad.top);
        ctx.lineTo(gx, pad.top + ph);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(xt.toFixed(1), gx, pad.top + ph + 19);
      });

      var yTicks = [-1.0, -0.5, 0.0, 0.5, 1.0];
      yTicks.forEach(function (yt) {
        var gy = toY(yt);
        ctx.beginPath();
        ctx.moveTo(pad.left, gy);
        ctx.lineTo(pad.left + pw, gy);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(yt.toFixed(1), pad.left - 8, gy + 4);
      });

      /* Subtle within-family connectors matching Slide 3 */
      function linkIds(id1, id2) {
        var a = findModel(id1);
        var b = findModel(id2);
        ctx.beginPath();
        ctx.moveTo(toX(a.x), toY(a.y));
        ctx.lineTo(toX(b.x), toY(b.y));
        ctx.stroke();
      }
      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.2;
      linkIds("genie_crpa", "genie_ha");
      linkIds("genie_ha", "genie_nores");
      linkIds("genie_base", "genie_nores");
      linkIds("nuwro_lfg", "nuwro_253");
      linkIds("neut_58", "neut_dcc");
      ctx.setLineDash([]);

      /* Track placed overlay label bounding boxes to prevent collisions on narrow screens */
      var occupiedBoxes = [];

      /* Mode-specific geometric overlays */
      if (state.mode === "zeroshot" || state.mode === "geodesic") {
        var trainPts = CORE_MODELS.filter(function (m) { return m.id !== "gibuu_2025"; });
        var hull = convexHull(trainPts);
        ctx.save();
        ctx.fillStyle = "rgba(96, 165, 250, 0.09)";
        ctx.strokeStyle = "rgba(96, 165, 250, 0.45)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        hull.forEach(function (pt, idx) {
          if (idx === 0) ctx.moveTo(toX(pt.x), toY(pt.y));
          else ctx.lineTo(toX(pt.x), toY(pt.y));
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      if (state.mode === "interpolate") {
        var mA = findModel(state.genAId);
        var mB = findModel(state.genBId);
        var ax = toX(mA.x), ay = toY(mA.y);
        var bx = toX(mB.x), by = toY(mB.y);
        var mx = ax + state.alpha * (bx - ax);
        var my = ay + state.alpha * (by - ay);

        ctx.save();
        ctx.strokeStyle = COLORS.lep;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();

        ctx.fillStyle = "rgba(255, 200, 61, 0.25)";
        ctx.beginPath();
        ctx.arc(mx, my, 13, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = COLORS.lep;
        ctx.strokeStyle = COLORS.bg;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(mx, my, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = '700 13px "JetBrains Mono", monospace';
        var zLbl = "z\u2032(\u03b1=" + state.alpha.toFixed(2) + ")";
        var zBox = drawPillLabel(ctx, zLbl, clamp(mx, pad.left + 64, pad.left + pw - 64), clamp(my - 20, pad.top + 16, pad.top + ph - 16), "center", COLORS.lep, "rgba(15, 23, 42, 0.88)", "rgba(255, 200, 61, 0.35)");
        occupiedBoxes.push(zBox);
        ctx.restore();
      }

      if (state.mode === "zeroshot") {
        var nuw = findModel("nuwro_253");
        var neu = findModel("neut_58");
        var crp = findModel("genie_crpa");
        var gib = findModel("gibuu_2025");
        var ha = findModel("genie_ha");

        var zx = 0.58 * nuw.x + 0.20 * neu.x + 0.15 * crp.x + 0.07 * ha.x;
        var zy = 0.58 * nuw.y + 0.20 * neu.y + 0.15 * crp.y + 0.07 * ha.y;
        var sx = toX(zx), sy = toY(zy);

        var rays = [
          { m: nuw, w: "58%", col: COLORS.nuwro },
          { m: neu, w: "20%", col: COLORS.neut },
          { m: crp, w: "15%", col: COLORS.genie }
        ];
        rays.forEach(function (r) {
          ctx.save();
          ctx.strokeStyle = r.col;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(toX(r.m.x), toY(r.m.y));
          ctx.lineTo(sx, sy);
          ctx.stroke();
          ctx.font = '700 13px "JetBrains Mono", monospace';
          drawTextWithHalo(ctx, r.w, 0.5 * (toX(r.m.x) + sx), 0.5 * (toY(r.m.y) + sy) - 6, "center", r.col);
          ctx.restore();
        });

        ctx.save();
        ctx.strokeStyle = COLORS.gibuu;
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(toX(gib.x), toY(gib.y));
        ctx.stroke();
        ctx.restore();

        ctx.save();
        ctx.fillStyle = "rgba(248, 250, 252, 0.22)";
        ctx.beginPath();
        ctx.arc(sx, sy, 13, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = COLORS.hadron;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(sx, sy, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.font = '700 13px "JetBrains Mono", monospace';
        var hullBox = drawPillLabel(ctx, "z*_hull (384 ev)", clamp(sx, pad.left + 72, pad.left + pw - 72), clamp(sy - 20, pad.top + 16, pad.top + ph - 16), "center", COLORS.ink, "rgba(15, 23, 42, 0.88)", "rgba(248, 113, 113, 0.42)");
        occupiedBoxes.push(hullBox);
        ctx.restore();
      }

      if (state.mode === "geodesic") {
        var narrow = w < 440;

        /* 1. Schematic 2D projection of Riemannian geodesic curve shooting past hull */
        if (state.geoFocus === "both" || state.geoFocus === "geodesic") {
          ctx.save();
          ctx.strokeStyle = COLORS.hadron;
          ctx.lineWidth = 2.6;
          ctx.beginPath();
          GEODESIC_POINTS.forEach(function (gp, idx) {
            if (idx === 0) ctx.moveTo(toX(gp.x), toY(gp.y));
            else ctx.lineTo(toX(gp.x), toY(gp.y));
          });
          ctx.stroke();

          var cur = interpGeodesic(state.geoStep);
          var gx = toX(cur.x);
          var gy = toY(cur.y);
          ctx.fillStyle = "rgba(248, 113, 113, 0.28)";
          ctx.beginPath();
          ctx.arc(gx, gy, 13, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = COLORS.hadron;
          ctx.strokeStyle = COLORS.ink;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(gx, gy, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          ctx.font = '700 13px "JetBrains Mono", monospace';
          var geoLbl = narrow
            ? ("s=" + cur.s.toFixed(2) + "\u03c3 (+" + Math.round(cur.dw) + " MeV)")
            : ("s=" + cur.s.toFixed(2) + "\u03c3 (+" + Math.round(cur.dw) + " MeV)");
          var geoTw = ctx.measureText(geoLbl).width + 14;
          var geoX = clamp(gx - 6, pad.left + 6, pad.left + pw - geoTw - 6);
          var geoY = clamp(gy - 25, pad.top + 14, pad.top + ph - 18);
          var geoBox = drawPillLabel(ctx, geoLbl, geoX, geoY, "left", COLORS.hadron, "rgba(15, 23, 42, 0.90)", "rgba(248, 113, 113, 0.42)");
          occupiedBoxes.push(geoBox);
          ctx.restore();
        }

        /* 2. 112D Chimera FSI surgery arc from GiBUU donor onto GENIE G18_10a host */
        if (state.geoFocus === "both" || state.geoFocus === "surgery") {
          var host = findModel("genie_ha");
          var donor = findModel("gibuu_2025");
          var hx = toX(host.x), hy = toY(host.y);
          var dx = toX(donor.x), dy = toY(donor.y);
          var cpx = 0.5 * (hx + dx) + (narrow ? 10 : 20);
          var cpy = Math.min(hy, dy) - (narrow ? 62 : 76);

          ctx.save();
          ctx.strokeStyle = COLORS.gibuu;
          ctx.lineWidth = 2.4;
          ctx.setLineDash([7, 4]);
          ctx.beginPath();
          ctx.moveTo(dx, dy);
          ctx.quadraticCurveTo(cpx, cpy, hx, hy);
          ctx.stroke();
          ctx.setLineDash([]);

          /* Arrowhead arriving at host */
          var ang = Math.atan2(hy - cpy, hx - cpx);
          ctx.fillStyle = COLORS.gibuu;
          ctx.beginPath();
          ctx.moveTo(hx, hy);
          ctx.lineTo(hx - 10 * Math.cos(ang - 0.35), hy - 10 * Math.sin(ang - 0.35));
          ctx.lineTo(hx - 10 * Math.cos(ang + 0.35), hy - 10 * Math.sin(ang + 0.35));
          ctx.closePath();
          ctx.fill();

          /* Place Chimera pill cleanly ABOVE the Bezier midpoint, nudged clear of geodesic pill */
          ctx.font = '700 13px "DM Sans", sans-serif';
          var graftLbl = narrow
            ? "112D Chimera (218\u2192192 MeV)"
            : "112D Chimera FSI graft (\u27e8Tp\u27e9: 218 \u2192 192 MeV)";
          var graftHalf = ctx.measureText(graftLbl).width * 0.5 + 8;
          var midX = 0.25 * dx + 0.5 * cpx + 0.25 * hx;
          var midY = 0.25 * dy + 0.5 * cpy + 0.25 * hy;
          var gxPos = clamp(midX + (narrow ? 28 : 0), pad.left + graftHalf + 4, pad.left + pw - graftHalf - 4);
          var gyPos = clamp(midY - 18, pad.top + 16, pad.top + ph - 18);
          var candGraft = { x: gxPos - graftHalf, y: gyPos - 10, w: graftHalf * 2, h: 21 };
          for (var gi = 0; gi < occupiedBoxes.length; gi++) {
            if (boxesOverlap(candGraft, occupiedBoxes[gi], 4)) {
              gyPos = clamp(occupiedBoxes[gi].y + occupiedBoxes[gi].h + 15, pad.top + 16, pad.top + ph - 18);
              candGraft.y = gyPos - 10;
            }
          }
          var graftBox = drawPillLabel(ctx, graftLbl, gxPos, gyPos, "center", COLORS.gibuu, "rgba(15, 23, 42, 0.90)", "rgba(255, 200, 61, 0.38)");
          occupiedBoxes.push(graftBox);
          ctx.restore();
        }

        /* Explicit schematic 2D geodesic projection badge in empty bottom-left corner */
        ctx.save();
        ctx.font = '500 13px "DM Sans", sans-serif';
        var schLbl = narrow ? "Schematic 2D projection" : "Schematic 2D geodesic projection";
        var schBox = drawPillLabel(ctx, schLbl, pad.left + 8, pad.top + ph - 16, "left", COLORS.muted, "rgba(15, 23, 42, 0.86)", "rgba(148, 163, 184, 0.28)");
        occupiedBoxes.push(schBox);
        ctx.restore();
      }

      /* Draw model markers and crisp non-overlapping 13px labels clamped strictly inside the plot box */
      var models = activeModels();
      var compactLabels = w < 520;
      var compactNames = {
        genie_ha: "G18_10a",
        genie_incl: "INCL++",
        genie_crpa: "CRPA21",
        neut_58: "NEUT 5.8",
        nuwro_253: "NuWro 25.3",
        gibuu_2025: "GiBUU"
      };

      models.forEach(function (m) {
        var mx = toX(m.x);
        var my = toY(m.y);
        var isSelected = (state.mode === "inspect" && (m.id === state.selectedId || m.id === state.hoverId)) ||
          (state.mode === "interpolate" && (m.id === state.genAId || m.id === state.genBId)) ||
          (state.mode === "zeroshot" && m.id === "gibuu_2025");

        drawMarker(ctx, m.family, mx, my, m.isStreamA ? 6.2 : 7.2, Boolean(m.isStreamA), isSelected);

        /* Label rendering */
        var showLabel = !compactLabels || isSelected || Boolean(compactNames[m.id]);
        /* On narrow geodesic view, suppress non-essential secondary labels if too crowded */
        if (state.mode === "geodesic" && w < 420 && m.id !== "genie_ha" && m.id !== "gibuu_2025" && m.id !== "genie_crpa" && m.id !== "neut_58" && m.id !== "nuwro_253") {
          showLabel = false;
        }
        if (showLabel) {
          ctx.save();
          ctx.font = (isSelected ? "700" : "500") + ' 13px "DM Sans", sans-serif';
          var labelText = (compactLabels && compactNames[m.id]) ? compactNames[m.id] : m.shortName;
          var textW = ctx.measureText(labelText).width;

          var align = m.align || "left";
          var lx = m.lx || 10;
          var ly = m.ly || 4;

          /* Geodesic mode offsets: push GENIE G18_10a & CRPA21 clearly below arc & geodesic path */
          if (state.mode === "geodesic" && m.id === "genie_ha") {
            align = "left";
            lx = 10;
            ly = 20;
          } else if (state.mode === "geodesic" && m.id === "genie_crpa") {
            align = "center";
            lx = -6;
            ly = 20;
          } else if (compactLabels && m.id === "genie_crpa") {
            align = "left";
            lx = -14;
            ly = -16;
          } else if (compactLabels && m.id === "genie_incl") {
            align = "right";
            lx = -10;
            ly = 4;
          } else if (compactLabels && m.id === "genie_ha") {
            align = "left";
            lx = 10;
            ly = 16;
          } else if (compactLabels && m.id === "nuwro_253") {
            align = "center";
            lx = 0;
            ly = -13;
          }

          var rawX = mx + lx;
          var leftBound = pad.left + 6;
          var rightBound = pad.left + pw - 6;
          var clampedX = rawX;
          if (align === "left") {
            clampedX = clamp(rawX, leftBound, rightBound - textW);
          } else if (align === "right") {
            clampedX = clamp(rawX, leftBound + textW, rightBound);
          } else {
            clampedX = clamp(rawX, leftBound + textW * 0.5, rightBound - textW * 0.5);
          }
          var clampedY = clamp(my + ly, pad.top + 16, pad.top + ph - 8);

          /* Nudge vertically if colliding with an existing overlay pill or model label */
          var boxLeft = align === "left" ? clampedX : (align === "right" ? clampedX - textW : clampedX - textW * 0.5);
          var lblBox = { x: boxLeft, y: clampedY - 12, w: textW, h: 15 };
          for (var oi = 0; oi < occupiedBoxes.length; oi++) {
            if (boxesOverlap(lblBox, occupiedBoxes[oi], 2)) {
              var tryDown = clamp(occupiedBoxes[oi].y + occupiedBoxes[oi].h + 14, pad.top + 16, pad.top + ph - 8);
              var tryUp = clamp(occupiedBoxes[oi].y - 5, pad.top + 16, pad.top + ph - 8);
              clampedY = Math.abs(tryDown - (my + ly)) <= Math.abs(tryUp - (my + ly)) ? tryDown : tryUp;
              lblBox.y = clampedY - 12;
            }
          }
          occupiedBoxes.push(lblBox);

          drawTextWithHalo(ctx, labelText, clampedX, clampedY, align, isSelected ? COLORS.ink : COLORS.muted, "rgba(15, 23, 42, 0.92)", 3.8);
          ctx.restore();
        }
      });

      /* Axis frame and titles */
      ctx.save();
      ctx.strokeStyle = COLORS.axis;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(pad.left, pad.top, pw, ph);

      ctx.fillStyle = COLORS.ink;
      ctx.font = '600 13px "DM Sans", sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Latent coordinate 1 (Euclidean MDS)", pad.left + pw * 0.5, h - 10);

      ctx.translate(18, pad.top + ph * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("Latent coordinate 2 (MDS)", 0, 0);
      ctx.restore();
    }

    function hitTestModel(clientX, clientY) {
      if (!state.plotBox) return null;
      var rect = canvas.getBoundingClientRect();
      var px = clientX - rect.left;
      var py = clientY - rect.top;
      var b = state.plotBox;
      var models = activeModels();
      var best = null;
      var bestD = 22;
      models.forEach(function (m) {
        var sx = b.pad.left + ((m.x - b.xMin) / (b.xMax - b.xMin)) * b.pw;
        var sy = b.pad.top + b.ph - ((m.y - b.yMin) / (b.yMax - b.yMin)) * b.ph;
        var d = Math.hypot(px - sx, py - sy);
        if (d < bestD) {
          bestD = d;
          best = m;
        }
      });
      return best;
    }

    function syncSubbars() {
      barInspect.hidden = state.mode !== "inspect";
      barInterp.hidden = state.mode !== "interpolate";
      barZero.hidden = state.mode !== "zeroshot";
      barGeo.hidden = state.mode !== "geodesic";
    }

    function renderAll() {
      syncSubbars();
      renderInspector();
      renderCanvas();
    }

    modeButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.mode = btn.getAttribute("data-manifold-mode") || "inspect";
        modeButtons.forEach(function (b) {
          var active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderAll();
      });
    });

    geoFocusButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.geoFocus = btn.getAttribute("data-geo-focus") || "both";
        geoFocusButtons.forEach(function (b) {
          var active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        renderAll();
      });
    });

    streamAToggle.addEventListener("change", function () {
      state.showStreamA = streamAToggle.checked;
      populateSelects();
      renderAll();
    });

    modelSelect.addEventListener("change", function () {
      state.selectedId = modelSelect.value;
      renderAll();
    });

    genASelect.addEventListener("change", function () {
      state.genAId = genASelect.value;
      renderAll();
    });

    genBSelect.addEventListener("change", function () {
      state.genBId = genBSelect.value;
      renderAll();
    });

    alphaEl.addEventListener("input", function () {
      state.alpha = Number(alphaEl.value);
      alphaValEl.textContent = state.alpha.toFixed(2);
      renderAll();
    });

    geoStepEl.addEventListener("input", function () {
      state.geoStep = Number(geoStepEl.value);
      var gp = interpGeodesic(state.geoStep);
      geoValEl.textContent = gp.s.toFixed(2) + "\u03c3 (+" + Math.round(gp.dw) + " MeV)";
      renderAll();
    });

    canvas.addEventListener("pointermove", function (e) {
      var hit = hitTestModel(e.clientX, e.clientY);
      var nextHover = hit ? hit.id : null;
      if (hit) {
        coordsEl.textContent = hit.name + "  (" + hit.x.toFixed(2) + ", " + hit.y.toFixed(2) + ")";
      } else {
        coordsEl.textContent = "Pearson r = 0.967, Spearman \u03c1 = 0.944 (55 pairs)";
      }
      if (nextHover !== state.hoverId) {
        state.hoverId = nextHover;
        renderAll();
      }
    });

    canvas.addEventListener("pointerleave", function () {
      if (state.hoverId !== null) {
        state.hoverId = null;
        coordsEl.textContent = "Pearson r = 0.967, Spearman \u03c1 = 0.944 (55 pairs)";
        renderAll();
      }
    });

    canvas.addEventListener("click", function (e) {
      var hit = hitTestModel(e.clientX, e.clientY);
      if (!hit) return;
      state.selectedId = hit.id;
      modelSelect.value = hit.id;
      if (state.mode !== "inspect") {
        state.mode = "inspect";
        modeButtons.forEach(function (b) {
          var active = b.getAttribute("data-manifold-mode") === "inspect";
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
      }
      renderAll();
    });

    populateSelects();

    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(renderCanvas).observe(canvas);
    } else {
      window.addEventListener("resize", renderCanvas);
    }

    renderAll();
  }

  if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", function () {
      initKinematicsSandbox();
      initDpStepper();
      initManifoldExplorer();
    });
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      FLAVORS: FLAVORS,
      TARGETS: TARGETS,
      M_P: M_P,
      M_N: M_N,
      M_NUC_AVG: M_NUC_AVG,
      M_MU: M_MU,
      M_E: M_E,
      M_PI: M_PI,
      M_PI0: M_PI0,
      exactConeGeometry: exactConeGeometry,
      classifyRegime: classifyRegime,
      formatNucleus: formatNucleus,
      CORE_MODELS: CORE_MODELS,
      STREAM_A_MODELS: STREAM_A_MODELS
    };
  }
})();
