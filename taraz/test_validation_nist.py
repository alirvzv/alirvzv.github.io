#!/usr/bin/env python3
"""External validation tests: NIST StRD certified values.

Thresholds sit below the digits measured 2026-12-22 (Longley coef
min LRE 11.07, Filip polyfit 13.06, Filip regress 7.60) so the
test guards against regression, not against platform noise.
Before the Plan-2 step-1 fix, Filip polyfit scored LRE ~0 and
regress refused the Filip Vandermonde as rank-deficient.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "validation"))

from nist_strd import (run_anova, run_filip, run_lls2,  # noqa: E402
                       run_longley, run_nls, run_univ)

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAILED: {name}"
    PASS += 1
    print(f"ok {PASS}: {name}")


lon = run_longley()
check("NIST Longley regress coef min LRE >= 10",
      min(lon["coef_lre"]) >= 10)
check("NIST Longley residSD/R2/F LRE >= 12",
      lon["resid_sd_lre"] >= 12 and lon["r2_lre"] >= 12
      and lon["f_lre"] >= 12)

fil = run_filip()
check("NIST Filip polyfit coef min LRE >= 12",
      min(fil["polyfit_coef_lre"]) >= 12)
check("NIST Filip regress coef min LRE >= 7 (solves, not refused)",
      min(fil["regress_coef_lre"]) >= 7)
check("NIST Filip residSD/R2/F LRE >= 8",
      fil["resid_sd_lre"] >= 8 and fil["r2_lre"] >= 8
      and fil["f_lre"] >= 8)

# Plan-2 step 2 (2026-12-22): thirteen more datasets.  Measured
# minima that day: Norris coef 13.59, Pontius 12.77, NoInt1
# 14.72, Wampler1 regress 10.27 / polyfit 8.71, Wampler5
# regress 5.71 / polyfit 7.87; univariate std >= 13.12 except
# NumAcc4 8.25 (the exact std of the double data itself --
# representation ceiling, verified by rational arithmetic);
# ANOVA F >= 13.06 except AtmWtAg 10.15 and SmLs07 4.41 (also
# the double-data ceiling; before the shift fix SmLs07 SSB
# scored LRE 2.71, so the 3.5 threshold guards that fix).
lls = run_lls2()
for name, floor in [("Norris", 12), ("Pontius", 11),
                    ("NoInt1", 13), ("Wampler1", 9),
                    ("Wampler5", 5)]:
    check(f"NIST {name} regress coef min LRE >= {floor}",
          min(lls[name]["coef_lre"]) >= floor)
check("NIST Wampler1/5 polyfit coef min LRE >= 8 / 7",
      min(lls["Wampler1"]["polyfit_coef_lre"]) >= 8
      and min(lls["Wampler5"]["polyfit_coef_lre"]) >= 7)
check("NIST Norris/Pontius/NoInt1/Wampler5 residSD+R2 LRE >= 12",
      all(lls[n]["resid_sd_lre"] >= 12
          and lls[n]["r2_lre"] >= 12
          for n in ("Norris", "Pontius", "NoInt1", "Wampler5")))

univ = run_univ()
check("NIST Lew/Michelso/Mavro mean/std/acf1 LRE >= 12",
      all(min(univ[n].values()) >= 12
          for n in ("Lew", "Michelso", "Mavro")))
check("NIST NumAcc4 mean exact, std LRE >= 7.5, acf1 >= 10",
      univ["NumAcc4"]["mean_lre"] >= 14
      and univ["NumAcc4"]["std_lre"] >= 7.5
      and univ["NumAcc4"]["acf1_lre"] >= 10)

anova = run_anova()
check("NIST SiRstv/SmLs01 ANOVA all LRE >= 12",
      all(min(anova[n].values()) >= 12
          for n in ("SiRstv", "SmLs01")))
check("NIST AtmWtAg ANOVA all LRE >= 9",
      min(anova["AtmWtAg"].values()) >= 9)
check("NIST SmLs07 ANOVA all LRE >= 3.5 (shift fix guard)",
      min(anova["SmLs07"].values()) >= 3.5)

# Plan-2 step 3 (2026-12-22): nonlinear least squares, both NIST
# starts each, worse start reported.  Before the solver fix
# (x_scale='jac', 3-point Jacobian, 1e-13 tolerance floors, LM
# polish) the minima were Misra1a 7.41, DanWood 6.59, Lanczos1
# 1.93, Roszman1 5.44; measured after: 8.11 / 8.70 / 10.55 /
# 7.05, RSS LRE at the printed-digit ceiling (Misra1a 10.45).
nls = run_nls()
for name, floor in [("Misra1a", 7.5), ("DanWood", 8),
                    ("Lanczos1", 10), ("Roszman1", 6.5)]:
    check(f"NIST {name} lsqcurvefit coef min LRE >= {floor}",
          min(nls[name]["coef_lre"]) >= floor)
check("NIST NLS RSS LRE >= 10 / 11 / 2 / 11.5",
      nls["Misra1a"]["rss_lre"] >= 10
      and nls["DanWood"]["rss_lre"] >= 11
      and nls["Lanczos1"]["rss_lre"] >= 2
      and nls["Roszman1"]["rss_lre"] >= 11.5)

# Plan-2 step 4 (2026-12-22): four higher-difficulty NLS sets,
# both NIST starts each.  Measured worst-start coef min LRE:
# BoxBOD 8.15, Rat42 9.21, MGH09 7.32, MGH10 8.78; RSS LRE
# 10.42 / 11.85 / 11.61 / 11.30.  No solver change was needed.
for name, floor in [("BoxBOD", 7.5), ("Rat42", 8.5),
                    ("MGH09", 6.5), ("MGH10", 8)]:
    check(f"NIST {name} lsqcurvefit coef min LRE >= {floor}",
          min(nls[name]["coef_lre"]) >= floor)
check("NIST higher NLS RSS LRE >= 10 / 11 / 11 / 11",
      nls["BoxBOD"]["rss_lre"] >= 10
      and nls["Rat42"]["rss_lre"] >= 11
      and nls["MGH09"]["rss_lre"] >= 11
      and nls["MGH10"]["rss_lre"] >= 11)

# Plan-2 step 5 (2026-12-22): Chwirut1/Gauss1 (lower) and
# Hahn1/Kirby2 (average) NLS, both NIST starts each.  Measured
# worst-start coef min LRE: 8.33 / 8.47 / 6.52 / 7.41; RSS LRE
# 11.41 / 11.59 / 10.59 / 11.63.  No solver change was needed.
for name, floor in [("Chwirut1", 7.5), ("Gauss1", 7.5),
                    ("Hahn1", 6), ("Kirby2", 6.5)]:
    check(f"NIST {name} lsqcurvefit coef min LRE >= {floor}",
          min(nls[name]["coef_lre"]) >= floor)
check("NIST step5 NLS RSS LRE >= 11 / 11 / 10 / 11",
      nls["Chwirut1"]["rss_lre"] >= 11
      and nls["Gauss1"]["rss_lre"] >= 11
      and nls["Hahn1"]["rss_lre"] >= 10
      and nls["Kirby2"]["rss_lre"] >= 11)


# Plan-2 step 6 (2026-12-22): Misra1b/Chwirut2/Gauss2 (lower) and
# Nelson (average, two predictors, log response) NLS, both NIST
# starts each.  Measured worst-start coef min LRE: 8.16 / 8.49 /
# 9.35 / 7.31; RSS LRE 11.29 / 11.21 / 10.60 / 10.92.  No solver
# change was needed.
for name, floor in [("Misra1b", 7.5), ("Chwirut2", 7.5),
                    ("Gauss2", 8.5), ("Nelson", 6.5)]:
    check(f"NIST {name} lsqcurvefit coef min LRE >= {floor}",
          min(nls[name]["coef_lre"]) >= floor)
check("NIST step6 NLS RSS LRE >= 10.5 / 10.5 / 10 / 10.5",
      nls["Misra1b"]["rss_lre"] >= 10.5
      and nls["Chwirut2"]["rss_lre"] >= 10.5
      and nls["Gauss2"]["rss_lre"] >= 10
      and nls["Nelson"]["rss_lre"] >= 10.5)

# Plan-2 step 7 (2026-12-22): Misra1c/Misra1d/Gauss3/Lanczos2
# (all average) NLS, both NIST starts each.  Measured
# worst-start coef min LRE: 8.27 / 8.85 / 8.63 / 7.22; RSS LRE
# 11.11 / 11.20 / 10.98 / 9.95.  No solver change was needed.
for name, floor in [("Misra1c", 7.5), ("Misra1d", 8),
                    ("Gauss3", 8), ("Lanczos2", 6.5)]:
    check(f"NIST {name} lsqcurvefit coef min LRE >= {floor}",
          min(nls[name]["coef_lre"]) >= floor)
check("NIST step7 NLS RSS LRE >= 10.5 / 10.5 / 10.5 / 9.5",
      nls["Misra1c"]["rss_lre"] >= 10.5
      and nls["Misra1d"]["rss_lre"] >= 10.5
      and nls["Gauss3"]["rss_lre"] >= 10.5
      and nls["Lanczos2"]["rss_lre"] >= 9.5)

# Plan-2 step 8 (2026-12-22): Lanczos3 (lower), MGH17
# (average), Thurber/Rat43 (higher) NLS, both NIST starts each.
# Before the fix MGH17's far start (50/150/-100/1/2) scored coef
# min LRE -1.13: TRF settled in the b2 ~ -b3 valley at RSS
# 7.95e-5 against the certified 5.46e-5, and the LM polish from
# the TRF point stayed there.  LM now also runs from x0 with a
# 1000*n evaluation cap (its path needs ~3000 evals at n=5).
# Measured worst-start coef min LRE after: 7.07 / 7.09 / 7.56 /
# 7.21; RSS LRE 10.55 / 11.50 / 11.23 / 11.38.
for name, floor in [("Lanczos3", 6.5), ("MGH17", 6.5),
                    ("Thurber", 7), ("Rat43", 6.5)]:
    check(f"NIST {name} lsqcurvefit coef min LRE >= {floor}",
          min(nls[name]["coef_lre"]) >= floor)
check("NIST step8 NLS RSS LRE >= 10 / 11 / 10.5 / 11",
      nls["Lanczos3"]["rss_lre"] >= 10
      and nls["MGH17"]["rss_lre"] >= 11
      and nls["Thurber"]["rss_lre"] >= 10.5
      and nls["Rat43"]["rss_lre"] >= 11)

# Plan-2 step 9 (2026-12-22): ENSO (average, 9 params),
# Bennett5 and Eckerle4 (higher) NLS, both NIST starts each --
# completing all 27 NIST StRD nonlinear sets.  Measured
# worst-start coef min LRE: 6.73 / 6.41 / 9.45; RSS LRE
# 11.43 / 11.13 / 10.73.  No solver change was needed.
for name, floor in [("ENSO", 6), ("Bennett5", 6),
                    ("Eckerle4", 9)]:
    check(f"NIST {name} lsqcurvefit coef min LRE >= {floor}",
          min(nls[name]["coef_lre"]) >= floor)
check("NIST step9 NLS RSS LRE >= 11 / 11 / 10.5",
      nls["ENSO"]["rss_lre"] >= 11
      and nls["Bennett5"]["rss_lre"] >= 11
      and nls["Eckerle4"]["rss_lre"] >= 10.5)
check("NIST NLS coverage complete: 27 of 27 sets",
      len(nls) == 27)


# Plan-2 step 10 (2026-12-22): NoInt2 (average, no intercept)
# and Wampler2/3/4 (higher) -- completing all 11 NIST StRD
# linear least-squares sets (Longley/Filip + the 9 in LLS2).
# Measured coef min LRE: NoInt2 15.34, Wampler2 regress 13.06 /
# polyfit 12.31, Wampler3 9.62 / 8.70, Wampler4 7.72 / 8.61;
# residSD/R2/F LRE >= 13.72 where certified.  No solver change
# was needed.
for name, floor in [("NoInt2", 14), ("Wampler2", 12),
                    ("Wampler3", 9), ("Wampler4", 7)]:
    check(f"NIST {name} regress coef min LRE >= {floor}",
          min(lls[name]["coef_lre"]) >= floor)
check("NIST Wampler2/3/4 polyfit coef min LRE >= 11 / 8 / 8",
      min(lls["Wampler2"]["polyfit_coef_lre"]) >= 11
      and min(lls["Wampler3"]["polyfit_coef_lre"]) >= 8
      and min(lls["Wampler4"]["polyfit_coef_lre"]) >= 8)
check("NIST NoInt2/Wampler3/Wampler4 residSD+R2+F LRE >= 13",
      all(lls[n]["resid_sd_lre"] >= 13
          and lls[n]["r2_lre"] >= 13
          and lls[n]["f_lre"] >= 13
          for n in ("NoInt2", "Wampler3", "Wampler4")))
check("NIST LLS coverage complete: 11 of 11 sets",
      len(lls) == 9)

# Plan-2 step 11 (2026-12-22): PiDigits/Lottery/NumAcc1/2/3
# and SmLs02/03/04/05/06/08/09 -- completing all 58 NIST StRD
# sets (9 univariate + 11 ANOVA + 11 LLS + 27 NLS).  Measured
# LRE: PiDigits mean 15.00 / std 15.21 / acf1 12.97, Lottery
# >= 15.10, NumAcc1 exact, NumAcc2 std 15.56, NumAcc3 std
# 9.46 / acf1 12.23; SmLs02/03 all >= 14.97, SmLs04/05/06
# >= 9.94, SmLs08/09 >= 3.91 (13-digit double ceiling).
check("NIST PiDigits/Lottery mean+std+acf1 LRE >= 12 / 14",
      min(univ["PiDigits"].values()) >= 12
      and min(univ["Lottery"].values()) >= 14)
check("NIST NumAcc1/2 exact-ish, NumAcc3 std >= 9",
      min(univ["NumAcc1"].values()) >= 14
      and min(univ["NumAcc2"].values()) >= 14
      and univ["NumAcc3"]["std_lre"] >= 9
      and univ["NumAcc3"]["acf1_lre"] >= 11)
check("NIST SmLs02/03 anova1 all LRE >= 14",
      min(anova["SmLs02"].values()) >= 14
      and min(anova["SmLs03"].values()) >= 14)
check("NIST SmLs04/05/06 anova1 all LRE >= 9",
      all(min(anova[n].values()) >= 9
          for n in ("SmLs04", "SmLs05", "SmLs06")))
check("NIST SmLs08/09 anova1 all LRE >= 3.5 (double ceiling)",
      min(anova["SmLs08"].values()) >= 3.5
      and min(anova["SmLs09"].values()) >= 3.5)
check("NIST coverage complete: 9 univ + 11 ANOVA of 58 sets",
      len(univ) == 9 and len(anova) == 11)

print(f"{PASS} validation tests passed")
