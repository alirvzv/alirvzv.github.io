#!/usr/bin/env python3
"""Phase 666 tests: climateidx. Known Koppen classes by construction."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def code(t, p, lat=35):
    src = (f"[code, info] = climateidx({t}, {p}, 'Latitude', {lat}); ")
    return val(src, "code"), src


# Tehran-like normals: cold semi-arid BSk, PET near 930 mm, and the
# hand-summed degree-days HDD 1992, CDD 1256, GDD10 2847.
c, src = code("[2 4 9 15 21 27 30 29 24 17 9 4]",
              "[50 40 45 35 15 3 1 1 2 15 40 50]", 35.7)
assert c == "BSk"
assert abs(num(src + "x = info.annualPrecipMm;") - 297) < 1e-9
assert abs(num(src + "x = info.meanTempC;") - 191 / 12) < 1e-9
assert 850 < num(src + "x = info.petMm;") < 1020
assert num(src + "x = info.heatingDegreeDays;") == 1992
assert num(src + "x = info.coolingDegreeDays;") == 1256
assert num(src + "x = info.growingDegreeDays10;") == 2847
assert val(src + "x = info.aridityClass;", "x") == "semi-arid"
# Water balance closes: AET + surplus = precip in equilibrium, and
# AET + deficit = PET.
aet = num(src + "x = info.aetMm;")
sur = num(src + "x = info.surplusMm;")
dfc = num(src + "x = info.deficitMm;")
pet = num(src + "x = info.petMm;")
assert abs(aet + sur - 297) < 1.0
assert abs(aet + dfc - pet) < 1e-6
mp = val(src + "x = info.monthlyPetMm;", "x")
assert mp.shape == (1, 12) and mp[0, 6] > mp[0, 0]  # July > January
# Tropical rainforest: always hot, always wet.
c, src = code("[27 27 27 27 27 27 27 27 27 27 27 27]",
              "[200 200 200 200 200 200 200 200 200 200 200 200]", 0)
assert c == "Af"
assert val(src + "x = info.aridityClass;", "x") == "humid"
# Hot desert.
c, _ = code("[20 22 26 30 34 37 39 38 34 29 24 21]",
            "[5 5 5 5 5 5 5 5 5 5 5 5]", 25)
assert c == "BWh"
# Ice cap and tundra.
c, _ = code("[-20 -18 -15 -10 -5 -2 2 0 -6 -12 -17 -19]",
            "[10 10 10 10 10 10 10 10 10 10 10 10]", 80)
assert c == "ET"
c, _ = code("[-30 -28 -25 -20 -15 -12 -10 -12 -16 -22 -27 -29]",
            "[5 5 5 5 5 5 5 5 5 5 5 5]", 85)
assert c == "EF"
# Oceanic Cfb: mild, wet all year, warmest month below 22.
c, _ = code("[5 6 9 12 16 19 21 21 18 13 8 6]",
            "[80 70 70 60 70 70 70 80 80 90 90 90]", 50)
assert c == "Cfb"
# Mediterranean Csa: dry hot summer, wet winter.
c, _ = code("[10 11 13 16 20 25 28 28 24 19 14 11]",
            "[90 80 70 50 25 5 1 2 20 60 90 100]", 38)
assert c == "Csa"
# Continental Dfb: cold winter, mild summer, wet all year.
c, _ = code("[-10 -8 -2 5 12 17 20 19 13 6 -2 -8]",
            "[40 35 40 45 55 70 80 75 60 50 45 40]", 55)
assert c == "Dfb"
# Monsoon Aw: hot, dry winter.
c, _ = code("[25 26 28 30 31 30 29 29 29 28 27 25]",
            "[5 5 10 30 120 250 300 280 200 80 20 5]", 15)
assert c == "Aw"
# Southern hemisphere seasons flip: dry Dec-Feb is dry summer (s).
c, _ = code("[28 28 26 22 18 15 14 16 19 22 25 27]",
            "[5 5 30 60 90 110 100 80 50 30 10 5]", -35)
assert c == "Csa"
# PCI: uniform rain gives 100/12 = 8.33; all rain in one month 100.
c, src = code("[20 20 20 20 20 20 20 20 20 20 20 20]",
              "[50 50 50 50 50 50 50 50 50 50 50 50]", 35)
assert abs(num(src + "x = info.precipConcentrationIndex;")
           - 100 / 12) < 1e-9
expect_error("[code, info] = climateidx([20 20 20], "
             "[50 50 50 50 50 50 50 50 50 50 50 50]);")
expect_error("[code, info] = climateidx([20 20 20 20 20 20 20 20 20 "
             "20 20 20], [50 50 50 50 50 -1 50 50 50 50 50 50]);")
expect_error("[code, info] = climateidx([20 20 20 20 20 20 20 20 20 "
             "20 20 20], [50 50 50 50 50 50 50 50 50 50 50 50], "
             "'Latitude', 95);")
print("phase 666 climateidx: all tests passed")
