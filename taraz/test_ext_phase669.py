#!/usr/bin/env python3
"""Phase 669 tests: planetpos. JPL elements, known orbital facts."""
import math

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


# Earth at J2000 (2000-01-01 12:00 TT ~ JD 2451545.0): distance near
# perihelion (early January) about 0.983 AU; heliocentric ecliptic
# longitude about 100.4 degrees (Sun seen at about 280.4).
src = "[xyz, info] = planetpos('Earth', 2451545.0); "
assert abs(num(src + "x = info.julianDate;") - 2451545.0) < 1e-9
assert abs(num(src + "x = info.distanceAU;") - 0.9833) < 0.002
assert abs(num(src + "x = info.eclipticLonDeg;") - 100.4) < 0.5
assert abs(num(src + "x = info.semiMajorAxisAU;") - 1.0) < 0.001
assert abs(num(src + "x = info.periodYears;") - 1.0) < 0.001
assert abs(num(src + "x = info.perihelionAU;") - 0.9833) < 0.001
assert abs(num(src + "x = info.aphelionAU;") - 1.0167) < 0.001
v = val(src, "xyz")
assert v.shape == (1, 3)
assert abs(math.sqrt(float((v ** 2).sum()))
           - num(src + "x = info.distanceAU;")) < 1e-12
assert math.isnan(num(src + "x = info.elongationDeg;"))
# Earth distance stays within [perihelion, aphelion] all year.
for date in ("2026-01-03", "2026-04-01", "2026-07-04", "2026-10-01"):
    s = f"[xyz, info] = planetpos('زمین', '{date}'); "
    r = num(s + "x = info.distanceAU;")
    assert 0.983 < r < 1.017, date
# Mars: a = 1.524 AU, period 1.881 years, e = 0.0934.
src = "[xyz, info] = planetpos('مریخ', '2026-12-22'); "
assert val(src + "x = info.nameEn;", "x") == "Mars"
assert abs(num(src + "x = info.semiMajorAxisAU;") - 1.5237) < 0.001
assert abs(num(src + "x = info.periodYears;") - 1.8808) < 0.002
assert abs(num(src + "x = info.eccentricity;") - 0.0934) < 0.001
r = num(src + "x = info.distanceAU;")
assert num(src + "x = info.perihelionAU;") <= r \
    <= num(src + "x = info.aphelionAU;")
# Geocentric distance obeys the triangle inequality with 1 AU.
gd = num(src + "x = info.geocentricDistanceAU;")
assert abs(r - 1) - 0.02 < gd < r + 1.02
assert 0 <= num(src + "x = info.elongationDeg;") <= 180
assert 0 <= num(src + "x = info.raDeg;") < 360
assert -90 <= num(src + "x = info.decDeg;") <= 90
assert abs(num(src + "x = info.lightTimeMin;") - gd * 8.3167) < 0.01
# Mercury is the most eccentric and fastest; Neptune the slowest.
src = "[xyz, info] = planetpos(1, '2026-06-01'); "
assert val(src + "x = info.name;", "x") == "عطارد"
assert abs(num(src + "x = info.eccentricity;") - 0.2056) < 0.001
assert abs(num(src + "x = info.periodYears;") - 0.2408) < 0.001
src = "[xyz, info] = planetpos('Neptune', '2026-06-01'); "
assert abs(num(src + "x = info.periodYears;") - 164.8) < 1.0
assert abs(num(src + "x = info.semiMajorAxisAU;") - 30.07) < 0.05
# Jupiter period 11.86 years; Saturn 29.45.
src = "[xyz, info] = planetpos('Jupiter', '2026-06-01'); "
assert abs(num(src + "x = info.periodYears;") - 11.86) < 0.05
src = "[xyz, info] = planetpos('Saturn', '2026-06-01'); "
assert abs(num(src + "x = info.periodYears;") - 29.45) < 0.1
# Kepler consistency: r = a(1-e cos E) is implied by true anomaly:
# r = a(1-e^2)/(1+e cos nu).
src = "[xyz, info] = planetpos('Venus', '2026-03-15 06:00'); "
a_ = num(src + "x = info.semiMajorAxisAU;")
e_ = num(src + "x = info.eccentricity;")
nu = math.radians(num(src + "x = info.trueAnomalyDeg;"))
r = num(src + "x = info.distanceAU;")
assert abs(r - a_ * (1 - e_ ** 2) / (1 + e_ * math.cos(nu))) < 1e-9
expect_error("[xyz, info] = planetpos('Pluto', '2026-01-01');")
expect_error("[xyz, info] = planetpos(9, '2026-01-01');")
expect_error("[xyz, info] = planetpos('Mars', '1700-01-01');")
expect_error("[xyz, info] = planetpos('Mars', '22/12/2026');")
print("phase 669 planetpos: all tests passed")
