#!/usr/bin/env python3
"""Phase 773 tests: greeks (full Black-Scholes sensitivities).

Independent reference: central finite differences of the closed-form
price/delta/gamma computed here with math.erf, plus textbook values
at S=K=100, T=1, r=0.05, sigma=0.2 (delta 0.6368306511756191,
gamma 0.018762017345846895, vega 37.52403469169379).
"""
import math

from mr import run_source, EvalError


def ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def price(S, K, T, r, sigma, q, kind):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) \
        / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "call":
        return (S * math.exp(-q * T) * ncdf(d1)
                - K * math.exp(-r * T) * ncdf(d2))
    return (K * math.exp(-r * T) * ncdf(-d2)
            - S * math.exp(-q * T) * ncdf(-d1))


def delta(S, K, T, r, sigma, q, kind):
    h = 1e-5 * S
    return (price(S + h, K, T, r, sigma, q, kind)
            - price(S - h, K, T, r, sigma, q, kind)) / (2 * h)


def gamma(S, K, T, r, sigma, q, kind):
    h = 1e-4 * S
    return (price(S + h, K, T, r, sigma, q, kind)
            - 2 * price(S, K, T, r, sigma, q, kind)
            + price(S - h, K, T, r, sigma, q, kind)) / h ** 2


def run(src):
    return run_source(src).env["g"].data[0][0]


def field(g, name):
    return float(g[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


g = run("g = greeks(100, 100, 1, 0.05, 0.2);")
assert abs(field(g, "price") - 10.450583572185565) < 1e-12
assert abs(field(g, "delta") - 0.6368306511756191) < 1e-12
assert abs(field(g, "gamma") - 0.018762017345846895) < 1e-14
assert abs(field(g, "vega") - 37.52403469169379) < 1e-10

# Every Greek against finite differences, call and put, with q > 0.
for kind in ("call", "put"):
    S, K, T, r, sigma, q = 95.0, 105.0, 0.7, 0.04, 0.28, 0.015
    g = run(f"g = greeks({S}, {K}, {T}, {r}, {sigma}, {q},"
            f" '{kind}');")
    args = (S, K, T, r, sigma, q, kind)
    hs, hv, ht, hr = 1e-4, 1e-6, 1e-6, 1e-6
    fd = {
        "delta": delta(*args),
        "gamma": gamma(*args),
        "vega": (price(S, K, T, r, sigma + hv, q, kind)
                 - price(S, K, T, r, sigma - hv, q, kind))
                / (2 * hv),
        "theta": -(price(S, K, T + ht, r, sigma, q, kind)
                   - price(S, K, T - ht, r, sigma, q, kind))
                 / (2 * ht),
        "rho": (price(S, K, T, r + hr, sigma, q, kind)
                - price(S, K, T, r - hr, sigma, q, kind))
               / (2 * hr),
        "vanna": (delta(S, K, T, r, sigma + hv, q, kind)
                  - delta(S, K, T, r, sigma - hv, q, kind))
                 / (2 * hv),
        "charm": -(delta(S, K, T + ht, r, sigma, q, kind)
                   - delta(S, K, T - ht, r, sigma, q, kind))
                 / (2 * ht),
        "speed": (gamma(S + 0.01, K, T, r, sigma, q, kind)
                  - gamma(S - 0.01, K, T, r, sigma, q, kind))
                 / 0.02,
        "color": -(gamma(S, K, T + ht, r, sigma, q, kind)
                   - gamma(S, K, T - ht, r, sigma, q, kind))
                 / (2 * ht),
    }
    # volga: second difference of price in sigma.
    fd["volga"] = (price(S, K, T, r, sigma + 1e-4, q, kind)
                   - 2 * price(S, K, T, r, sigma, q, kind)
                   + price(S, K, T, r, sigma - 1e-4, q, kind)) \
        / 1e-8
    for name, expected in fd.items():
        got = field(g, name)
        tol = 2e-3 * max(1.0, abs(expected))
        assert abs(got - expected) < tol, (kind, name, got, expected)

expect_error("g = greeks(100, 100, 0, 0.05, 0.2);")
expect_error("g = greeks(100, 100, 1, 0.05, 0);")
expect_error("g = greeks(-100, 100, 1, 0.05, 0.2);")
expect_error("g = greeks(100, 100, 1, 0.05, 0.2, 0, 'straddle');")
print("phase 773 greeks: all tests passed")
