#!/usr/bin/env python3
"""Guard for Plan-2 step 62: parametric AR spectral estimation.

aryule, arburg, arcov, armcov and their PSD forms pburg, pcov,
pmcov were undefined, so a real MATLAB script estimating an AR
model by any method but Yule-Walker (pyulear/lpc existed), or
asking for a Burg/covariance PSD, died at the first such call.
Witnesses are hand-computed: for x(n) = 0.5^n the Yule-Walker
and covariance order-1 models are exactly [1 -0.5] (e = 1/16
and 0), while Burg and modified covariance give exactly
[1 -0.8] (Burg k = -2*0.5/(1+0.25); modified covariance
averages the forward ratio 0.5 and backward ratio 2 with
weights 4/3 and 1/3); for a pure sinusoid the covariance and
modified-covariance order-2 models are exactly
[1 -2cos(w) 1] with e ~ 0; a seeded AR(2) process with true
coefficients [1 -0.8 0.3] is recovered by all four methods;
and each PSD peaks at the tone frequency with integral equal
to the signal power.
"""
import math
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def col(e, name):
    return np.asarray(e[name], dtype=float).ravel()


def scalar(e, name):
    return float(col(e, name)[0])


DECAY = "x = 0.5.^(0:15);"
TONE = "t = 0:127; s = cos(2*pi*0.15*t);"
AR2 = ("rng(7); x = randn(1, 400);"
       "for i = 3:400, x(i) = x(i) + 0.8*x(i-1)"
       " - 0.3*x(i-2); end")


class TestArModels(unittest.TestCase):
    def test_decay_yule_and_cov_exact(self):
        e = env(DECAY + "[ay, ey, ky] = aryule(x, 1);"
                "[ac, ec] = arcov(x, 1);")
        self.assertTrue(np.allclose(col(e, "ay"), [1, -0.5],
                                    atol=1e-12))
        self.assertAlmostEqual(scalar(e, "ey"), 1 / 16,
                               delta=1e-9)
        self.assertTrue(np.allclose(col(e, "ky"), [-0.5],
                                    atol=1e-12))
        self.assertTrue(np.allclose(col(e, "ac"), [1, -0.5],
                                    atol=1e-12))
        self.assertLess(scalar(e, "ec"), 1e-24)

    def test_decay_burg_and_mcov_exact(self):
        e = env(DECAY + "[ab, eb, kb] = arburg(x, 1);"
                "[am, em] = armcov(x, 1);")
        self.assertTrue(np.allclose(col(e, "ab"), [1, -0.8],
                                    atol=1e-9))
        self.assertTrue(np.allclose(col(e, "kb"), [-0.8],
                                    atol=1e-9))
        # e = (x'x/N)(1-k^2) = (1/12)(1-0.64) = 0.03
        self.assertAlmostEqual(scalar(e, "eb"), 0.03,
                               delta=1e-9)
        self.assertTrue(np.allclose(col(e, "am"), [1, -0.8],
                                    atol=1e-9))
        self.assertAlmostEqual(scalar(e, "em"), 0.02,
                               delta=1e-9)

    def test_sinusoid_covariance_exact(self):
        w = 0.3 * math.pi
        e = env("x = cos(0.3*pi*(0:63));"
                "[ac, ec] = arcov(x, 2);"
                "[am, em] = armcov(x, 2);"
                "[ab, eb, kb] = arburg(x, 2);"
                "[ay, ey] = aryule(x, 2);")
        want = [1, -2 * math.cos(w), 1]
        self.assertTrue(np.allclose(col(e, "ac"), want,
                                    atol=1e-9))
        self.assertTrue(np.allclose(col(e, "am"), want,
                                    atol=1e-9))
        self.assertLess(scalar(e, "ec"), 1e-24)
        self.assertLess(scalar(e, "em"), 1e-24)
        # Burg is stable by construction: |k| < 1, roots inside
        self.assertTrue(np.all(np.abs(col(e, "kb")) < 1))
        self.assertTrue(np.all(
            np.abs(np.roots(col(e, "ab"))) < 1))
        self.assertTrue(np.all(
            np.abs(np.roots(col(e, "ay"))) < 1))

    def test_ar2_recovery_all_methods(self):
        e = env(AR2 + "[ay, ey] = aryule(x, 2);"
                "[ab, eb, kb] = arburg(x, 2);"
                "[ac, ec] = arcov(x, 2);"
                "[am, em] = armcov(x, 2);")
        for name in ("ay", "ab", "ac", "am"):
            self.assertTrue(
                np.allclose(col(e, name), [1, -0.8, 0.3],
                            atol=0.06), name)
        for name in ("ey", "eb", "ec", "em"):
            self.assertAlmostEqual(scalar(e, name), 1.0,
                                   delta=0.2, msg=name)
        self.assertTrue(np.all(np.abs(col(e, "kb")) < 1))

    def test_single_output_is_coefficients(self):
        e = env(DECAY + "a = arburg(x, 1);")
        self.assertTrue(np.allclose(col(e, "a"), [1, -0.8],
                                    atol=1e-9))


class TestArPsd(unittest.TestCase):
    def test_tone_peak_all_psd_forms(self):
        e = env(TONE + "[pb, fb] = pburg(s, 4, 512, 1);"
                "[pc, fc] = pcov(s, 4, 512, 1);"
                "[pm, fm] = pmcov(s, 4, 512, 1);")
        for p_name, f_name in (("pb", "fb"), ("pc", "fc"),
                               ("pm", "fm")):
            p, f = col(e, p_name), col(e, f_name)
            self.assertEqual(len(p), 257)
            self.assertAlmostEqual(f[0], 0.0)
            self.assertAlmostEqual(f[-1], 0.5)
            self.assertAlmostEqual(f[np.argmax(p)], 0.15,
                                   delta=1 / 512)

    def test_psd_matches_model_formula(self):
        # pcov must be e/(fs|A(e^jw)|^2) of the arcov model,
        # one-sided (interior bins doubled)
        e = env(AR2 + "[ac, ec] = arcov(x, 2);"
                "[pc, fc] = pcov(x, 2, 512, 1);")
        a, ev = col(e, "ac"), scalar(e, "ec")
        f = col(e, "fc")
        resp = np.exp(-1j * np.outer(2 * np.pi * f,
                                     np.arange(3))) @ a
        want = ev / np.abs(resp) ** 2
        want[1:-1] *= 2
        self.assertTrue(np.allclose(col(e, "pc"), want,
                                    rtol=1e-12))

    def test_psd_integral_is_signal_power(self):
        e = env(AR2 + "[pb, fb] = pburg(x, 2, 512, 1);"
                "mx2 = mean(x.^2);")
        power = np.trapz(col(e, "pb"), col(e, "fb"))
        self.assertAlmostEqual(power, scalar(e, "mx2"),
                               delta=0.02 * scalar(e, "mx2"))

    def test_default_nfft_and_fs_scaling(self):
        e = env(TONE + "[pd, fd] = pburg(s, 4);"
                "[p1, f1] = pburg(s, 4, 512, 1);"
                "[p2, f2] = pburg(s, 4, 512, 2);"
                "[pe, fe] = pcov(s, 4, [], 2);")
        # default nfft = max(256, next pow2 >= 128) = 256
        self.assertEqual(len(col(e, "pd")), 129)
        self.assertAlmostEqual(col(e, "fd")[-1], 0.5)
        self.assertTrue(np.allclose(col(e, "f2"),
                                    2 * col(e, "f1")))
        self.assertTrue(np.allclose(col(e, "p2"),
                                    col(e, "p1") / 2))
        self.assertEqual(len(col(e, "pe")), 129)
        self.assertAlmostEqual(col(e, "fe")[-1], 1.0)


class TestArErrors(unittest.TestCase):
    def test_named_errors(self):
        bad = [
            "aryule([1 1 1 1], 1)",          # constant
            "arburg([1 2 3], 3)",            # p >= length
            "arcov([1 2 3 4], 0)",           # p < 1
            "armcov([1 2 3 4], 1.5)",        # non-integer p
            "pburg([1 2 3 4], 1, 512, -1)",  # fs <= 0
            "pcov([1 2 3 4], 1, 1)",         # nfft < 2
            "pmcov([1 2 3 4])",              # missing order
            "aryule([1+1i 2 3 4], 1)",       # complex
        ]
        for src in bad:
            with self.assertRaises(EvalError, msg=src):
                run_source(src + ";")


if __name__ == "__main__":
    unittest.main()
