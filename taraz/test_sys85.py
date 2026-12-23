#!/usr/bin/env python3
"""Guard for Plan-2 step 85: model data extraction and
model-property queries.

ssdata, tfdata, zpkdata, frdata, isct, isdt, isproper
and tzero were all undefined, so the documented Control
System Toolbox workflow after steps 83-84 (build and
interconnect a model, then extract its data back out --
[num,den] = tfdata(sys,'v'), [z,p,k] = zpkdata(sys,'v'),
[a,b,c,d] = ssdata(sys), [resp,freq] = frdata(frdmodel)
-- and query isct/isdt/isproper/tzero) died at the first
call although tf, ss, zpk and frd existed.

Witnesses are hand-computed from the documented
definitions.  tf([2 6],[1 3 2]) is 2(s+3)/((s+1)(s+2)),
so tfdata 'v' gives num [2 6], den [1 3 2], Ts 0 and
zpkdata 'v' gives z -3, p [-2;-1] (Taraz pole/zero
sorting: real then imaginary part), k 2; without 'v'
MATLAB returns cell arrays, so num{1} is [2 6].
ssdata on an ss model returns the stored A,B,C,D
unchanged; ssdata(tf(1,[1 1])) is the first-order
realization A=-1, B=1, C=1, D=0.  frdata of
frd(tf(1,[1 1]),[0 1]) is resp [1; 0.5-0.5i] at
freq [0;1].  isct/isdt split on Ts=0 versus Ts>0;
isproper is deg(num) <= deg(den), so pid(0,0,1) = s is
improper (Taraz tf itself rejects improper input) and (s+1)/(s+1) is proper.  tzero is the
transmission zero: -3 for 2(s+3)/((s+1)(s+2)) and an
empty 0-by-1 column for 1/(s+1).
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name])


class TestTfdata(unittest.TestCase):
    def test_vector_form(self):
        e = env("[num, den, ts] = "
                "tfdata(tf([2 6], [1 3 2]), 'v')")
        np.testing.assert_allclose(arr(e, "num"), [[2, 6]])
        np.testing.assert_allclose(arr(e, "den"),
                                   [[1, 3, 2]])
        np.testing.assert_allclose(arr(e, "ts"), [[0]])

    def test_cell_form_default(self):
        e = env("[num, den] = tfdata(tf([2 6], [1 3 2]));"
                "n1 = num{1}; d1 = den{1}")
        np.testing.assert_allclose(arr(e, "n1"), [[2, 6]])
        np.testing.assert_allclose(arr(e, "d1"),
                                   [[1, 3, 2]])

    def test_from_ss_and_discrete_ts(self):
        e = env("[num, den, ts] = tfdata("
                "ss(-1, 1, 1, 0, 0.1), 'v')")
        np.testing.assert_allclose(arr(e, "num"), [[1]])
        np.testing.assert_allclose(arr(e, "den"), [[1, 1]])
        np.testing.assert_allclose(arr(e, "ts"), [[0.1]])

    def test_bad_flag_rejected(self):
        with self.assertRaises(EvalError):
            env("[num, den] = tfdata(tf(1, [1 1]), 'x')")


class TestZpkdata(unittest.TestCase):
    def test_vector_form(self):
        e = env("[z, p, k, ts] = "
                "zpkdata(tf([2 6], [1 3 2]), 'v')")
        np.testing.assert_allclose(arr(e, "z"), [[-3]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "p"),
                                   [[-2], [-1]], atol=1e-12)
        np.testing.assert_allclose(arr(e, "k"), [[2]])
        np.testing.assert_allclose(arr(e, "ts"), [[0]])

    def test_cell_form_default(self):
        e = env("[z, p, k] = zpkdata(zpk(-3, [-1 -2], 2));"
                "z1 = z{1}; p1 = p{1}")
        np.testing.assert_allclose(arr(e, "z1"), [[-3]])
        np.testing.assert_allclose(
            np.sort(arr(e, "p1").ravel()), [-2, -1])
        np.testing.assert_allclose(arr(e, "k"), [[2]])

    def test_constant_gain_no_roots(self):
        e = env("[z, p, k] = zpkdata(5, 'v')")
        self.assertEqual(arr(e, "z").shape, (0, 1))
        self.assertEqual(arr(e, "p").shape, (0, 1))
        np.testing.assert_allclose(arr(e, "k"), [[5]])


class TestSsdata(unittest.TestCase):
    def test_round_trip_stored(self):
        e = env("[a, b, c, d, ts] = ssdata("
                "ss([0 1; -2 -3], [0; 1], [1 0], 0))")
        np.testing.assert_allclose(arr(e, "a"),
                                   [[0, 1], [-2, -3]])
        np.testing.assert_allclose(arr(e, "b"), [[0], [1]])
        np.testing.assert_allclose(arr(e, "c"), [[1, 0]])
        np.testing.assert_allclose(arr(e, "d"), [[0]])
        np.testing.assert_allclose(arr(e, "ts"), [[0]])

    def test_from_tf_first_order(self):
        e = env("[a, b, c, d] = ssdata(tf(1, [1 1]))")
        np.testing.assert_allclose(arr(e, "a"), [[-1]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "b"), [[1]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "c"), [[1]],
                                   atol=1e-12)
        np.testing.assert_allclose(arr(e, "d"), [[0]],
                                   atol=1e-12)

    def test_improper_rejected(self):
        with self.assertRaises(EvalError):
            env("[a, b, c, d] = ssdata(pid(0, 0, 1))")


class TestFrdata(unittest.TestCase):
    def test_extract(self):
        e = env("[resp, freq, ts] = "
                "frdata(frd(tf(1, [1 1]), [0 1]))")
        np.testing.assert_allclose(
            arr(e, "resp"), [[1], [0.5 - 0.5j]], atol=1e-12)
        np.testing.assert_allclose(arr(e, "freq"),
                                   [[0], [1]])
        np.testing.assert_allclose(arr(e, "ts"), [[0]])

    def test_non_frd_rejected(self):
        with self.assertRaises(EvalError):
            env("[resp, freq] = frdata(tf(1, [1 1]))")


class TestProperties(unittest.TestCase):
    def test_isct_isdt_continuous(self):
        e = env("a = isct(tf(1, [1 1]));"
                "b = isdt(tf(1, [1 1]))")
        self.assertTrue(bool(arr(e, "a").ravel()[0]))
        self.assertFalse(bool(arr(e, "b").ravel()[0]))

    def test_isct_isdt_discrete(self):
        e = env("a = isct(tf(1, [1 -0.5], 0.1));"
                "b = isdt(ss(-1, 1, 1, 0, 0.1))")
        self.assertFalse(bool(arr(e, "a").ravel()[0]))
        self.assertTrue(bool(arr(e, "b").ravel()[0]))

    def test_isct_frd(self):
        e = env("a = isct(frd(tf(1, [1 1]), [0 1]))")
        self.assertTrue(bool(arr(e, "a").ravel()[0]))

    def test_isproper(self):
        e = env("a = isproper(pid(0, 0, 1));"
                "b = isproper(tf([1 1], [1 1]));"
                "c = isproper(5)")
        self.assertFalse(bool(arr(e, "a").ravel()[0]))
        self.assertTrue(bool(arr(e, "b").ravel()[0]))
        self.assertTrue(bool(arr(e, "c").ravel()[0]))


class TestTzero(unittest.TestCase):
    def test_zero(self):
        e = env("z = tzero(tf([2 6], [1 3 2]))")
        np.testing.assert_allclose(arr(e, "z"), [[-3]],
                                   atol=1e-12)

    def test_from_zpk(self):
        e = env("z = tzero(zpk(-3, [-1 -2], 2))")
        np.testing.assert_allclose(arr(e, "z"), [[-3]],
                                   atol=1e-12)

    def test_none_empty_column(self):
        e = env("z = tzero(tf(1, [1 1]))")
        self.assertEqual(arr(e, "z").shape, (0, 1))


if __name__ == "__main__":
    unittest.main()
