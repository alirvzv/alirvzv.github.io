#!/usr/bin/env python3
"""Guard for Plan-2 step 41: classic char/string forms.

Differential probing against MathWorks' documented character/string
list found strfind, strrep, strncmp, strncmpi, strtok, deblank,
blanks, int2str, mat2str, str2num, hex2num, num2hex, sscanf,
strsplit, strjoin and iscellstr all undefined, so a real MATLAB
script searching or replacing text, tokenising a line, converting a
matrix to text or parsing formatted text died at the first call.
Witnesses are MathWorks' documented examples and closed forms:
strfind('Find the starting indices of the pattern string','in')
starts 2 15 19 45, hex2num('400921fb54442d18') is pi exactly, and
sscanf recycles its format over the input.
"""
import math
import unittest

import numpy as np

from mr import CellArray, EvalError, StringArray, run_source


def val(src, name="x"):
    return run_source(src).env[name]


class TestStrfindStrrep(unittest.TestCase):
    def test_documented_example_and_overlap(self):
        x = val("x = strfind('Find the starting indices of "
                "the pattern string', 'in');")
        self.assertTrue(np.array_equal(x, [[2, 15, 19, 45]]))
        # overlapping occurrences are all reported
        self.assertTrue(np.array_equal(
            val("x = strfind('aaa', 'aa');"), [[1, 2]]))
        self.assertEqual(val("x = strfind('abc', 'z');").size, 0)

    def test_cellstr_and_string_array(self):
        x = val("x = strfind({'hello', 'world'}, 'o');")
        self.assertIsInstance(x, CellArray)
        self.assertTrue(np.array_equal(x.data[0][0], [[5]]))
        self.assertTrue(np.array_equal(x.data[0][1], [[2]]))
        x = val('x = strfind(["hello" "world"], "l");')
        self.assertIsInstance(x, CellArray)
        self.assertTrue(np.array_equal(x.data[0][0], [[3, 4]]))

    def test_strrep_kinds(self):
        self.assertEqual(
            val("x = strrep('This is a string', 'is', 'IS');"),
            "ThIS IS a string")
        x = val("x = strrep({'red','green'}, 'e', 'E');")
        self.assertEqual([c for c in x.data[0]], ["rEd", "grEEn"])
        x = val('x = strrep("hello world", "o", "0");')
        self.assertIsInstance(x, StringArray)
        self.assertEqual(x.data[0][0], "hell0 w0rld")
        # element-wise cell old/new pairs
        x = val("x = strrep({'cat','dog'}, {'a','o'}, {'A','O'});")
        self.assertEqual([c for c in x.data[0]], ["cAt", "dOg"])


class TestCompareTokenBlank(unittest.TestCase):
    def test_strncmp(self):
        self.assertTrue(val("x = strncmp('April', 'Apr', 3);")[0, 0])
        self.assertFalse(val("x = strncmp('April', 'Apr', 5);")[0, 0])
        self.assertTrue(val("x = strncmp('ab', 'ab', 5);")[0, 0])
        self.assertTrue(val("x = strncmpi('April', 'APR', 3);")[0, 0])
        self.assertFalse(val("x = strncmp('April', 'APR', 3);")[0, 0])
        x = val("x = strncmp({'abc','abd'}, 'abc', 2);")
        self.assertTrue(np.array_equal(x, [[True, True]]))
        with self.assertRaises(EvalError):
            val("x = strncmp('a', 'a', -1);")

    def test_strtok(self):
        env = run_source(
            "[t, r] = strtok('This is a sample string');").env
        self.assertEqual(env["t"], "This")
        self.assertEqual(env["r"], " is a sample string")
        env = run_source("[t, r] = strtok(',,a,b;c', ',;');").env
        self.assertEqual((env["t"], env["r"]), ("a", ",b;c"))
        # with named delimiters, spaces are ordinary characters
        env = run_source("[t, r] = strtok('  a,b', ',');").env
        self.assertEqual((env["t"], env["r"]), ("  a", ",b"))
        # chaining walks the whole line
        x = val("s = 'one two three'; n = 0;"
                "while ~isempty(s); [t, s] = strtok(s);"
                " n = n + 1; end; x = n;")
        self.assertEqual(x[0, 0], 3)
        env = run_source("[t, r] = strtok('   ');").env
        self.assertEqual((env["t"], env["r"]), ("", ""))

    def test_deblank_blanks_iscellstr(self):
        self.assertEqual(val("x = deblank('hello   ');"), "hello")
        self.assertEqual(val("x = deblank('  hello  ');"), "  hello")
        x = val("x = deblank({'a  ', 'b '});")
        self.assertEqual([c for c in x.data[0]], ["a", "b"])
        self.assertEqual(val("x = blanks(3);"), "   ")
        self.assertEqual(val("x = blanks(0);"), "")
        self.assertTrue(val("x = iscellstr({'a','b'});")[0, 0])
        self.assertTrue(val("x = iscellstr({});")[0, 0])
        self.assertFalse(val("x = iscellstr({'a', 1});")[0, 0])
        self.assertFalse(val("x = iscellstr('abc');")[0, 0])


class TestNumericText(unittest.TestCase):
    def test_int2str_mat2str(self):
        self.assertEqual(val("x = int2str(3.7);"), "4")
        self.assertEqual(val("x = int2str(-2.5);"), "-3")
        self.assertEqual(val("x = int2str([1 20 300]);"),
                         "1  20  300")
        self.assertEqual(val("x = mat2str([1 2; 3 4]);"),
                         "[1 2;3 4]")
        self.assertEqual(val("x = mat2str(pi);"),
                         "3.14159265358979")
        self.assertEqual(val("x = mat2str(pi, 4);"), "3.142")
        self.assertEqual(val("x = mat2str([]);"), "[]")
        # round trip through the language itself
        x = val("A = [1.5 -2; 3 4.25]; x = eval(mat2str(A)) - A;")
        self.assertTrue(np.array_equal(x, np.zeros((2, 2))))

    def test_str2num(self):
        self.assertTrue(np.array_equal(
            val("x = str2num('1 2; 3 4');"),
            [[1, 2], [3, 4]]))
        self.assertTrue(np.array_equal(
            val("x = str2num('[1 2 3]');"), [[1, 2, 3]]))
        self.assertEqual(val("x = str2num('not a number');").size, 0)
        self.assertEqual(val("x = str2num('');").size, 0)
        # a workspace variable must not leak in / be created
        env = run_source("x = str2num('y + 1');").env
        self.assertEqual(env["x"].size, 0)
        self.assertNotIn("y", env)

    def test_hex_roundtrip(self):
        self.assertEqual(
            val("x = hex2num('400921fb54442d18');")[0, 0], math.pi)
        self.assertEqual(val("x = num2hex(pi);"),
                         "400921fb54442d18")
        x = val("x = hex2num(num2hex([1; -2.5; inf]));")
        self.assertTrue(np.array_equal(x, [[1], [-2.5], [np.inf]]))
        x = val("x = num2hex([1; 2]);")
        self.assertIsInstance(x, CellArray)
        self.assertEqual(x.data[0][0], "3ff0000000000000")
        with self.assertRaises(EvalError):
            val("x = hex2num('xyz');")


class TestSscanf(unittest.TestCase):
    def test_numeric_recycle_and_outputs(self):
        x = val("x = sscanf('2.7183 3.1416', '%f');")
        self.assertTrue(np.allclose(x, [[2.7183], [3.1416]]))
        env = run_source(
            "[A, n, msg, nxt] = sscanf('1 2 x', '%d');").env
        self.assertTrue(np.array_equal(env["A"], [[1], [2]]))
        self.assertEqual(env["n"][0, 0], 2)
        self.assertEqual(env["nxt"][0, 0], 5)
        self.assertNotEqual(env["msg"], "")

    def test_size_suppress_hex_width(self):
        x = val("x = sscanf('1 2 3 4', '%d', [2 2]);")
        self.assertTrue(np.array_equal(x, [[1, 3], [2, 4]]))
        x = val("x = sscanf('skip 7 skip 8', '%*s %d');")
        self.assertTrue(np.array_equal(x, [[7], [8]]))
        x = val("x = sscanf('ff 10', '%x %d');")
        self.assertTrue(np.array_equal(x, [[255], [10]]))
        x = val("x = sscanf('123456', '%2d');")
        self.assertTrue(np.array_equal(x, [[12], [34], [56]]))
        x = val("x = sscanf('a=3, b=4', 'a=%d, b=%d');")
        self.assertTrue(np.array_equal(x, [[3], [4]]))

    def test_text(self):
        self.assertEqual(val("x = sscanf('hello world', '%s');"),
                         "helloworld")
        self.assertEqual(val("x = sscanf('abc', '%c', 2);"), "ab")


class TestSplitJoin(unittest.TestCase):
    def test_strsplit(self):
        x = val("x = strsplit('one two  three');")
        self.assertEqual([c for c in x.data[0]],
                         ["one", "two", "three"])
        x = val("x = strsplit('a,,b,', ',');")
        self.assertEqual([c for c in x.data[0]], ["a", "b"])
        x = val("x = strsplit('a,,b,', ',', "
                "'CollapseDelimiters', false);")
        self.assertEqual([c for c in x.data[0]],
                         ["a", "", "b", ""])
        x = val('x = strsplit("a-b_c", {"-", "_"});')
        self.assertIsInstance(x, StringArray)
        self.assertEqual(x.data[0], ["a", "b", "c"])

    def test_strjoin(self):
        self.assertEqual(
            val("x = strjoin({'one','two','three'});"),
            "one two three")
        self.assertEqual(
            val("x = strjoin({'one','two'}, '-');"), "one-two")
        self.assertEqual(
            val("x = strjoin({'a','b','c'}, {'-', '_'});"),
            "a-b_c")
        x = val('x = strjoin(["a" "b"], "-");')
        self.assertIsInstance(x, StringArray)
        self.assertEqual(x.data[0][0], "a-b")
        # split/join round trip
        self.assertEqual(
            val("x = strjoin(strsplit('a b c'), '-');"), "a-b-c")


if __name__ == "__main__":
    unittest.main()
