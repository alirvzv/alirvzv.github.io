#!/usr/bin/env python3
"""Guard for Plan-2 step 76: block processing.

padarray, im2col, col2im, blockproc, nlfilter, colfilt and
bestblk were all undefined, so a real MATLAB script padding
an image, rearranging blocks into columns for a filter bank,
applying a function block by block or sliding a neighbourhood
function over an image died at the first call, even though
imfilter and imboxfilt existed.

Witnesses are hand-computed from the documented definitions:
padarray([1 2;3 4],[1 1]) frames the matrix with zeros,
'replicate' repeats the edge and 'circular' wraps;
im2col of [1 2;3 4] with [1 2] distinct blocks is [1 2;3 4]
read column-wise as [1;3] and [2;4]... (see tests),
blockproc with @(b) mean(b.data(:)) over 2-by-2 blocks of
1:16 reshaped gives the four block means, nlfilter with a
sum over 3-by-3 of ones gives 4,6,4 / 6,9,6 / 4,6,4 with
zero padding, colfilt sliding mean agrees, and
bestblk([100 100],50) is [50 50] while bestblk([60 70],50)
splits into near-equal blocks.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestPadarray(unittest.TestCase):
    def test_zero_both(self):
        e = env("B = padarray([1 2; 3 4], [1 1]);")
        np.testing.assert_allclose(arr(e, "B"), [
            [0, 0, 0, 0], [0, 1, 2, 0],
            [0, 3, 4, 0], [0, 0, 0, 0]])

    def test_replicate_pre(self):
        e = env("B = padarray([1 2; 3 4], [1 2], 'replicate', 'pre');")
        np.testing.assert_allclose(arr(e, "B"), [
            [1, 1, 1, 2], [1, 1, 1, 2], [3, 3, 3, 4]])

    def test_circular_post_scalar(self):
        e = env("B = padarray([1 2; 3 4], 1, 'circular', 'post');")
        np.testing.assert_allclose(arr(e, "B"), [
            [1, 2, 1], [3, 4, 3], [1, 2, 1]])

    def test_symmetric_and_value(self):
        e = env("B = padarray([1 2 3], [0 2], 'symmetric');"
                "C = padarray([1], [1 0], 7, 'post');")
        np.testing.assert_allclose(arr(e, "B"),
                                   [[3, 2, 1, 2, 3, 2, 1]])
        np.testing.assert_allclose(arr(e, "C"), [[1], [7]])


class TestIm2colCol2im(unittest.TestCase):
    def test_distinct(self):
        # 4x4, 2x2 distinct blocks, columns read column-wise
        e = env("A = reshape(1:16, 4, 4);"
                "B = im2col(A, [2 2], 'distinct');")
        # blocks: rows1-2/cols1-2 = [1 5;2 6] -> col [1;2;5;6]
        np.testing.assert_allclose(arr(e, "B")[:, 0], [1, 2, 5, 6])
        self.assertEqual(arr(e, "B").shape, (4, 4))

    def test_sliding(self):
        e = env("A = [1 2 3; 4 5 6; 7 8 9];"
                "B = im2col(A, [2 2], 'sliding');")
        self.assertEqual(arr(e, "B").shape, (4, 4))
        np.testing.assert_allclose(arr(e, "B")[:, 0], [1, 4, 2, 5])
        np.testing.assert_allclose(arr(e, "B")[:, 3], [5, 8, 6, 9])

    def test_col2im_distinct_roundtrip(self):
        e = env("A = reshape(1:16, 4, 4);"
                "B = col2im(im2col(A, [2 2], 'distinct'),"
                " [2 2], [4 4], 'distinct');")
        np.testing.assert_allclose(arr(e, "B"), arr(e, "A"))

    def test_col2im_sliding_averages(self):
        # sliding columns of ones image sum back averaged = ones
        e = env("A = ones(3);"
                "B = col2im(im2col(A, [2 2], 'sliding'),"
                " [2 2], [3 3], 'sliding');")
        np.testing.assert_allclose(arr(e, "B"), np.ones((3, 3)))


class TestBlockproc(unittest.TestCase):
    def test_block_mean(self):
        e = env("A = reshape(1:16, 4, 4);"
                "B = blockproc(A, [2 2],"
                " @(b) mean(b.data(:)));")
        # block (1,1)=[1 5;2 6] mean 3.5; (2,1)=[3 7;4 8] 5.5
        # (1,2)=[9 13;10 14] 11.5; (2,2) 13.5
        np.testing.assert_allclose(arr(e, "B"),
                                   [[3.5, 11.5], [5.5, 13.5]])

    def test_block_identity_and_location(self):
        e = env("A = reshape(1:16, 4, 4);"
                "B = blockproc(A, [2 2], @(b) b.data +"
                " b.location(1));")
        self.assertEqual(arr(e, "B").shape, (4, 4))
        # top blocks +1, bottom blocks +3
        self.assertEqual(arr(e, "B")[0, 0], 2)
        self.assertEqual(arr(e, "B")[2, 0], 6)

    def test_partial_blocks_padded(self):
        e = env("A = ones(3, 3);"
                "B = blockproc(A, [2 2],"
                " @(b) sum(b.data(:)));")
        # blocks 2x2,2x1,1x2,1x1 of ones -> sums 4,2,2,1
        np.testing.assert_allclose(arr(e, "B"), [[4, 2], [2, 1]])


class TestNlfilterColfilt(unittest.TestCase):
    def test_nlfilter_sum(self):
        e = env("B = nlfilter(ones(3), [3 3],"
                " @(x) sum(x(:)));")
        np.testing.assert_allclose(arr(e, "B"),
                                   [[4, 6, 4], [6, 9, 6],
                                    [4, 6, 4]])

    def test_colfilt_sliding_mean(self):
        e = env("B = colfilt(ones(3), [3 3], 'sliding',"
                " @(x) mean(x, 1));")
        # mean over 9 zero-padded entries: corner 4/9 centre 1
        np.testing.assert_allclose(arr(e, "B")[0, 0], 4 / 9)
        np.testing.assert_allclose(arr(e, "B")[1, 1], 1.0)

    def test_colfilt_distinct(self):
        e = env("A = reshape(1:16, 4, 4);"
                "B = colfilt(A, [2 2], 'distinct',"
                " @(x) mean(x, 1));")
        np.testing.assert_allclose(arr(e, "B"),
                                   [[3.5, 11.5], [5.5, 13.5]])


class TestBestblk(unittest.TestCase):
    def test_exact(self):
        e = env("b = bestblk([100 100], 50);")
        np.testing.assert_allclose(arr(e, "b"), [[50, 50]])

    def test_near_equal(self):
        e = env("b = bestblk([60 70], 50);"
                "c = bestblk([10 10], 50);")
        # 60 -> 2 blocks of 30; 70 -> 2 blocks of 35
        np.testing.assert_allclose(arr(e, "b"), [[30, 35]])
        np.testing.assert_allclose(arr(e, "c"), [[10, 10]])


if __name__ == "__main__":
    unittest.main()
