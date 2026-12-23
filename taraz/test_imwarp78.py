#!/usr/bin/env python3
"""Guard for Plan-2 step 78: geometric image transforms.

affine2d, projective2d, imref2d, imwarp, fitgeotrans,
transformPointsForward, transformPointsInverse, invert,
outputLimits, intrinsicToWorld, worldToIntrinsic,
maketform, tformfwd, tforminv and imtransform were all
undefined, so a real MATLAB registration script that built
a transform, warped the moving image and mapped points
died at the first call, even though imresize, imrotate
and imtranslate existed.

Witnesses are hand-computed from the documented
definitions: MATLAB uses the row-vector convention
[x y 1] * T, so translation lives in T(3,1:2);
affine2d([1 0 0; 0 1 0; 2 3 1]) sends (1,1) to (3,4);
a projective T with last column [0.1; 0; 1] sends (10,0)
to (10/2, 0) = (5,0); imref2d([4 5]) has world limits
[0.5 5.5] and [0.5 4.5]; warping a single bright pixel
by +1 in x moves it one column right; fitgeotrans
recovers a known similarity/affine/projective from exact
point pairs.
"""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


def arr(e, name):
    return np.asarray(e[name], dtype=float)


class TestTransformObjects(unittest.TestCase):
    def test_affine_identity_and_translation(self):
        e = env("t0 = affine2d(); T0 = t0.T; d = t0.Dimensionality;"
                "t = affine2d([1 0 0; 0 1 0; 2 3 1]);"
                "[x, y] = transformPointsForward(t, 1, 1);"
                "[u, v] = transformPointsInverse(t, x, y);")
        np.testing.assert_allclose(arr(e, "T0"), np.eye(3))
        self.assertEqual(arr(e, "d")[0, 0], 2.0)
        self.assertEqual(arr(e, "x")[0, 0], 3.0)
        self.assertEqual(arr(e, "y")[0, 0], 4.0)
        self.assertEqual(arr(e, "u")[0, 0], 1.0)
        self.assertEqual(arr(e, "v")[0, 0], 1.0)

    def test_affine_rejects_projective_column(self):
        with self.assertRaises(EvalError):
            env("t = affine2d([1 0 0.1; 0 1 0; 0 0 1]);")

    def test_projective_points_matrix_form(self):
        e = env("t = projective2d([1 0 0.1; 0 1 0; 0 0 1]);"
                "p = transformPointsForward(t, [10 0; 0 10]);"
                "q = transformPointsInverse(t, p);")
        np.testing.assert_allclose(arr(e, "p"),
                                   [[5, 0], [0, 10]])
        np.testing.assert_allclose(arr(e, "q"),
                                   [[10, 0], [0, 10]])

    def test_invert_and_output_limits(self):
        e = env("t = affine2d([2 0 0; 0 2 0; 1 -1 1]);"
                "ti = invert(t); T = ti.T;"
                "[xl, yl] = outputLimits(t, [0.5 4.5],"
                " [0.5 3.5]);")
        np.testing.assert_allclose(
            arr(e, "T"),
            [[0.5, 0, 0], [0, 0.5, 0], [-0.5, 0.5, 1]])
        np.testing.assert_allclose(arr(e, "xl"), [[2, 10]])
        np.testing.assert_allclose(arr(e, "yl"), [[0, 6]])


class TestImref2d(unittest.TestCase):
    def test_default_limits(self):
        e = env("R = imref2d([4 5]); xl = R.XWorldLimits;"
                "yl = R.YWorldLimits; sz = R.ImageSize;"
                "px = R.PixelExtentInWorldX;"
                "xi = R.XIntrinsicLimits;")
        np.testing.assert_allclose(arr(e, "xl"), [[0.5, 5.5]])
        np.testing.assert_allclose(arr(e, "yl"), [[0.5, 4.5]])
        np.testing.assert_allclose(arr(e, "sz"), [[4, 5]])
        self.assertEqual(arr(e, "px")[0, 0], 1.0)
        np.testing.assert_allclose(arr(e, "xi"), [[0.5, 5.5]])

    def test_world_limits_and_mapping(self):
        # 4 rows, 5 cols over x in [0,10], y in [0,8]:
        # pixel extent 2 in both; centre of pixel (1,1)
        # intrinsic is world (1,1) and centre of the
        # last pixel (5,4) intrinsic is world (9,7)
        e = env("R = imref2d([4 5], [0 10], [0 8]);"
                "[xw, yw] = intrinsicToWorld(R, 1, 1);"
                "[xi, yi] = worldToIntrinsic(R, 9, 7);"
                "pe = R.PixelExtentInWorldY;")
        self.assertEqual(arr(e, "xw")[0, 0], 1.0)
        self.assertEqual(arr(e, "yw")[0, 0], 1.0)
        self.assertEqual(arr(e, "xi")[0, 0], 5.0)
        self.assertEqual(arr(e, "yi")[0, 0], 4.0)
        self.assertEqual(arr(e, "pe")[0, 0], 2.0)

    def test_pixel_extent_form(self):
        e = env("R = imref2d([4 5], 0.5, 2);"
                "xl = R.XWorldLimits; yl = R.YWorldLimits;")
        np.testing.assert_allclose(arr(e, "xl"), [[0.5, 3.0]])
        np.testing.assert_allclose(arr(e, "yl"), [[0.5, 8.5]])


class TestImwarp(unittest.TestCase):
    def test_identity_warp(self):
        e = env("A = [1 2 3; 4 5 6];"
                "[B, RB] = imwarp(A, affine2d());"
                "sz = RB.ImageSize;")
        np.testing.assert_allclose(arr(e, "B"),
                                   [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_allclose(arr(e, "sz"), [[2, 3]])

    def test_translation_moves_pixel(self):
        e = env("A = zeros(3); A(2, 2) = 1;"
                "t = affine2d([1 0 0; 0 1 0; 1 0 1]);"
                "B = imwarp(A, t, 'nearest',"
                " 'OutputView', imref2d([3 3]));")
        want = np.zeros((3, 3))
        want[1, 2] = 1.0
        np.testing.assert_allclose(arr(e, "B"), want)

    def test_full_view_grows_and_fill(self):
        e = env("A = ones(2, 2);"
                "t = affine2d([1 0 0; 0 1 0; 2 0 1]);"
                "[B, RB] = imwarp(A, t, 'nearest',"
                " 'FillValues', 7); xl = RB.XWorldLimits;")
        # output covers x world [2.5, 4.5]: 2 columns,
        # both filled from the image, no fill value
        np.testing.assert_allclose(arr(e, "B"), np.ones((2, 2)))
        np.testing.assert_allclose(arr(e, "xl"), [[2.5, 4.5]])

    def test_same_view_and_linear_half_pixel(self):
        e = env("A = [0 10];"
                "t = affine2d([1 0 0; 0 1 0; 0.5 0 1]);"
                "B = imwarp(A, t, 'linear',"
                " 'OutputView', 'same', 'FillValues', 0);")
        # output col 1 samples input x=0.5: halfway
        # between fill 0 and A(1)=0 -> 0; col 2 samples
        # x=1.5 -> mean of 0 and 10 = 5
        np.testing.assert_allclose(arr(e, "B"), [[0, 5]])

    def test_warp_with_input_ref(self):
        # input pixels are 2 world units wide; identity
        # warp into the same view returns the image
        e = env("A = [1 2; 3 4]; RA = imref2d([2 2], 2, 2);"
                "B = imwarp(A, RA, affine2d(), 'nearest',"
                " 'OutputView', RA);")
        np.testing.assert_allclose(arr(e, "B"), [[1, 2], [3, 4]])


class TestFitgeotrans(unittest.TestCase):
    def test_affine_exact(self):
        e = env("moving = [0 0; 1 0; 0 1; 1 1];"
                "fixed = [2 3; 4 3; 2 5; 4 5];"
                "t = fitgeotrans(moving, fixed, 'affine');"
                "[x, y] = transformPointsForward(t, 1, 1);")
        self.assertAlmostEqual(arr(e, "x")[0, 0], 4.0)
        self.assertAlmostEqual(arr(e, "y")[0, 0], 5.0)

    def test_similarity_exact(self):
        # scale 2, rotate 90 deg CCW in row convention:
        # (x,y) -> (-2y+1, 2x+1); T = [0 2 0; -2 0 0; 1 1 1]
        e = env("moving = [0 0; 1 0; 0 1];"
                "fixed = [1 1; 1 3; -1 1];"
                "t = fitgeotrans(moving, fixed,"
                " 'nonreflectivesimilarity'); T = t.T;")
        np.testing.assert_allclose(
            arr(e, "T"),
            [[0, 2, 0], [-2, 0, 0], [1, 1, 1]], atol=1e-9)

    def test_projective_exact(self):
        e = env("moving = [0 0; 10 0; 10 10; 0 10];"
                "fixed = [0 0; 5 0; 10/3 10/3; 0 5];"
                "t = fitgeotrans(moving, fixed,"
                " 'projective');"
                "p = transformPointsForward(t, moving);")
        np.testing.assert_allclose(
            arr(e, "p"),
            [[0, 0], [5, 0], [10 / 3, 10 / 3], [0, 5]],
            atol=1e-8)


class TestLegacyTform(unittest.TestCase):
    def test_maketform_affine_fwd_inv(self):
        e = env("t = maketform('affine',"
                " [1 0; 0 1; 2 3]);"
                "[x, y] = tformfwd(t, 1, 1);"
                "[u, v] = tforminv(t, x, y);"
                "n = t.ndims_in;")
        self.assertEqual(arr(e, "x")[0, 0], 3.0)
        self.assertEqual(arr(e, "y")[0, 0], 4.0)
        self.assertEqual(arr(e, "u")[0, 0], 1.0)
        self.assertEqual(arr(e, "v")[0, 0], 1.0)
        self.assertEqual(arr(e, "n")[0, 0], 2.0)

    def test_imtransform_translation(self):
        e = env("A = zeros(3); A(2, 2) = 1;"
                "t = maketform('affine', [1 0; 0 1; 1 0]);"
                "[B, xd, yd] = imtransform(A, t, 'nearest',"
                " 'XData', [1 3], 'YData', [1 3],"
                " 'Size', [3 3]);")
        want = np.zeros((3, 3))
        want[1, 2] = 1.0
        np.testing.assert_allclose(arr(e, "B"), want)
        np.testing.assert_allclose(arr(e, "xd"), [[1, 3]])
        np.testing.assert_allclose(arr(e, "yd"), [[1, 3]])

    def test_registration_script(self):
        # the real workflow: fit from control points,
        # warp the moving image into the fixed view,
        # check the bright pixel lands on its match
        e = env("moving = zeros(5); moving(2, 2) = 1;"
                "mp = [2 2; 4 2; 2 4];"
                "fp = [3 2; 5 2; 3 4];"
                "t = fitgeotrans(mp, fp, 'affine');"
                "B = imwarp(moving, t, 'nearest',"
                " 'OutputView', imref2d([5 5]));"
                "[r, c] = find(B);")
        self.assertEqual(arr(e, "r")[0, 0], 2.0)
        self.assertEqual(arr(e, "c")[0, 0], 3.0)


if __name__ == "__main__":
    unittest.main()
