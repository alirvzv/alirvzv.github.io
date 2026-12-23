#!/usr/bin/env python3
"""Guard for the AOT binary cache (Plan-2 step 18).

The witness is external to the cache code: CC is pointed at a
wrapper script that appends one line to a counter file per real
compiler invocation, then execs the real cc. A cache hit must add
no line; a changed program, a corrupt entry and use_cache=False
must each add exactly one.
"""
import os
import shutil
import stat
import tempfile
import unittest
from unittest import mock

import aot
from aot import clear_cache, compile_cached, default_cache_dir, run_aot

REAL_CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
SRC = "s=0; for i=1:1000\n s=s+i;\nend\n"
EXPECTED = 1000 * 1001 / 2


@unittest.skipUnless(REAL_CC, "no C compiler on this machine")
class TestAotCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="taraz-aot-cache-")
        self.addCleanup(self.tmp.cleanup)
        self.cache = os.path.join(self.tmp.name, "cache")
        self.counter = os.path.join(self.tmp.name, "cc-count")
        wrapper = os.path.join(self.tmp.name, "cc-wrapper.sh")
        with open(wrapper, "w") as fh:
            fh.write("#!/bin/sh\n"
                     f"echo x >> {self.counter}\n"
                     f'exec {REAL_CC} "$@"\n')
        os.chmod(wrapper, 0o755)
        patcher = mock.patch.dict(os.environ, {"CC": wrapper})
        patcher.start()
        self.addCleanup(patcher.stop)

    def compiles(self):
        try:
            with open(self.counter) as fh:
                return len(fh.read().splitlines())
        except OSError:
            return 0

    def test_second_run_compiles_nothing(self):
        value, path = run_aot(SRC, "s", cache_dir=self.cache)
        self.assertEqual((value, path), (EXPECTED, "compiled"))
        self.assertEqual(self.compiles(), 1)
        for _ in range(3):
            value, path = run_aot(SRC, "s", cache_dir=self.cache)
            self.assertEqual((value, path), (EXPECTED, "compiled"))
        self.assertEqual(self.compiles(), 1)

    def test_hit_flag_and_same_path(self):
        first, hit = compile_cached(SRC, "s", cache_dir=self.cache)
        self.assertFalse(hit)
        second, hit = compile_cached(SRC, "s", cache_dir=self.cache)
        self.assertTrue(hit)
        self.assertEqual(first, second)
        self.assertTrue(os.access(first, os.X_OK))

    def test_changed_source_or_result_misses(self):
        run_aot(SRC, "s", cache_dir=self.cache)
        run_aot(SRC.replace("1000", "1001"), "s", cache_dir=self.cache)
        self.assertEqual(self.compiles(), 2)
        run_aot(SRC + "t=s;\n", "t", cache_dir=self.cache)
        self.assertEqual(self.compiles(), 3)

    def test_corrupt_entry_rebuilds_once(self):
        bin_path, _ = compile_cached(SRC, "s", cache_dir=self.cache)
        with open(bin_path, "wb") as fh:
            fh.write(b"not a binary")
        os.chmod(bin_path, 0o755)
        value, path = run_aot(SRC, "s", cache_dir=self.cache)
        self.assertEqual((value, path), (EXPECTED, "compiled"))
        self.assertEqual(self.compiles(), 2)
        run_aot(SRC, "s", cache_dir=self.cache)
        self.assertEqual(self.compiles(), 2)

    def test_unsupported_caches_nothing(self):
        value, path = run_aot("c={1,2}; s=3;", "s", cache_dir=self.cache)
        self.assertEqual((value, path), (3.0, "interpreter"))
        self.assertEqual(self.compiles(), 0)
        self.assertEqual(aot._cache_entries(self.cache), [])

    def test_use_cache_false_compiles_every_time(self):
        for _ in range(2):
            value, _ = run_aot(SRC, "s", cache_dir=self.cache,
                               use_cache=False)
            self.assertEqual(value, EXPECTED)
        self.assertEqual(self.compiles(), 2)

    def test_prune_caps_entries_and_keeps_latest(self):
        paths = []
        for n in range(5):
            path, _ = compile_cached(
                f"s=0; for i=1:{100 + n}\n s=s+i;\nend\n", "s",
                cache_dir=self.cache, max_entries=3)
            paths.append(path)
        self.assertEqual(len(aot._cache_entries(self.cache)), 3)
        _, hit = compile_cached(
            "s=0; for i=1:104\n s=s+i;\nend\n", "s",
            cache_dir=self.cache, max_entries=3)
        self.assertTrue(hit)
        self.assertEqual(self.compiles(), 5)

    def test_clear_cache(self):
        run_aot(SRC, "s", cache_dir=self.cache)
        self.assertEqual(clear_cache(self.cache), 1)
        self.assertEqual(clear_cache(self.cache), 0)
        run_aot(SRC, "s", cache_dir=self.cache)
        self.assertEqual(self.compiles(), 2)

    def test_cache_dir_env_override(self):
        with mock.patch.dict(os.environ,
                             {"TARAZ_AOT_CACHE_DIR": "/tmp/x-taraz"}):
            self.assertEqual(default_cache_dir(), "/tmp/x-taraz")
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "/tmp/xdg"}):
            os.environ.pop("TARAZ_AOT_CACHE_DIR", None)
            self.assertEqual(default_cache_dir(),
                             os.path.join("/tmp/xdg", "taraz", "aot"))

    def test_cache_dir_created_private(self):
        compile_cached(SRC, "s", cache_dir=self.cache)
        mode = stat.S_IMODE(os.stat(self.cache).st_mode)
        self.assertEqual(mode & 0o077, 0)


if __name__ == "__main__":
    unittest.main()
