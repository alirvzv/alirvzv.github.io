#!/usr/bin/env python3
"""Simple benchmark for the matlab-revival prototype.

Every case is a Taraz program whose result is checked against a
hand-computed value before its timing is believed, so a fast wrong
answer can never look like a speedup. Timing covers parse + run
(run_source) and reports the median and minimum of the repeats,
after one warmup run per case. Numbers are measured on the machine
that runs this file; they are not promised anywhere else.

    python3 bench.py              # 5 repeats, full sizes
    python3 bench.py 3            # 3 repeats
    python3 bench.py 1 --scale 0.01   # quick smoke sizes
"""
import statistics
import sys
import time

from mr import run_source, ast_cache_info


def benchmark_cases(scale=1.0):
    """(name, source, variable, expected) with sizes scaled.

    Expected values are closed forms: sum 1..n is n(n+1)/2, the
    indexed-assign squares sum to n(n+1)(2n+1)/6, and the function
    case sums 2i over i=1..n, which is n(n+1)."""
    def n(base):
        return max(10, int(round(base * scale)))

    scalar_n, while_n = n(100000), n(50000)
    assign_n, read_n, call_n, vec_n = n(20000), n(20000), n(20000), n(1000000)
    return [
        ("scalar for loop",
         f"s=0; for i=1:{scalar_n}\n s=s+i;\nend\n",
         "s", scalar_n * (scalar_n + 1) / 2),
        ("scalar while loop",
         f"s=0; i=1; while i<={while_n}\n s=s+i; i=i+1;\nend\n",
         "s", while_n * (while_n + 1) / 2),
        ("indexed assign a(i)=i*i",
         f"a=zeros(1,{assign_n}); for i=1:{assign_n}\n a(i)=i*i;\nend\n"
         "s=sum(a);\n",
         "s", assign_n * (assign_n + 1) * (2 * assign_n + 1) / 6),
        ("indexed read s=s+a(i)",
         f"a=1:{read_n}; s=0; for i=1:{read_n}\n s=s+a(i);\nend\n",
         "s", read_n * (read_n + 1) / 2),
        ("user function call in loop",
         "function y=f(x)\n y=x*2;\nend\n"
         f"s=0; for i=1:{call_n}\n s=s+f(i);\nend\n",
         "s", float(call_n * (call_n + 1))),
        ("builtin call in loop",
         f"s=0; for i=1:{call_n}\n s=s+abs(-i);\nend\n",
         "s", call_n * (call_n + 1) / 2),
        ("repeated small program (AST cache)",
         "function y=f(x)\n y=x*x+1;\nend\ns=f(3)+f(4);\n",
         "s", 27.0),
        ("vectorized sum",
         f"a=1:{vec_n}; s=sum(a);\n",
         "s", vec_n * (vec_n + 1) / 2),
        ("vectorized mean omitnan",
         f"a=1:{vec_n}; a(2)=NaN; s=mean(a,'omitnan');\n",
         "s", (vec_n * (vec_n + 1) / 2 - 2) / (vec_n - 1)),
        ("vectorized cumsum",
         f"a=1:{vec_n}; c=cumsum(a); s=c(end);\n",
         "s", vec_n * (vec_n + 1) / 2),
        ("matrix sum dim 1",
         f"A=ones({n(1000)},{n(1000)}); s=sum(A,1); s=s(1);\n",
         "s", float(n(1000))),
    ]


def run_benchmarks(repeats=5, scale=1.0):
    """Run every case; returns one dict per case with the median and
    minimum milliseconds. Raises AssertionError if a case computes
    the wrong result, however fast it was."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if scale <= 0:
        raise ValueError("scale must be positive")
    results = []
    for name, src, var, expected in benchmark_cases(scale):
        interp = run_source(src)  # warmup, also the correctness check
        got = float(interp.env[var].ravel()[0])
        if got != expected:
            raise AssertionError(
                f"benchmark {name!r} computed {got}, expected {expected}")
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            run_source(src)
            times.append((time.perf_counter() - start) * 1000.0)
        results.append({"name": name, "repeats": repeats,
                        "median_ms": statistics.median(times),
                        "min_ms": min(times), "result": got})
    return results


def main(argv):
    repeats, scale, args = 5, 1.0, argv[1:]
    try:
        while args:
            arg = args.pop(0)
            if arg == "--scale":
                scale = float(args.pop(0))
            else:
                repeats = int(arg)
        if repeats < 1 or scale <= 0:
            raise ValueError
    except (ValueError, IndexError):
        print("usage: python3 bench.py [repeats] [--scale S]",
              file=sys.stderr)
        return 2
    print(f"{'case':<32} {'median ms':>10} {'min ms':>10}")
    rows = run_benchmarks(repeats=repeats, scale=scale)
    for row in rows:
        print(f"{row['name']:<32} {row['median_ms']:>10.1f} "
              f"{row['min_ms']:>10.1f}")
    info = ast_cache_info()
    print(f"AST cache: size={info['size']} hits={info['hits']} "
          f"misses={info['misses']} evictions={info['evictions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
