# Taraz (تراز)

A free, open-source numerical computing environment with MATLAB-like
syntax — matrix-first, 1-based indexing — and an Industrial
Engineering / Operations Research toolbox built in, not sold separately.

Taraz runs `.m` scripts, offers an interactive REPL, and ships with
2,524 builtins: linear algebra, optimization, statistics,
signal processing, control, queueing, inventory, production planning,
scheduling, reliability, quality control, simulation, and more.
Every builtin has help text with a runnable example, and the test
suite executes those examples.

> Status: 2.0.0-alpha.1. The language and toolbox are broad and heavily
> tested (1,866 core tests, 830 extension test files, and all 58 NIST
> StRD reference datasets in `validation/`), but Taraz is not yet a
> drop-in MATLAB replacement. Known differences are documented in
> `COMPAT-fa.md`.

## Quick start

Requires Python 3.10+ with `numpy` and `scipy`. The PyPI distribution
name is `taraz-ie` (plain `taraz` is an unrelated accounting package);
the installed command is still `taraz`. PyPI publication is pending —
until then, install from a checkout as below.

```bash
./taraz                  # interactive REPL
./taraz demo.m           # run a script
./taraz -e "disp(eoq(10000, 50, 2))"
./taraz build hot.m -o hot   # native binary, no Python at run time
./install.sh             # install the `taraz` command for your user
python3 test_mr.py       # run the full test suite
```

`taraz build` compiles the numeric subset (real scalars and 2-D
arrays, loops, user scalar functions, `disp`) ahead of time to a
single native binary; anything outside that subset fails the build
with the construct named rather than silently changing behaviour.
Measured on a 10-million-iteration loop: 24.56 ms for the binary
(16,056 bytes, libc/libm only) against 24,333.93 ms end to end for
the interpreter process, with identical output.

## Example

```matlab
A = [1 2; 3 4];
disp(inv(A))

Q = eoq(10000, 50, 2);         % economic order quantity: 707.107
r = mm1(8, 10);                % M/M/1 queue: [rho L Lq W Wq]
help eoq                       % help with a runnable example
```

## Documentation

- `DOCS-fa.md` — Persian documentation with runnable IE course examples
- `OR-EXAMPLES-fa.md` — solved operations-research examples
- `MIGRATION-fa.md` — migrating MATLAB code to Taraz
- `COMPAT-fa.md` — known differences from MATLAB, each pinned by a test
- `README-fa.md` — Persian readme

## License

MIT — see `LICENSE`.
