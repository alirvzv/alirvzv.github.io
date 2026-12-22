# Taraz (تراز)

A free, open-source numerical computing environment with MATLAB-like
syntax — matrix-first, 1-based indexing — and an Industrial
Engineering / Operations Research toolbox built in, not sold separately.

Taraz runs `.m` scripts, offers an interactive REPL, and ships with
hundreds of builtins: linear algebra, optimization, statistics,
signal processing, control, queueing, inventory, production planning,
scheduling, reliability, quality control, simulation, and more.
Every builtin has help text with a runnable example, and the test
suite executes those examples.

> Status: pre-alpha. The language and toolbox are broad and heavily
> tested, but Taraz is not yet a drop-in MATLAB replacement. Known
> differences are documented in `COMPAT-fa.md`.

## Quick start

Requires Python 3.10+ with `numpy` and `scipy`.

```bash
./taraz                  # interactive REPL
./taraz demo.m           # run a script
./taraz -e "disp(eoq(10000, 50, 2))"
./install.sh             # install the `taraz` command for your user
python3 test_mr.py       # run the full test suite
```

## Example

```matlab
A = [1 2; 3 4];
disp(inv(A))

[Q, TC] = eoq(10000, 50, 2);   % economic order quantity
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
