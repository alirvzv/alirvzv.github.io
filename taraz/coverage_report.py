#!/usr/bin/env python3
"""Line-coverage report for Taraz, standard library only.

Runs the test suite (test_mr.py) under sys.monitoring (Python 3.12+,
falling back to sys.settrace) and reports which executable lines of
the target module (mr.py) the tests actually executed. Executable
lines come from the compiled code objects' line tables, so blank
lines, comments and docstrings never count against the score.

Usage:
    python3 coverage_report.py [--target mr.py] [--test test_mr.py]
                               [--out COVERAGE-fa.md]

The report is written in Persian; the console gets one summary line.
Exit code is 1 when the test run itself fails (the report is still
written), 2 on bad arguments.
"""
import argparse
import datetime
import io
import os
import runpy
import sys
from contextlib import redirect_stderr, redirect_stdout


def executable_lines(path):
    """Line numbers that carry bytecode in path, from co_lines()."""
    with open(path, encoding="utf-8") as f:
        code = compile(f.read(), path, "exec")
    lines = set()
    stack = [code]
    while stack:
        obj = stack.pop()
        for _start, _end, line in obj.co_lines():
            if line is not None and line > 0:
                lines.add(line)
        stack.extend(c for c in obj.co_consts
                     if hasattr(c, "co_lines"))
    return lines


def _measure_monitoring(targets, runner):
    executed = {p: set() for p in targets}
    monitoring = sys.monitoring
    # a free tool id, so measure() also works nested inside another
    # coverage run (the test suite itself calls measure)
    tool_id = None
    for candidate in (5, 4, 3, 2, 1, 0):
        try:
            monitoring.use_tool_id(candidate, "taraz-coverage")
            tool_id = candidate
            break
        except ValueError:
            continue
    if tool_id is None:
        return _measure_settrace(targets, runner)

    def on_line(code, line):
        hit = executed.get(os.path.abspath(code.co_filename))
        if hit is None:
            return monitoring.DISABLE
        hit.add(line)
        return None

    monitoring.register_callback(tool_id, monitoring.events.LINE,
                                 on_line)
    monitoring.set_events(tool_id, monitoring.events.LINE)
    try:
        runner()
    finally:
        monitoring.set_events(tool_id, 0)
        monitoring.register_callback(tool_id,
                                     monitoring.events.LINE, None)
        monitoring.free_tool_id(tool_id)
    return executed


def _measure_settrace(targets, runner):
    executed = {p: set() for p in targets}

    def tracer(frame, event, _arg):
        hit = executed.get(os.path.abspath(frame.f_code.co_filename))
        if hit is None:
            return None
        if event == "line":
            hit.add(frame.f_lineno)
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        runner()
    finally:
        sys.settrace(previous)
    return executed


def measure(target_paths, runner):
    """Run runner() once; return {abspath: {executable, executed,
    missing, percent}} for each target file."""
    targets = [os.path.abspath(p) for p in target_paths]
    if hasattr(sys, "monitoring"):
        executed = _measure_monitoring(targets, runner)
    else:
        executed = _measure_settrace(targets, runner)
    result = {}
    for path in targets:
        wanted = executable_lines(path)
        hit = executed[path] & wanted
        result[path] = {
            "executable": wanted,
            "executed": hit,
            "missing": sorted(wanted - hit),
            "percent": (100.0 * len(hit) / len(wanted)
                        if wanted else 100.0),
        }
    return result


def compress_ranges(lines):
    """[1,2,3,7,9,10] -> '1-3, 7, 9-10'."""
    if not lines:
        return "—"
    parts, start, prev = [], lines[0], lines[0]
    for line in lines[1:]:
        if line == prev + 1:
            prev = line
            continue
        parts.append(str(start) if start == prev
                     else f"{start}-{prev}")
        start = prev = line
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(parts)


def render_report(stats, test_name, when=None):
    when = when or datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = ["# تراز — گزارش پوشش تست", "",
           f"ساخته‌شده: {when} — با اجرای `{test_name}` زیر "
           "`sys.monitoring` (بدون وابستگی تازه). خط اجرایی از جدول "
           "خط بایت‌کد می‌آید؛ خط خالی و کامنت و docstring شمرده "
           "نمی‌شود.", "",
           "| فایل | خط اجرایی | پوشش‌یافته | درصد |",
           "|---|---:|---:|---:|"]
    for path, s in stats.items():
        out.append(f"| `{os.path.basename(path)}` "
                   f"| {len(s['executable'])} "
                   f"| {len(s['executed'])} "
                   f"| {s['percent']:.1f}٪ |")
    out.append("")
    for path, s in stats.items():
        out.append(f"## خط‌های پوشش‌نیافتهٔ "
                   f"`{os.path.basename(path)}`")
        out.append("")
        out.append(compress_ranges(s["missing"]))
        out.append("")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Taraz test-coverage report (stdlib only)")
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--target", default=os.path.join(here, "mr.py"))
    parser.add_argument("--test",
                        default=os.path.join(here, "test_mr.py"))
    parser.add_argument("--out",
                        default=os.path.join(here, "COVERAGE-fa.md"))
    args = parser.parse_args(argv)
    for path in (args.target, args.test):
        if not os.path.isfile(path):
            print(f"coverage: file not found: {path}",
                  file=sys.stderr)
            return 2
    failure = []

    def runner():
        old_cwd, old_argv = os.getcwd(), sys.argv
        os.chdir(os.path.dirname(os.path.abspath(args.test)))
        sys.argv = [os.path.basename(args.test)]
        sys.path.insert(0, os.getcwd())
        try:
            with redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                runpy.run_path(os.path.abspath(args.test),
                               run_name="__main__")
        except BaseException as exc:  # report still written below
            failure.append(exc)
        finally:
            if sys.path and sys.path[0] == os.getcwd():
                sys.path.pop(0)
            os.chdir(old_cwd)
            sys.argv = old_argv

    stats = measure([args.target], runner)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(render_report(stats, os.path.basename(args.test)))
    for path, s in stats.items():
        print(f"{os.path.basename(path)}: "
              f"{len(s['executed'])}/{len(s['executable'])} lines "
              f"({s['percent']:.1f}%) -> {args.out}")
    if failure:
        print(f"coverage: test run failed: {failure[0]!r}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
