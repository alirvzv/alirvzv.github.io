"""Phase 270: alpha release-readiness check (alphacheck).

Counts what the extension campaign has actually shipped: ext_*.py
modules beside this file, the functions they register, their
test_ext_*.py files, and the help examples those functions declare.
Every help text is checked for the three-part contract (signature
line, description, runnable 'مثال:' line).  With alphacheck('run',
true) each declared example is also executed through mr.run_source
and pass/fail counted -- alphacheck's own example is excluded from
execution so the check cannot recurse into itself.  `ready` is true
only when every module has a test file, every help text is complete
and (when examples were run) every example passed.
"""
import glob
import importlib.util
import os
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def load_module(path, tag):
        name = f"_alphacheck_{tag}_{os.path.splitext(os.path.basename(path))[0]}"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def alphacheck(it, a):
        run_examples = False
        if a:
            opts = H["name_value"]("alphacheck", a, ["run"])
            if "run" in opts:
                try:
                    run_examples = bool(H["scalar"](opts["run"]))
                except EvalError:
                    raise EvalError("alphacheck: گزینهٔ 'run' منطقی "
                                    "است: alphacheck('run', true)") \
                        from None
        here = os.path.dirname(os.path.abspath(__file__))
        ext_files = sorted(glob.glob(os.path.join(here, "ext_*.py")))
        test_files = sorted(glob.glob(
            os.path.join(here, "test_ext_*.py")))
        def phase_key(path):
            # ext_phase261_textstats.py pairs with test_ext_phase261.py
            m = re.search(r"phase(\d+)", os.path.basename(path))
            return m.group(1) if m else os.path.basename(path)

        test_keys = {phase_key(p) for p in test_files}
        functions = 0
        help_examples = 0
        help_ok = 0
        examples = []          # (function name, example source)
        modules_without_test = 0
        load_failures = 0
        first_failure = ""
        for i, path in enumerate(ext_files):
            stem = os.path.splitext(os.path.basename(path))[0]
            if phase_key(path) not in test_keys:
                modules_without_test += 1
            try:
                entries = load_module(path, i).register(H)
            except Exception as exc:  # a broken module is a finding
                load_failures += 1
                if not first_failure:
                    first_failure = f"{stem}: {exc}"
                continue
            for name, entry in entries.items():
                functions += 1
                help_text = entry[1] if len(entry) > 1 else ""
                lines = [ln for ln in str(help_text).splitlines()
                         if ln.strip()]
                example = ""
                for ln in lines:
                    if ln.strip().startswith("مثال:"):
                        example = ln.split("مثال:", 1)[1].strip()
                if example:
                    help_examples += 1
                    examples.append((name, example))
                if len(lines) >= 3 and example:
                    help_ok += 1
        examples_run = examples_passed = examples_failed = 0
        if run_examples:
            import mr  # fully loaded by call time; examples run in it
            for name, example in examples:
                if name == "alphacheck":
                    continue  # never recurse into this very check
                examples_run += 1
                try:
                    mr.run_source(example)
                    examples_passed += 1
                except Exception as exc:
                    examples_failed += 1
                    if not first_failure:
                        first_failure = f"{name}: {exc}"
        try:
            import mr
            total_builtins = len(mr.BUILTINS)
        except Exception:
            total_builtins = functions
        ready = bool(ext_files) and load_failures == 0 \
            and modules_without_test == 0 and functions > 0 \
            and help_ok == functions \
            and (not run_examples or examples_failed == 0)
        fields = ["version", "extFiles", "testFiles", "functions",
                  "totalBuiltins", "helpExamples", "helpOk",
                  "modulesWithoutTest", "loadFailures", "examplesRun",
                  "examplesPassed", "examplesFailed", "firstFailure",
                  "ready"]
        row = {
            "version": H["version"],
            "extFiles": num(len(ext_files)),
            "testFiles": num(len(test_files)),
            "functions": num(functions),
            "totalBuiltins": num(total_builtins),
            "helpExamples": num(help_examples),
            "helpOk": num(help_ok),
            "modulesWithoutTest": num(modules_without_test),
            "loadFailures": num(load_failures),
            "examplesRun": num(examples_run),
            "examplesPassed": num(examples_passed),
            "examplesFailed": num(examples_failed),
            "firstFailure": first_failure,
            "ready": H["logical_scalar"](ready),
        }
        return StructArray(fields, [[row]])

    return {"alphacheck": (
        alphacheck,
        "r = alphacheck()  یا  r = alphacheck('run', true)\n"
        "سنجش آمادگی انتشار آلفا: شمار ماژول‌های ext و فایل‌های تست و "
        "تابع‌های ثبت‌شده و مثال‌های help، کامل‌بودن متن راهنمای هر تابع "
        "(امضا، شرح، مثال) و حکم ready. با گزینهٔ 'run' هر مثال help "
        "واقعاً اجرا و گذر و شکستش شمرده می‌شود.\n"
        "مثال: r = alphacheck()",
        (-1, 1), "ابزار توسعه")}
