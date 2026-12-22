#!/usr/bin/env python3
"""Phase 619 tests: events/listeners/listenerCount/clearListeners/
setListenersEnabled.  Counts hand-tracked through each scenario."""
from mr import run_source, EvalError

SRC = """
classdef Bell < handle
 events
  Rang
  Tolled
 end
 properties
  hits = 0
 end
end
classdef Box
 properties
  x = 1
 end
end
"""


def val(src, var="x"):
    return run_source(SRC + src).env[var]


def num(src):
    return float(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(SRC + src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


assert [r[0] for r in val("b = Bell(); x = events(b);").data] == \
    ["Rang", "Tolled"]
assert [r[0] for r in val("x = events('Bell');").data] == \
    ["Rang", "Tolled"]
assert val("x = events(3);").data == []
expect_error("x = events('Nope');")

setup = ("b = Bell(); "
         "l1 = addlistener(b, 'Rang', @(s, e) disp(1)); "
         "l2 = addlistener(b, 'Rang', @(s, e) disp(2)); "
         "l3 = addlistener(b, 'Tolled', @(s, e) disp(3)); ")
assert num(setup + "x = listenerCount(b);") == 3
assert num(setup + "x = listenerCount(b, 'Rang');") == 2
assert num(setup + "x = listenerCount(b, 'Tolled');") == 1
assert num(setup + "t = listeners(b); x = numel(t);") == 3
assert val(setup + "t = listeners(b); x = {t.EventName};").data == \
    [["Rang", "Rang", "Tolled"]]
assert val(setup + "t = listeners(b, 'Tolled'); x = t.SourceClass;") \
    == "Bell"
expect_error(setup + "x = listenerCount(b, 'Shook');")
expect_error("x = listenerCount(Box());")

# disabling in bulk: notify runs none, registration remains
assert num(setup + "n = setListenersEnabled(b, false, 'Rang'); x = n;") == 2
assert num(setup + "setListenersEnabled(b, false, 'Rang'); "
                   "x = notify(b, 'Rang');") == 0
assert num(setup + "setListenersEnabled(b, false, 'Rang'); "
                   "x = listenerCount(b, 'Rang');") == 2
# re-enable one event only; the other stays enabled throughout
assert num(setup + "setListenersEnabled(b, false); "
                   "setListenersEnabled(b, true, 'Tolled'); "
                   "x = notify(b, 'Tolled');") == 1
assert num(setup + "setListenersEnabled(b, false); "
                   "setListenersEnabled(b, true, 'Tolled'); "
                   "x = notify(b, 'Rang');") == 0

# clearing one event leaves the other; cleared listener is invalid
assert num(setup + "n = clearListeners(b, 'Rang'); x = n;") == 2
assert num(setup + "clearListeners(b, 'Rang'); "
                   "x = listenerCount(b);") == 1
assert num(setup + "clearListeners(b, 'Rang'); "
                   "x = notify(b, 'Rang');") == 0
assert not bool(val(setup + "clearListeners(b, 'Rang'); "
                            "x = isvalid(l1);")[0, 0])
assert bool(val(setup + "clearListeners(b, 'Rang'); "
                        "x = isvalid(l3);")[0, 0])
# clearing all, and another object's listeners are untouched
two = setup + ("c = Bell(); "
               "lc = addlistener(c, 'Rang', @(s, e) disp(9)); ")
assert num(two + "clearListeners(b); x = listenerCount(c);") == 1
assert num(two + "clearListeners(b); x = notify(c, 'Rang');") == 1
assert num(setup + "x = clearListeners(b);") == 3
print("phase 619 eventlistener: all tests passed")
