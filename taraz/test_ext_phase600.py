#!/usr/bin/env python3
"""Phase 600 tests: database SQLite, cross-checked with sqlite3."""
import os
import sqlite3
import tempfile

import numpy as np

import mr
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


with tempfile.TemporaryDirectory() as td:
    db = os.path.join(td, "t.db").replace("\\", "/")

    e = env(
        f"database('exec', '{db}', 'CREATE TABLE people "
        "(id INTEGER PRIMARY KEY, name TEXT, score REAL)'); "
        f"n = database('exec', '{db}', 'INSERT INTO people "
        "VALUES (?, ?, ?)', 1, 'O''Brien', 9.5); "
        f"database('exec', '{db}', 'INSERT INTO people VALUES "
        "(?, ?, ?)', 2, 'sara', NaN);")
    assert e["n"][0, 0] == 1
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT id, name, score FROM people ORDER BY id"
    ).fetchall()
    conn.close()
    assert rows == [(1, "O'Brien", 9.5), (2, "sara", None)]

    e = env(f"[T, info] = database('query', '{db}', "
            "'SELECT * FROM people ORDER BY id');")
    table = e["T"]
    cols = dict(zip(table.names, table.cols))
    assert table.names == ["id", "name", "score"]
    assert list(cols["id"][:, 0]) == [1.0, 2.0]
    assert cols["name"].data[0][0] == "O'Brien"
    assert np.isnan(cols["score"][1, 0])
    assert e["info"].data[0][0]["rows"][0, 0] == 2

    # Bound parameter: an injection attempt matches nothing.
    e = env(f"T = database('query', '{db}', 'SELECT * FROM "
            "people WHERE name = ?', ''' OR 1=1 --');")
    assert dict(zip(e["T"].names, e["T"].cols))["id"].shape[0] == 0

    # Insert a Taraz table; sqlite3 reads it back.
    e = env("T = table([10; 20], string({'x'; 'y'}), "
            "[1.5; NaN], 'VariableNames', "
            "{'id', 'label', 'val'}); "
            f"n = database('insert', '{db}', 'items', T);")
    assert e["n"][0, 0] == 2
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT * FROM items ORDER BY id") \
        .fetchall() == [(10, "x", 1.5), (20, "y", None)]
    types = [r[2] for r in conn.execute(
        "PRAGMA table_info(items)")]
    conn.close()
    assert types == ["INTEGER", "TEXT", "REAL"]

    expect_error("T = table(1, 'VariableNames', {'id'}); "
                 f"database('insert', '{db}', 'items', T, "
                 "'Mode', 'fail');")
    env("T = table([30], string({'z'}), [2.5], "
        "'VariableNames', {'id', 'label', 'val'}); "
        f"database('insert', '{db}', 'items', T, 'Mode', "
        "'replace');")
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM items") \
        .fetchone()[0] == 1
    conn.close()

    e = env(f"names = database('tables', '{db}'); "
            f"S = database('schema', '{db}', 'items'); "
            f"info = database('info', '{db}');")
    assert list(e["names"].data[0]) == ["items", "people"]
    assert [r[0] for r in dict(zip(
        e["S"].names, e["S"].cols))["name"].data] == \
        ["id", "label", "val"]
    info = e["info"].data[0][0]
    assert info["tables"][0, 0] == 2
    assert info["sqliteVersion"] == sqlite3.sqlite_version
    assert info["bytes"][0, 0] == os.path.getsize(db)

    # Atomic transaction: failure rolls everything back.
    expect_error(
        f"database('transaction', '{db}', "
        "{'INSERT INTO items VALUES (40, ''w'', 1)', "
        "'INSERT INTO nope VALUES (1)'});")
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM items") \
        .fetchone()[0] == 1
    conn.close()
    e = env(f"n = database('transaction', '{db}', "
            "{'INSERT INTO items VALUES (40, ''w'', 1)', "
            "'UPDATE items SET val = 9 WHERE id = 40'});")
    assert e["n"][0, 0] == 2
    conn = sqlite3.connect(db)
    assert conn.execute(
        "SELECT val FROM items WHERE id = 40").fetchone()[0] == 9
    # A database built by sqlite3 directly is readable.
    conn.execute("CREATE TABLE ext (a TEXT, b BLOB)")
    conn.execute("INSERT INTO ext VALUES ('hi', ?)",
                 (b"\x01\x02\xff",))
    conn.commit()
    conn.close()
    e = env(f"T = database('query', '{db}', 'SELECT * FROM ext');")
    ext_cols = dict(zip(e["T"].names, e["T"].cols))
    assert ext_cols["a"].data[0][0] == "hi"
    blob = ext_cols["b"].data[0][0]
    assert list(blob[0]) == [1.0, 2.0, 255.0]

    expect_error(f"T = database('query', '{db}', "
                 "'SELECT * FROM missing_table');")
    expect_error(f"S = database('schema', '{db}', 'nope');")
    expect_error(f"database('insert', '{db}', 'bad;name', "
                 "table(1));")

example = mr.BUILTIN_HELP["database"].split("مثال: ", 1)[1]
e = env(example)
_cols = dict(zip(e["T"].names, e["T"].cols))
assert _cols["id"][0, 0] == 2
assert _cols["name"].data[0][0] == "b"
print("phase 600 database: all tests passed")
