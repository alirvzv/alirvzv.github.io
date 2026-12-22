#!/usr/bin/env python3
"""Phase 364 tests: hand-counted weekdays and fractions."""
from mr import run_source, EvalError


def num(src):
    return float(run_source(src).env["x"][0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Jan 2024: Jan 1 Mon. Business days in (Jan1, Jan31]: weekdays
# 2-5,8-12,15-19,22-26,29-31 = 4+5+5+5+3 = 22
assert num("x = busdaycount('2024-01-01','2024-01-31');") == 22
assert num("x = busdaycount('2024-01-31','2024-01-01');") == -22
assert num("x = busdaycount('2024-01-05','2024-01-08');") == 1  # Fri->Mon
assert num("x = busdaycount('2024-01-05','2024-01-05');") == 0
# one weekday holiday inside removes one; a Saturday holiday removes none
assert num("x = busdaycount('2024-01-01','2024-01-31',{'2024-01-15'});") == 21
assert num("x = busdaycount('2024-01-01','2024-01-31',{'2024-01-13'});") == 22
# consistency with existing busday: Fri Jan 5 + 5 business days = Fri Jan 12
assert num("x = busdaycount(datenum(2024,1,5), busday(datenum(2024,1,5),5));") == 5
# eomdate: Feb 2024 leap -> 29th; Feb 2023 -> 28th; Apr -> 30th
assert num("x = eomdate(2024,2) - datenum(2024,2,29);") == 0
assert num("x = eomdate(2023,2) - datenum(2023,2,28);") == 0
assert num("x = eomdate(2024,4) - datenum(2024,4,30);") == 0
# yearfrac: 2024-01-01 -> 2024-07-01 is 182 actual days
assert abs(num("x = yearfrac('2024-01-01','2024-07-01',3);") - 182/365) < 1e-12
assert abs(num("x = yearfrac('2024-01-01','2024-07-01',2);") - 182/360) < 1e-12
assert abs(num("x = yearfrac('2024-01-01','2024-07-01',1);") - 182/366) < 1e-12
assert num("x = yearfrac('2023-01-01','2024-01-01',1);") == 1.0
# 30/360: Jan 31 -> Jul 31: dd1 31->30, dd2 31->30 (dd1>=30): 6*30/360=0.5
assert num("x = yearfrac('2024-01-31','2024-07-31',0);") == 0.5
assert num("x = yearfrac('2024-01-15','2024-04-15');") == 0.25
expect_error("x = busdaycount('2024/01/01','2024-01-31');")
expect_error("x = eomdate(2024, 13);")
expect_error("x = yearfrac('2024-01-01','2024-07-01',4);")
print("phase 364 busdaycount/eomdate/yearfrac: all tests passed")
