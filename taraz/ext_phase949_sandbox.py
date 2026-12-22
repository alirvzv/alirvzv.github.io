"""Phase 949: execution sandbox (sandbox).

Runs an untrusted program -- a numeric matrix of [opcode, arg]
rows for a tiny stack machine -- under hard resource quotas:
a fuel budget (instruction cap, so non-termination is a trap,
not a hang), a bounded data memory, a bounded operand stack,
and a syscall whitelist (any other syscall id traps before it
can act).  Every fault is a trap status with a reason, never a
host exception: stack underflow/overflow, division by zero,
out-of-range jump or memory address, unknown opcode.

Opcodes: 1 push arg, 2 add, 3 sub, 4 mul, 5 div, 6 dup,
7 swap, 8 drop, 9 store arg (pop into mem[arg]), 10 load arg,
11 syscall arg (pop one value to the output log), 12 jmp arg,
13 jz arg (pop, jump if zero), 14 halt, 15 mod, 16 neg,
17 lt (push a<b), 18 eq (push a==b).  Jump targets and memory
addresses are 1-based.  Binary ops pop b then a and push a op b.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar_int(v, what, lo, hi):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"sandbox: {what} عدد صحیح است") \
                from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(
                f"sandbox: {what} عدد صحیح میان {lo} و {hi} است")
        return int(x)

    def sandbox(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError(
                "sandbox برنامه و سهمیه‌های اختیاری می‌خواهد: "
                "info = sandbox(program, fuel, memSize, "
                "allowedSyscalls)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("sandbox: برنامه ماتریس عددی است")
        prog = H["as_array"](a[0])
        if np.iscomplexobj(prog):
            if np.any(prog.imag != 0):
                raise EvalError("sandbox: برنامه مختلط نیست")
            prog = prog.real
        prog = np.asarray(prog, dtype=float)
        if prog.ndim != 2 or prog.shape[1] != 2 or prog.size == 0:
            raise EvalError(
                "sandbox: هر سطر برنامه [opcode, arg] است")
        if prog.shape[0] > 100000:
            raise EvalError("sandbox: برنامه بیش از اندازه است")
        if not np.all(np.isfinite(prog)):
            raise EvalError("sandbox: برنامه متناهی است")
        if np.any(prog[:, 0] != np.round(prog[:, 0])):
            raise EvalError("sandbox: opcode عدد صحیح است")
        fuel = 10000
        mem_size = 256
        allowed = set()
        if len(a) >= 2:
            fuel = scalar_int(a[1], "fuel", 1, 10000000)
        if len(a) >= 3:
            mem_size = scalar_int(a[2], "memSize", 1, 1000000)
        if len(a) >= 4:
            if H["text_of"](a[3]) is not None:
                raise EvalError(
                    "sandbox: allowedSyscalls بردار عددی است")
            arr = np.asarray(H["as_array"](a[3]), dtype=float)
            if arr.size and (arr.ndim != 2
                             or min(arr.shape) != 1
                             or not np.all(np.isfinite(arr))
                             or np.any(arr != np.round(arr))):
                raise EvalError(
                    "sandbox: allowedSyscalls بردار شناسه‌های "
                    "عدد صحیح است")
            allowed = {int(x) for x in arr.ravel()}
        stack_cap = 1024
        stack = []
        memory = [0.0] * mem_size
        touched = set()
        output = []
        pc = 0
        steps = 0
        status = "ok"
        reason = ""

        def trap(why):
            return why

        while True:
            if pc >= prog.shape[0]:
                break  # fell off the end: normal termination
            if steps >= fuel:
                status, reason = "trap", "fuel"
                break
            op = int(prog[pc, 0])
            arg = float(prog[pc, 1])
            steps += 1
            pc += 1
            fault = None
            if op == 1:  # push
                if len(stack) >= stack_cap:
                    fault = "stack-overflow"
                else:
                    stack.append(arg)
            elif op in (2, 3, 4, 5, 15, 17, 18):
                if len(stack) < 2:
                    fault = "stack-underflow"
                else:
                    b = stack.pop()
                    x = stack.pop()
                    if op == 2:
                        stack.append(x + b)
                    elif op == 3:
                        stack.append(x - b)
                    elif op == 4:
                        stack.append(x * b)
                    elif op == 5:
                        if b == 0:
                            fault = "div-zero"
                        else:
                            stack.append(x / b)
                    elif op == 15:
                        if b == 0:
                            fault = "div-zero"
                        else:
                            stack.append(x % b)
                    elif op == 17:
                        stack.append(1.0 if x < b else 0.0)
                    else:
                        stack.append(1.0 if x == b else 0.0)
            elif op == 6:  # dup
                if not stack:
                    fault = "stack-underflow"
                elif len(stack) >= stack_cap:
                    fault = "stack-overflow"
                else:
                    stack.append(stack[-1])
            elif op == 7:  # swap
                if len(stack) < 2:
                    fault = "stack-underflow"
                else:
                    stack[-1], stack[-2] = stack[-2], stack[-1]
            elif op == 8:  # drop
                if not stack:
                    fault = "stack-underflow"
                else:
                    stack.pop()
            elif op in (9, 10):  # store / load
                if arg != int(arg) or not 1 <= arg <= mem_size:
                    fault = "memory"
                elif op == 9:
                    if not stack:
                        fault = "stack-underflow"
                    else:
                        memory[int(arg) - 1] = stack.pop()
                        touched.add(int(arg))
                else:
                    if len(stack) >= stack_cap:
                        fault = "stack-overflow"
                    else:
                        stack.append(memory[int(arg) - 1])
            elif op == 11:  # syscall
                if arg != int(arg) or int(arg) not in allowed:
                    fault = "syscall-denied"
                elif not stack:
                    fault = "stack-underflow"
                else:
                    output.append(stack.pop())
            elif op == 12:  # jmp
                if arg != int(arg) or not 1 <= arg <= prog.shape[0]:
                    fault = "jump"
                else:
                    pc = int(arg) - 1
            elif op == 13:  # jz
                if not stack:
                    fault = "stack-underflow"
                elif stack.pop() == 0:
                    if arg != int(arg) or \
                            not 1 <= arg <= prog.shape[0]:
                        fault = "jump"
                    else:
                        pc = int(arg) - 1
            elif op == 14:  # halt
                break
            elif op == 16:  # neg
                if not stack:
                    fault = "stack-underflow"
                else:
                    stack.append(-stack.pop())
            else:
                fault = "bad-opcode"
            if fault is not None:
                status, reason = "trap", trap(fault)
                break
        fields = ["status", "reason", "stack", "output",
                  "steps", "memoryUsed", "fuel"]
        row = {"status": status, "reason": reason,
               "stack": np.array([stack], dtype=float)
               if stack else np.zeros((1, 0)),
               "output": np.array([output], dtype=float)
               if output else np.zeros((1, 0)),
               "steps": num(steps),
               "memoryUsed": num(len(touched)),
               "fuel": num(fuel)}
        return StructArray(fields, [[row]])

    return {"sandbox": (
        sandbox,
        "info = sandbox(program, fuel, memSize, "
        "allowedSyscalls)\n"
        "جعبهٔ شن اجرا: برنامهٔ نامطمئن ماتریس [opcode, arg] "
        "ماشین پشته‌ای کوچک زیر سهمیهٔ سخت اجرا می‌شود: بودجهٔ "
        "سوخت (سقف دستور، پس ناتمامی دام است نه آویزان‌شدن)، "
        "حافظهٔ دادهٔ کران‌دار، پشتهٔ کران‌دار و فهرست سفید "
        "فراخوان سامانه؛ هر خطا وضعیت trap با دلیل است، نه "
        "استثنای میزبان. opcodeها: 1 push و 2 add و 3 sub و "
        "4 mul و 5 div و 6 dup و 7 swap و 8 drop و 9 store و "
        "10 load و 11 syscall و 12 jmp و 13 jz و 14 halt و "
        "15 mod و 16 neg و 17 lt و 18 eq؛ نشانی‌ها از 1.\n"
        "مثال: program = [1 6; 1 7; 4 0; 11 1; 14 0]; "
        "info = sandbox(program, 100, 16, [1]);",
        (-1, 1), "رمزنگاری و امنیت داده")}
