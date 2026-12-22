"""Phase 927: bytecode stack VM (bytecodevm).

Program text: instructions separated by ';' or newlines.
Opcodes: PUSH x, POP, DUP, SWAP, ADD, SUB, MUL, DIV, MOD,
NEG, EQ, LT, GT (1/0), LOAD slot, STORE slot (1-based slots),
JMP addr, JZ addr (pops; jumps when zero; addr is the 1-based
instruction index), PRINT (pops into the output vector), HALT.
Stack underflow, division by zero, an uninitialised slot and
the step cap are explicit errors.  The final stack, printed
output and executed-step count come back.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    NO_ARG = {"POP", "DUP", "SWAP", "ADD", "SUB", "MUL", "DIV",
              "MOD", "NEG", "EQ", "LT", "GT", "PRINT", "HALT"}
    WITH_ARG = {"PUSH", "LOAD", "STORE", "JMP", "JZ"}

    def bytecodevm(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "bytecodevm یک یا دو ورودی می‌خواهد: "
                "[stack, info] = bytecodevm(program, maxSteps)")
        src = H["text_of"](a[0])
        if src is None:
            raise EvalError("bytecodevm: program رشته است")
        if len(src) > 100000:
            raise EvalError("bytecodevm: متن بیش از اندازه است")
        max_steps = 100000
        if len(a) == 2:
            arr = H["as_array"](a[1])
            if arr.size != 1 or float(arr.ravel()[0]) != int(
                    float(arr.ravel()[0])):
                raise EvalError("bytecodevm: maxSteps عدد صحیح است")
            max_steps = int(float(arr.ravel()[0]))
            if not 1 <= max_steps <= 10000000:
                raise EvalError("bytecodevm: maxSteps مثبت است")
        program = []
        for chunk in src.replace("\n", ";").split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = chunk.split()
            op = parts[0].upper()
            if op in NO_ARG:
                if len(parts) != 1:
                    raise EvalError(
                        f"bytecodevm: {op} عملوند نمی‌گیرد")
                program.append((op, None))
            elif op in WITH_ARG:
                if len(parts) != 2:
                    raise EvalError(
                        f"bytecodevm: {op} یک عملوند می‌خواهد")
                try:
                    operand = float(parts[1])
                except ValueError:
                    raise EvalError(
                        f"bytecodevm: عملوند {op} عددی نیست: "
                        f"«{parts[1]}»")
                if op != "PUSH" and (operand != int(operand)
                                      or operand < 1):
                    raise EvalError(
                        f"bytecodevm: عملوند {op} شاخص یک‌مبنای "
                        "صحیح است")
                program.append((op, operand))
            else:
                raise EvalError(
                    f"bytecodevm: دستور ناشناخته «{parts[0]}»")
        if not program:
            raise EvalError("bytecodevm: برنامه تهی است")
        if len(program) > 10000:
            raise EvalError("bytecodevm: دستورها بیش از اندازه‌اند")
        for op, operand in program:
            if op in ("JMP", "JZ") and operand > len(program):
                raise EvalError(
                    "bytecodevm: نشانی پرش بیرون برنامه است")
            if op in ("LOAD", "STORE") and operand > 1024:
                raise EvalError(
                    "bytecodevm: شمارهٔ خانه بیش از ۱۰۲۴ است")
        stack = []
        slots = {}
        output = []
        pc = 0
        steps = 0

        def pop(op):
            if not stack:
                raise EvalError(
                    f"bytecodevm: پشته در {op} تهی است (کم‌ریز)")
            return stack.pop()

        while pc < len(program):
            steps += 1
            if steps > max_steps:
                raise EvalError(
                    "bytecodevm: گام‌ها از سقف گذشت؛ حلقهٔ "
                    "بی‌پایان محتمل است")
            op, operand = program[pc]
            pc += 1
            if op == "HALT":
                break
            if op == "PUSH":
                stack.append(operand)
            elif op == "POP":
                pop(op)
            elif op == "DUP":
                if not stack:
                    raise EvalError(
                        "bytecodevm: پشته در DUP تهی است (کم‌ریز)")
                stack.append(stack[-1])
            elif op == "SWAP":
                top = pop(op)
                second = pop(op)
                stack.append(top)
                stack.append(second)
            elif op == "NEG":
                stack.append(-pop(op))
            elif op == "PRINT":
                output.append(pop(op))
            elif op == "LOAD":
                slot = int(operand)
                if slot not in slots:
                    raise EvalError(
                        f"bytecodevm: خانهٔ {slot} مقداردهی نشده است")
                stack.append(slots[slot])
            elif op == "STORE":
                slots[int(operand)] = pop(op)
            elif op == "JMP":
                pc = int(operand) - 1
            elif op == "JZ":
                if pop(op) == 0:
                    pc = int(operand) - 1
            else:
                rv = pop(op)
                lv = pop(op)
                if op == "ADD":
                    stack.append(lv + rv)
                elif op == "SUB":
                    stack.append(lv - rv)
                elif op == "MUL":
                    stack.append(lv * rv)
                elif op in ("DIV", "MOD"):
                    if rv == 0:
                        raise EvalError("bytecodevm: تقسیم بر صفر")
                    stack.append(lv / rv if op == "DIV" else lv % rv)
                elif op == "EQ":
                    stack.append(1.0 if lv == rv else 0.0)
                elif op == "LT":
                    stack.append(1.0 if lv < rv else 0.0)
                else:  # GT
                    stack.append(1.0 if lv > rv else 0.0)
            if len(stack) > 100000:
                raise EvalError("bytecodevm: پشته بیش از اندازه شد")
        fields = ["stack", "output", "steps", "nInstructions",
                  "nSlots"]
        row = {
            "stack": np.array([stack], dtype=float) if stack
                     else np.zeros((1, 0)),
            "output": np.array([output], dtype=float) if output
                      else np.zeros((1, 0)),
            "steps": num(steps),
            "nInstructions": num(len(program)),
            "nSlots": num(len(slots)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([stack], dtype=float) if stack
                 else np.zeros((1, 0)), info])

    return {
        "bytecodevm": (
            bytecodevm,
            "[stack, info] = bytecodevm(program, maxSteps)\n"
            "ماشین مجازی بایت‌کد پشته‌ای: دستورها با «؛» جدا "
            "می‌شوند؛ PUSH و POP و DUP و SWAP و حساب و مقایسه "
            "(خروجی ۱ یا ۰) و LOAD و STORE با خانه‌های یک‌مبنا و "
            "JMP و JZ با نشانی یک‌مبنای دستور و PRINT و HALT. "
            "پشتهٔ پایانی، خروجی چاپ‌شده و شمار گام اجراشده "
            "برمی‌گردد؛ کم‌ریز پشته، تقسیم بر صفر، خانهٔ "
            "مقداردهی‌نشده و گذر از سقف گام خطای صریح‌اند.\n"
            "مثال: [stack, info] = bytecodevm("
            "'PUSH 3; PUSH 4; ADD; PUSH 5; MUL')",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
