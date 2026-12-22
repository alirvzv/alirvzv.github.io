"""Phase 930: LR(0)/SLR parser generator (lrparse).

Grammar as a cellstr of productions 'E -> E + T' (or one text
with ';' between productions); symbols are whitespace separated,
the left-hand side is a nonterminal, every other symbol is a
terminal, and 'eps' alone is an empty right-hand side.  The
canonical LR(0) collection, FIRST/FOLLOW sets and the SLR
ACTION/GOTO tables are built; shift/reduce and reduce/reduce
conflicts are counted and resolved shift-first, then by the
earlier production.  The input token text is then parsed and
the action trace and reduction sequence returned.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def lrparse(it, a):
        if len(a) != 2:
            raise EvalError(
                "lrparse دو ورودی می‌خواهد: [accepted, info] = "
                "lrparse(grammar, tokens)")
        # Grammar: cellstr or ';'-separated text.
        grammar_value = a[0]
        if isinstance(grammar_value, CellArray):
            lines = []
            for cell in grammar_value.flat_column_major():
                t = H["text_of"](cell)
                if t is None:
                    raise EvalError(
                        "lrparse: grammar سلول رشته‌ای است")
                lines.append(t)
        else:
            t = H["text_of"](grammar_value)
            if t is None:
                raise EvalError(
                    "lrparse: grammar سلول رشته‌ای یا رشته است")
            lines = [part for part in t.split(";") if part.strip()]
        tokens_text = H["text_of"](a[1])
        if tokens_text is None:
            raise EvalError("lrparse: tokens رشته است")
        if len(lines) > 200:
            raise EvalError("lrparse: تولیدها بیش از اندازه‌اند")
        productions = []  # (lhs, rhs tuple)
        for line in lines:
            lhs, sep, rhs = line.partition("->")
            lhs = lhs.strip()
            if not sep or not lhs or len(lhs.split()) != 1:
                raise EvalError(
                    f"lrparse: تولید نامعتبر «{line}»؛ صورت آن "
                    "«A -> ...» است")
            symbols = rhs.split()
            if not symbols:
                raise EvalError(
                    f"lrparse: سمت راست تولید «{line}» تهی است؛ "
                    "برای تهی eps بنویسید")
            if symbols == ["eps"]:
                symbols = []
            elif "eps" in symbols:
                raise EvalError(
                    "lrparse: eps فقط به‌تنهایی سمت راست می‌شود")
            productions.append((lhs, tuple(symbols)))
        if not productions:
            raise EvalError("lrparse: گرامر تهی است")
        nonterminals = []
        for lhs, _rhs in productions:
            if lhs not in nonterminals:
                nonterminals.append(lhs)
        nt_set = set(nonterminals)
        terminals = []
        for _lhs, rhs in productions:
            for sym in rhs:
                if sym not in nt_set and sym not in terminals:
                    terminals.append(sym)
        if len(nonterminals) + len(terminals) > 200:
            raise EvalError("lrparse: نمادها بیش از اندازه‌اند")
        start_symbol = productions[0][0]
        augmented = start_symbol + "'"
        while augmented in nt_set:
            augmented += "'"
        prods = [(augmented, (start_symbol,))] + productions
        by_lhs = {}
        for i, (lhs, _rhs) in enumerate(prods):
            by_lhs.setdefault(lhs, []).append(i)

        # FIRST and FOLLOW (eps as None in FIRST).
        first = {nt: set() for nt in nt_set | {augmented}}
        changed = True
        rounds = 0
        while changed and rounds < 10000:
            rounds += 1
            changed = False
            for lhs, rhs in prods:
                before = len(first[lhs])
                if not rhs:
                    first[lhs].add(None)
                else:
                    for sym in rhs:
                        if sym in nt_set or sym == augmented:
                            first[lhs] |= first[sym] - {None}
                            if None not in first[sym]:
                                break
                        else:
                            first[lhs].add(sym)
                            break
                    else:
                        first[lhs].add(None)
                if len(first[lhs]) != before:
                    changed = True
        follow = {nt: set() for nt in nt_set | {augmented}}
        follow[augmented].add("$")
        changed = True
        rounds = 0
        while changed and rounds < 10000:
            rounds += 1
            changed = False
            for lhs, rhs in prods:
                for i, sym in enumerate(rhs):
                    if sym not in nt_set:
                        continue
                    before = len(follow[sym])
                    rest = rhs[i + 1:]
                    nullable = True
                    for nxt in rest:
                        if nxt in nt_set:
                            follow[sym] |= first[nxt] - {None}
                            if None not in first[nxt]:
                                nullable = False
                                break
                        else:
                            follow[sym].add(nxt)
                            nullable = False
                            break
                    if nullable:
                        follow[sym] |= follow[lhs]
                    if len(follow[sym]) != before:
                        changed = True

        # Canonical LR(0) collection.
        def closure(items):
            items = set(items)
            stack = list(items)
            while stack:
                p, dot = stack.pop()
                rhs = prods[p][1]
                if dot < len(rhs) and rhs[dot] in by_lhs:
                    for q in by_lhs[rhs[dot]]:
                        item = (q, 0)
                        if item not in items:
                            items.add(item)
                            stack.append(item)
            return frozenset(items)

        def goto(items, sym):
            moved = {(p, dot + 1) for p, dot in items
                     if dot < len(prods[p][1])
                     and prods[p][1][dot] == sym}
            return closure(moved) if moved else None

        states = [closure({(0, 0)})]
        state_index = {states[0]: 0}
        transitions = []  # per state: sym -> state
        cursor = 0
        symbols_order = nonterminals + terminals
        while cursor < len(states):
            if len(states) > 500:
                raise EvalError(
                    "lrparse: حالت‌های LR بیش از اندازه‌اند")
            items = states[cursor]
            trans = {}
            for sym in symbols_order:
                target = goto(items, sym)
                if target is None:
                    continue
                if target not in state_index:
                    state_index[target] = len(states)
                    states.append(target)
                trans[sym] = state_index[target]
            transitions.append(trans)
            cursor += 1

        # SLR ACTION table with conflict accounting.
        # action[(state, terminal)] = ('shift', s) / ('reduce', p)
        #                              / ('accept',)
        action = {}
        conflicts = 0
        conflict_cells = set()

        def set_action(state, term, act):
            nonlocal conflicts
            key = (state, term)
            existing = action.get(key)
            if existing is None:
                action[key] = act
                return
            if existing == act:
                return
            if key not in conflict_cells:
                conflict_cells.add(key)
                conflicts += 1
            # Resolution: shift beats reduce; earlier production
            # beats later; accept beats everything.
            rank = {"accept": 0, "shift": 1, "reduce": 2}
            if rank[act[0]] < rank[existing[0]]:
                action[key] = act
            elif act[0] == existing[0] == "reduce" \
                    and act[1] < existing[1]:
                action[key] = act

        for si, items in enumerate(states):
            for sym, target in transitions[si].items():
                if sym not in nt_set:
                    set_action(si, sym, ("shift", target))
            for p, dot in items:
                lhs, rhs = prods[p]
                if dot != len(rhs):
                    continue
                if p == 0:
                    set_action(si, "$", ("accept",))
                else:
                    for term in follow[lhs]:
                        set_action(si, term, ("reduce", p))

        # Parse the token stream.
        tokens = tokens_text.split()
        if len(tokens) > 10000:
            raise EvalError("lrparse: نشانه‌ها بیش از اندازه‌اند")
        for tok in tokens:
            if tok not in terminals:
                raise EvalError(
                    f"lrparse: نشانهٔ «{tok}» پایانهٔ گرامر نیست")
        stack = [0]
        trace = []
        reductions = []
        pos = 0
        shifts = 0
        for _step in range(100000):
            state = stack[-1]
            look = tokens[pos] if pos < len(tokens) else "$"
            act = action.get((state, look))
            if act is None:
                where = (f"نشانهٔ {pos + 1} «{look}»"
                         if look != "$" else "پایان ورودی")
                raise EvalError(
                    f"lrparse: خطای نحوی در {where} "
                    f"(حالت {state + 1})")
            if act[0] == "accept":
                trace.append("accept")
                break
            if act[0] == "shift":
                trace.append(f"shift {look}")
                stack.append(act[1])
                pos += 1
                shifts += 1
            else:
                p = act[1]
                lhs, rhs = prods[p]
                text = f"{lhs} -> {' '.join(rhs) if rhs else 'eps'}"
                trace.append(f"reduce {text}")
                reductions.append(text)
                if rhs:
                    del stack[-len(rhs):]
                goto_state = transitions[stack[-1]].get(lhs)
                if goto_state is None:
                    raise EvalError(
                        "lrparse: گذار GOTO گمشده است (خطای داخلی)")
                stack.append(goto_state)
        else:
            raise EvalError("lrparse: تجزیه به سقف گام رسید")
        fields = ["accepted", "nStates", "nConflicts", "nShifts",
                  "nReductions", "trace", "reductions",
                  "nProductions", "nTerminals", "nNonterminals"]
        row = {
            "accepted": num(1),
            "nStates": num(len(states)),
            "nConflicts": num(conflicts),
            "nShifts": num(shifts),
            "nReductions": num(len(reductions)),
            "trace": CellArray([trace]) if trace else CellArray([]),
            "reductions": CellArray([reductions]) if reductions
                          else CellArray([]),
            "nProductions": num(len(productions)),
            "nTerminals": num(len(terminals)),
            "nNonterminals": num(len(nonterminals)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(1), info])

    return {
        "lrparse": (
            lrparse,
            "[accepted, info] = lrparse(grammar, tokens)\n"
            "مولد تجزیه‌گر LR: گرامر سلول رشته‌ای تولیدها به صورت "
            "«E -> E + T» است (نمادها با فاصله جدا، سمت چپ "
            "ناپایانه و eps تولید تهی) و tokens رشتهٔ نشانه‌های "
            "فاصله‌جداست. مجموعهٔ متعارف LR(0)، مجموعه‌های FIRST "
            "و FOLLOW و جدول SLR ساخته می‌شود؛ تعارض‌های "
            "shift/reduce و reduce/reduce شمرده و با اولویت shift "
            "حل می‌شوند. شمار حالت و تعارض، رد کنش‌ها و دنبالهٔ "
            "کاهش‌ها برمی‌گردد و خطای نحوی جایگاه نشانه را "
            "می‌گوید.\n"
            "مثال: [accepted, info] = lrparse("
            "{'E -> E + T','E -> T','T -> T * F','T -> F',"
            "'F -> ( E )','F -> id'}, 'id + id * id')",
            (2, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
