"""Phase 936: CDCL SAT solver (satsolve).

satsolve(clauses, ...) decides satisfiability of a CNF formula:
rows of the matrix are clauses of signed literals (0 pads short
rows), or a cell array of literal vectors.  The solver is a full
CDCL implementation -- watched literals, 1UIP conflict analysis
with clause learning and backjumping, VSIDS variable activity
with phase saving, Luby restarts and periodic learned-clause
reduction -- not a toy DPLL.  On SAT, info.assignment holds the
signed literal made true for every variable (verified against
the input before returning); on UNSAT it is empty.  Exceeding
'MaxConflicts' raises an error rather than guessing.
"""
import heapq


def _luby(i):
    """Luby restart sequence: 1,1,2,1,1,2,4,1,..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


class _CDCL:
    def __init__(self, clauses, n_vars, max_conflicts):
        self.clauses = [list(c) for c in clauses]
        self.learnt_flags = [False] * len(clauses)
        self.clause_activity = [0.0] * len(clauses)
        self.n_vars = n_vars
        self.max_conflicts = max_conflicts
        self.assign = [0] * (n_vars + 1)
        self.level = [0] * (n_vars + 1)
        self.reason = [-1] * (n_vars + 1)
        self.polarity = [True] * (n_vars + 1)
        self.activity = [0.0] * (n_vars + 1)
        self.var_inc = 1.0
        self.clause_inc = 1.0
        self.trail = []
        self.trail_lim = []
        self.qhead = 0
        self.watches = {lit: [] for lit in
                        range(-n_vars, n_vars + 1) if lit != 0}
        self.heap = [(0.0, v) for v in range(1, n_vars + 1)]
        heapq.heapify(self.heap)
        self.conflicts = 0
        self.decisions = 0
        self.propagations = 0
        self.learned = 0
        self.restarts = 0
        for ci, clause in enumerate(self.clauses):
            self._watch(ci)

    def _watch(self, ci):
        clause = self.clauses[ci]
        self.watches[clause[0]].append(ci)
        if len(clause) > 1:
            self.watches[clause[1]].append(ci)

    def _value(self, lit):
        a = self.assign[abs(lit)]
        return a if lit > 0 else -a

    @property
    def decision_level(self):
        return len(self.trail_lim)

    def _enqueue(self, lit, reason=-1):
        v = self._value(lit)
        if v != 0:
            return v > 0
        var = abs(lit)
        self.assign[var] = 1 if lit > 0 else -1
        self.level[var] = self.decision_level
        self.reason[var] = reason
        self.trail.append(lit)
        self.propagations += 1
        return True

    def _propagate(self):
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            ws = self.watches[-p]
            i = j = 0
            conflict = None
            while i < len(ws):
                ci = ws[i]
                clause = self.clauses[ci]
                i += 1
                if clause is None:
                    continue
                if len(clause) == 1:
                    ws[j] = ci
                    j += 1
                    if self._value(clause[0]) < 0:
                        conflict = ci
                        break
                    continue
                if clause[0] == -p:
                    clause[0], clause[1] = clause[1], clause[0]
                first = clause[0]
                if self._value(first) > 0:
                    ws[j] = ci
                    j += 1
                    continue
                moved = False
                for k in range(2, len(clause)):
                    if self._value(clause[k]) >= 0:
                        clause[1], clause[k] = \
                            clause[k], clause[1]
                        self.watches[clause[1]].append(ci)
                        moved = True
                        break
                if moved:
                    continue
                ws[j] = ci
                j += 1
                if self._value(first) < 0:
                    conflict = ci
                    break
                self._enqueue(first, ci)
            while i < len(ws):
                ws[j] = ws[i]
                j += 1
                i += 1
            del ws[j:]
            if conflict is not None:
                return conflict
        return None

    def _bump_var(self, var):
        self.activity[var] += self.var_inc
        if self.activity[var] > 1e100:
            for v in range(1, self.n_vars + 1):
                self.activity[v] *= 1e-100
            self.var_inc *= 1e-100
            self.heap = [(-self.activity[v], v)
                         for v in range(1, self.n_vars + 1)
                         if self.assign[v] == 0]
            heapq.heapify(self.heap)
        else:
            heapq.heappush(
                self.heap, (-self.activity[var], var))

    def _bump_clause(self, ci):
        self.clause_activity[ci] += self.clause_inc
        if self.clause_activity[ci] > 1e20:
            for i in range(len(self.clause_activity)):
                self.clause_activity[i] *= 1e-20
            self.clause_inc *= 1e-20

    def _analyze(self, conflict_ci):
        learnt = [0]
        seen = set()
        path_count = 0
        p = None
        idx = len(self.trail) - 1
        ci = conflict_ci
        while True:
            clause = self.clauses[ci]
            if self.learnt_flags[ci]:
                self._bump_clause(ci)
            for lit in clause:
                if p is not None and lit == p:
                    continue
                var = abs(lit)
                if var not in seen and self.level[var] > 0:
                    self._bump_var(var)
                    seen.add(var)
                    if self.level[var] >= self.decision_level:
                        path_count += 1
                    else:
                        learnt.append(lit)
            while abs(self.trail[idx]) not in seen:
                idx -= 1
            p = self.trail[idx]
            idx -= 1
            seen.discard(abs(p))
            path_count -= 1
            if path_count <= 0:
                break
            ci = self.reason[abs(p)]
        learnt[0] = -p
        if len(learnt) > 1:
            back_level = max(self.level[abs(l)]
                             for l in learnt[1:])
            # Watch the literal from the deepest level second.
            deepest = max(
                range(1, len(learnt)),
                key=lambda i: self.level[abs(learnt[i])])
            learnt[1], learnt[deepest] = \
                learnt[deepest], learnt[1]
        else:
            back_level = 0
        return learnt, back_level

    def _backtrack(self, level):
        if self.decision_level <= level:
            return
        cut = self.trail_lim[level]
        for lit in self.trail[cut:]:
            var = abs(lit)
            self.polarity[var] = self.assign[var] > 0
            self.assign[var] = 0
            self.reason[var] = -1
            self.level[var] = 0
            heapq.heappush(
                self.heap, (-self.activity[var], var))
        del self.trail[cut:]
        del self.trail_lim[level:]
        self.qhead = len(self.trail)

    def _pick_var(self):
        while self.heap:
            neg_act, var = heapq.heappop(self.heap)
            if self.assign[var] != 0:
                continue
            if -neg_act < self.activity[var] - 1e-12:
                continue
            return var
        return None

    def _reduce_db(self):
        learnt = [ci for ci, flag in enumerate(self.learnt_flags)
                  if flag and self.clauses[ci] is not None]
        if len(learnt) < 2000:
            return
        locked = {self.reason[abs(lit)] for lit in self.trail}
        removable = [ci for ci in learnt if ci not in locked
                     and len(self.clauses[ci]) > 2]
        removable.sort(
            key=lambda ci: self.clause_activity[ci])
        for ci in removable[:len(removable) // 2]:
            self.clauses[ci] = None

    def solve(self):
        """True SAT, False UNSAT, None conflict budget spent."""
        for clause in self.clauses:
            if len(clause) == 1:
                if not self._enqueue(clause[0]):
                    return False
        restart_index = 1
        conflicts_at_restart = 0
        restart_budget = _luby(restart_index) * 100
        while True:
            conflict = self._propagate()
            if conflict is not None:
                self.conflicts += 1
                if self.decision_level == 0:
                    return False
                if self.conflicts > self.max_conflicts:
                    return None
                learnt, back_level = self._analyze(conflict)
                self._backtrack(back_level)
                ci = len(self.clauses)
                self.clauses.append(learnt)
                self.learnt_flags.append(True)
                self.clause_activity.append(0.0)
                self._watch(ci)
                self.learned += 1
                if not self._enqueue(learnt[0], ci):
                    return False
                self.var_inc /= 0.95
                self.clause_inc /= 0.999
                if self.conflicts - conflicts_at_restart \
                        >= restart_budget:
                    self._backtrack(0)
                    self.restarts += 1
                    restart_index += 1
                    conflicts_at_restart = self.conflicts
                    restart_budget = _luby(restart_index) * 100
                    self._reduce_db()
            else:
                if len(self.trail) >= self.n_vars:
                    return True
                var = self._pick_var()
                if var is None:
                    return True
                self.decisions += 1
                self.trail_lim.append(len(self.trail))
                lit = var if self.polarity[var] else -var
                self._enqueue(lit)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def opt_int(opts, key, default, lo, hi):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"satsolve: {key} عدد صحیح است")
        v = float(arr.ravel()[0])
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"satsolve: {key} عدد صحیح میان {lo} و {hi} است")
        return int(v)

    def literal_row(values):
        clause = []
        seen = set()
        for v in values:
            if v == 0:
                continue
            if v != int(v) or abs(v) > 100000:
                raise EvalError(
                    "satsolve: هر لفظ عدد صحیح ناصفر است "
                    "(منفی یعنی نقیض متغیر)")
            lit = int(v)
            if -lit in seen:
                return None        # tautology: always true
            if lit not in seen:
                seen.add(lit)
                clause.append(lit)
        return clause

    def satsolve(it, a):
        if len(a) < 1:
            raise EvalError(
                "satsolve یک ورودی می‌خواهد: [sat, info] = "
                "satsolve(clauses, 'MaxConflicts', n)")
        raw_clauses = []
        if isinstance(a[0], CellArray):
            for row in a[0].data:
                for cell in row:
                    if H["text_of"](cell) is not None:
                        raise EvalError(
                            "satsolve: هر بند بردار لفظ‌هاست")
                    arr = H["as_array"](cell)
                    if np.iscomplexobj(arr):
                        raise EvalError(
                            "satsolve: لفظ‌ها مختلط نیستند")
                    raw_clauses.append(
                        [float(v) for v in
                         np.asarray(arr, dtype=float).ravel()])
        else:
            if H["text_of"](a[0]) is not None:
                raise EvalError(
                    "satsolve: clauses ماتریس لفظ‌ها یا آرایهٔ "
                    "سلولی بردارهای لفظ است")
            arr = H["as_array"](a[0])
            if np.iscomplexobj(arr):
                raise EvalError("satsolve: لفظ‌ها مختلط نیستند")
            arr = np.asarray(arr, dtype=float)
            if arr.ndim != 2:
                raise EvalError(
                    "satsolve: clauses ماتریس است (هر سطر یک بند)")
            raw_clauses = [[float(v) for v in row]
                           for row in arr]
        if len(raw_clauses) > 1000000:
            raise EvalError("satsolve: بندها بیش از اندازه‌اند")
        opts = H["name_value"](
            "satsolve", list(a[1:]),
            ["MaxConflicts", "NVars"]) if len(a) > 1 else {}
        max_conflicts = opt_int(
            opts, "MaxConflicts", 100000, 1, 100000000)
        clauses = []
        has_empty = False
        max_var = 0
        for values in raw_clauses:
            if len(values) > 100000:
                raise EvalError("satsolve: بندی بیش از اندازه دراز است")
            clause = literal_row(values)
            if clause is None:
                continue
            if not clause:
                has_empty = True
                continue
            max_var = max(max_var,
                          max(abs(l) for l in clause))
            clauses.append(clause)
        n_vars = opt_int(opts, "NVars", max_var, 0, 100000)
        if n_vars < max_var:
            raise EvalError(
                "satsolve: NVars از بزرگ‌ترین متغیر بندها "
                "کوچک‌تر نیست")

        solver = _CDCL(clauses, n_vars, max_conflicts)
        result = False if has_empty else solver.solve()
        if result is None:
            raise EvalError(
                "satsolve: سقف تعارض MaxConflicts تمام شد و "
                "حکم معلوم نیست؛ سقف را بالا ببر")
        assignment = np.zeros((1, 0))
        if result:
            signed = [v if solver.assign[v] > 0 else -v
                      for v in range(1, n_vars + 1)]
            truth = {abs(l): l > 0 for l in signed}
            for clause in clauses:
                if not any(truth[abs(l)] == (l > 0)
                           for l in clause):
                    raise EvalError(
                        "satsolve: خطای داخلی؛ انتساب بند را "
                        "ارضا نمی‌کند")
            assignment = np.array([signed], dtype=float)
        fields = ["sat", "assignment", "nVars", "nClauses",
                  "conflicts", "decisions", "propagations",
                  "learnedClauses", "restarts"]
        row = {
            "sat": num(1 if result else 0),
            "assignment": assignment,
            "nVars": num(n_vars),
            "nClauses": num(len(raw_clauses)),
            "conflicts": num(solver.conflicts),
            "decisions": num(solver.decisions),
            "propagations": num(solver.propagations),
            "learnedClauses": num(solver.learned),
            "restarts": num(solver.restarts),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [H["logical_scalar"](result), info])

    help_text = (
        "[sat, info] = satsolve(clauses, 'MaxConflicts', n, "
        "'NVars', v)\n"
        "حل‌کنندهٔ SAT با CDCL کامل برای فرمول CNF: هر سطر ماتریس "
        "clauses یک بند از لفظ‌های علامت‌دار است (صفر جای خالی سطر "
        "کوتاه را پر می‌کند و لفظ منفی نقیض متغیر است) یا clauses "
        "آرایهٔ سلولی بردارهای لفظ است. حل‌کننده لفظ‌های نگهبان، "
        "تحلیل تعارض 1UIP با یادگیری بند و پرش به عقب، فعالیت VSIDS "
        "با ذخیرهٔ قطبیت، ری‌استارت لوبی و هرس دوره‌ای بندهای "
        "آموخته دارد. در حالت ارضاپذیر info.assignment لفظ درست هر "
        "متغیر را دارد و پیش از بازگشت روی بندهای ورودی وارسی "
        "می‌شود؛ در حالت نارضاپذیر خالی است. تمام‌شدن سقف "
        "MaxConflicts خطاست نه حدس.\n"
        "مثال: [sat, info] = satsolve([1 2; -1 2; 1 -2])")
    return {"satsolve": (satsolve, help_text, (-1, 2),
                         "آزمون و راستی‌آزمایی")}
