"""Phase 754: Raft consensus simulation (raft).

A tick-driven cluster of n servers runs the real protocol:
randomised election timeouts (seeded, deterministic), RequestVote
with the log up-to-date restriction, AppendEntries replication
with prev-log consistency checks and conflict truncation, and
commit advancement only by majority counting of current-term
entries.  Scenarios: 'basic' (elect, replicate, commit),
'leader-crash' (leader dies after committing some entries; a new
leader in a higher term finishes the log) and 'partition'
(a minority partition containing the old leader cannot commit;
the majority side elects and commits, and on healing the stale
leader steps down and its uncommitted entries are overwritten).
"""
import random


class _Node:
    __slots__ = ("id", "term", "voted_for", "log", "commit", "role",
                 "timeout", "alive", "votes")

    def __init__(self, i, rng):
        self.id = i
        self.term = 0
        self.voted_for = None
        self.log = []          # list of (term, value)
        self.commit = 0        # number of committed entries
        self.role = "follower"
        self.timeout = rng.randint(10, 20)
        self.alive = True
        self.votes = set()


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def int_arg(v, what, lo, hi):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"raft: {what} عدد صحیح است") from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(f"raft: {what} میان {lo} و {hi} است")
        return int(x)

    def raft(it, a):
        if len(a) not in (1, 2, 3, 4):
            raise EvalError("raft شمار گره، شمار مدخل، بذر و سناریو "
                            "می‌خواهد: out = raft(5, 6, 1, "
                            "'leader-crash')")
        n = int_arg(a[0], "شمار گره", 1, 51)
        if n % 2 == 0:
            raise EvalError("raft: شمار گره فرد است تا اکثریت روشن "
                            "باشد")
        entries = int_arg(a[1], "شمار مدخل", 0, 1000) \
            if len(a) >= 2 else 5
        seed = int_arg(a[2], "بذر", 0, 2 ** 31) if len(a) >= 3 else 1
        scenario = "basic"
        if len(a) == 4:
            t = H["text_of"](a[3])
            if t is None or t.strip().lower() not in (
                    "basic", "leader-crash", "partition"):
                raise EvalError("raft: سناریو یکی از 'basic' و "
                                "'leader-crash' و 'partition' است")
            scenario = t.strip().lower()
        if scenario != "basic" and n < 3:
            raise EvalError("raft: سناریوی خرابی و پارتیشن دست‌کم "
                            "3 گره می‌خواهد")

        rng = random.Random(seed)
        nodes = [_Node(i, rng) for i in range(n)]
        majority = n // 2 + 1
        # partition: set of node ids cut off from the rest, or None
        cut = None
        leaders_by_term = {}
        elections = 0
        next_value = 1
        crashed_leader = 0
        phase = 0   # scenario phase machine
        ticks = 0

        def reachable(src, dst):
            if cut is None:
                return True
            return (src in cut) == (dst in cut)

        def log_up_to_date(cand, voter):
            ct = cand.log[-1][0] if cand.log else 0
            vt = voter.log[-1][0] if voter.log else 0
            return ct > vt or (ct == vt
                               and len(cand.log) >= len(voter.log))

        def become_leader(node):
            node.role = "leader"
            leaders_by_term[node.term] = node.id
            # Leader appends a no-op in its term (value 0) so prior
            # entries can commit by counting, per the paper.
            node.log.append((node.term, 0))

        def replicate(leader):
            match = {leader.id: len(leader.log)}
            for peer in nodes:
                if peer.id == leader.id or not peer.alive \
                        or not reachable(leader.id, peer.id):
                    continue
                if leader.term < peer.term:
                    # AppendEntries from a stale leader is rejected;
                    # it steps down on seeing the higher term.
                    leader.term = peer.term
                    leader.role = "follower"
                    leader.voted_for = None
                    return
                if peer.term < leader.term:
                    peer.term = leader.term
                    peer.role = "follower"
                    peer.voted_for = None
                # prev-log consistency: find longest common prefix
                common = 0
                while common < min(len(leader.log), len(peer.log)) \
                        and leader.log[common] == peer.log[common]:
                    common += 1
                peer.log = peer.log[:common] \
                    + leader.log[common:]
                peer.commit = max(peer.commit,
                                  min(leader.commit, len(peer.log)))
                peer.timeout = rng.randint(10, 20)
                match[peer.id] = len(peer.log)
            # Advance commit by majority counting, current term only.
            for idx in range(len(leader.log), leader.commit, -1):
                if leader.log[idx - 1][0] != leader.term:
                    continue
                have = sum(1 for m in match.values() if m >= idx)
                if have >= majority:
                    leader.commit = idx
                    break

        while ticks < 100000:
            ticks += 1
            leaders = [nd for nd in nodes
                       if nd.alive and nd.role == "leader"]
            for leader in leaders:
                replicate(leader)
            if scenario == "partition" and phase == 1:
                # Old leader in the minority keeps accepting writes
                # it can never commit (values offset by 1000).
                for leader in leaders:
                    if leader.id in cut and \
                            not any(v >= 1000
                                    for _, v in leader.log):
                        leader.log.append((leader.term, 1000))
                        replicate(leader)

            # Scenario phase transitions.
            committed_values = set()
            for nd in nodes:
                for term_v in nd.log[:nd.commit]:
                    if term_v[1] > 0:
                        committed_values.add(term_v[1])
            if scenario == "basic":
                if len(committed_values) >= entries and leaders:
                    # one last replication so followers learn commit
                    for leader in leaders:
                        replicate(leader)
                    break
            elif scenario == "leader-crash":
                if phase == 0 and leaders and \
                        len(committed_values) >= max(1, entries // 2):
                    victim = leaders[0]
                    victim.alive = False
                    victim.role = "crashed"
                    crashed_leader = victim.id + 1
                    phase = 1
                elif phase == 1 and \
                        len(committed_values) >= entries and leaders:
                    for leader in leaders:
                        replicate(leader)
                    break
            elif scenario == "partition":
                if phase == 0 and leaders and \
                        len(committed_values) >= max(1, entries // 2):
                    leader = leaders[0]
                    minority = {leader.id}
                    for nd in nodes:
                        if len(minority) < n // 2 and \
                                nd.id != leader.id:
                            minority.add(nd.id)
                    cut = minority
                    phase = 1
                elif phase == 1 and leaders and any(
                        ld.id not in cut for ld in leaders) and \
                        len(committed_values) >= entries:
                    cut = None
                    phase = 2
                elif phase == 2 and leaders:
                    for leader in leaders:
                        replicate(leader)
                    # healed when every alive log equals the leader's
                    lead = max(leaders, key=lambda x: x.term)
                    if all(nd.log == lead.log for nd in nodes
                           if nd.alive):
                        for leader in leaders:
                            replicate(leader)
                        break

            # Client appends go to a leader on the majority side,
            # after scenario transitions, so a crashing or cut-off
            # leader never holds the only copy of a client entry.
            leaders = [nd for nd in nodes
                       if nd.alive and nd.role == "leader"]
            main_leader = None
            for leader in leaders:
                if cut is None or leader.id not in cut:
                    if main_leader is None or \
                            leader.term > main_leader.term:
                        main_leader = leader
            if main_leader is not None and next_value <= entries:
                main_leader.log.append(
                    (main_leader.term, next_value))
                next_value += 1

            # Election timers.
            for nd in nodes:
                if not nd.alive or nd.role == "leader":
                    continue
                nd.timeout -= 1
                if nd.timeout <= 0:
                    nd.term += 1
                    nd.role = "candidate"
                    nd.voted_for = nd.id
                    nd.votes = {nd.id}
                    nd.timeout = rng.randint(10, 20)
                    elections += 1
                    for peer in nodes:
                        if peer.id == nd.id or not peer.alive \
                                or not reachable(nd.id, peer.id):
                            continue
                        if nd.term > peer.term:
                            peer.term = nd.term
                            peer.role = "follower"
                            peer.voted_for = None
                        if nd.term == peer.term and \
                                peer.voted_for in (None, nd.id) and \
                                log_up_to_date(nd, peer):
                            peer.voted_for = nd.id
                            peer.timeout = rng.randint(10, 20)
                            nd.votes.add(peer.id)
                    if len(nd.votes) >= majority:
                        become_leader(nd)
                    else:
                        nd.role = "follower"
        else:
            raise EvalError("raft: شبیه‌سازی در سقف تیک همگرا نشد")

        final_leaders = [nd for nd in nodes
                         if nd.alive and nd.role == "leader"]
        lead = max(final_leaders, key=lambda x: x.term) \
            if final_leaders else None
        committed = sorted({v for nd in nodes
                            for _, v in nd.log[:nd.commit] if v > 0})
        max_len = max((len(nd.log) for nd in nodes), default=0)
        log_matrix = np.zeros((n, max_len))
        for nd in nodes:
            for j, (_, v) in enumerate(nd.log):
                log_matrix[nd.id, j] = v
        fields = ["leader", "term", "committedValues", "commitIndex",
                  "logValues", "logLengths", "terms", "alive",
                  "elections", "ticks", "scenario", "crashedLeader",
                  "leadersPerTerm", "majority"]
        row = {
            "leader": num(lead.id + 1 if lead else 0),
            "term": num(lead.term if lead else 0),
            "committedValues": rowvec(committed),
            "commitIndex": num(lead.commit if lead else 0),
            "logValues": log_matrix,
            "logLengths": rowvec([len(nd.log) for nd in nodes]),
            "terms": rowvec([nd.term for nd in nodes]),
            "alive": np.array([[nd.alive for nd in nodes]],
                              dtype=bool),
            "elections": num(elections),
            "ticks": num(ticks),
            "scenario": scenario,
            "crashedLeader": num(crashed_leader),
            "leadersPerTerm": rowvec(
                [leaders_by_term[t] + 1
                 for t in sorted(leaders_by_term)]),
            "majority": num(majority),
        }
        return StructArray(fields, [[row]])

    return {"raft": (
        raft,
        "out = raft(nNodes, nEntries, seed, scenario)\n"
        "شبیه‌سازی اجماع Raft با پروتکل واقعی: مهلت انتخاب تصادفی "
        "(با بذر قطعی)، RequestVote با قید به‌روز بودن لاگ، "
        "AppendEntries با وارسی سازگاری مدخل پیشین و بریدن تعارض، و "
        "پیشروی commit فقط با شمارش اکثریت روی مدخل‌های دورهٔ جاری. "
        "سناریوها: 'basic' انتخاب و تکثیر و commit، 'leader-crash' "
        "مرگ رهبر پس از commit بخشی از مدخل‌ها و تمام‌کردن لاگ به "
        "دست رهبر تازه در دورهٔ بالاتر، و 'partition' ناتوانی اقلیتِ "
        "دارای رهبر کهنه از commit و بازنویسی مدخل‌های بی‌commit آن "
        "پس از ترمیم پارتیشن. خروجی رهبر، دوره، مقادیر commitشده، "
        "ماتریس لاگ هر گره و شمار انتخاب‌ها را دارد.\n"
        "مثال: out = raft(5, 6, 1, 'leader-crash');",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
