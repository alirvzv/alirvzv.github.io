"""Phase 755: Paxos consensus simulation (paxos).

Single-decree Paxos with real prepare/promise and accept/accepted
phases over n acceptors.  Ballot numbers are (round, proposer)
pairs, totally ordered.  Scenarios:
  'basic' - one proposer, its value is chosen.
  'duel'  - proposer 1 prepares ballot 1, proposer 2 prepares a
            higher ballot and gets its value accepted by a
            majority (chosen), proposer 1's accept at the stale
            ballot is rejected, and when proposer 1 retries with a
            higher ballot the promises reveal the already-accepted
            value, which Paxos forces it to re-propose: the chosen
            value can never change.
  'crash' - a minority of acceptors is down throughout; the
            remaining majority still chooses a value.
A value is chosen when a majority of acceptors have accepted it
at the same ballot; the trace records every phase outcome.
"""
from collections import Counter


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def values_of(v):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError("paxos: هر مقدار پیشنهادی رشته "
                                    "است")
                out.append(t)
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t]
        raise EvalError("paxos: مقادیر آرایهٔ سلولی رشته‌ها هستند: "
                        "{'A', 'B'}")

    def paxos(it, a):
        if len(a) not in (2, 3):
            raise EvalError("paxos شمار پذیرنده، مقادیر پیشنهادی و "
                            "سناریو می‌خواهد: out = paxos(5, "
                            "{'A', 'B'}, 'duel')")
        try:
            nv = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError("paxos: شمار پذیرنده عدد صحیح است") \
                from None
        if nv != int(nv) or not 1 <= nv <= 101:
            raise EvalError("paxos: شمار پذیرنده میان 1 و 101 است")
        n = int(nv)
        values = values_of(a[1])
        if not values:
            raise EvalError("paxos: دست‌کم یک مقدار پیشنهادی لازم "
                            "است")
        scenario = "basic" if len(values) == 1 else "duel"
        if len(a) == 3:
            t = H["text_of"](a[2])
            if t is None or t.strip().lower() not in (
                    "basic", "duel", "crash"):
                raise EvalError("paxos: سناریو یکی از 'basic' و "
                                "'duel' و 'crash' است")
            scenario = t.strip().lower()
        if scenario == "duel" and len(values) < 2:
            raise EvalError("paxos: سناریوی duel دو مقدار رقیب "
                            "می‌خواهد")
        if scenario == "crash" and n < 3:
            raise EvalError("paxos: سناریوی crash دست‌کم 3 پذیرنده "
                            "می‌خواهد")

        majority = n // 2 + 1
        # Acceptor state: promised ballot, accepted (ballot, value).
        promised = [None] * n
        accepted = [None] * n
        alive = [True] * n
        if scenario == "crash":
            for i in range(n - majority):
                alive[i] = False
        trace = []
        chosen = None
        chosen_ballot = None

        def ballot_key(b):
            return b  # (round, proposer) tuples compare naturally

        def prepare(proposer, rnd):
            ballot = (rnd, proposer)
            promises = []
            for i in range(n):
                if not alive[i]:
                    continue
                if promised[i] is None or \
                        ballot_key(ballot) > ballot_key(promised[i]):
                    promised[i] = ballot
                    promises.append((i, accepted[i]))
            trace.append(
                f"prepare p{proposer} ballot {rnd}.{proposer}: "
                f"{len(promises)} promises")
            return ballot, promises

        def accept(proposer, ballot, value):
            nonlocal chosen, chosen_ballot
            acks = 0
            for i in range(n):
                if not alive[i]:
                    continue
                if promised[i] is not None and \
                        ballot_key(ballot) >= ballot_key(promised[i]):
                    promised[i] = ballot
                    accepted[i] = (ballot, value)
                    acks += 1
            trace.append(
                f"accept p{proposer} ballot "
                f"{ballot[0]}.{ballot[1]} value {value}: "
                f"{acks} accepted")
            if acks >= majority and chosen is None:
                chosen = value
                chosen_ballot = ballot
                trace.append(f"chosen {value} at ballot "
                             f"{ballot[0]}.{ballot[1]}")
            return acks

        def propose(proposer, rnd, own_value):
            ballot, promises = prepare(proposer, rnd)
            if len(promises) < majority:
                trace.append(f"p{proposer} ballot {rnd}.{proposer} "
                             "failed: no majority of promises")
                return False, own_value
            # Paxos rule: re-propose the value of the highest
            # accepted ballot reported in the promises, if any.
            reported = [acc for _, acc in promises if acc]
            value = own_value
            if reported:
                value = max(reported, key=lambda acc: acc[0])[1]
                if value != own_value:
                    trace.append(
                        f"p{proposer} forced to re-propose {value}")
            acks = accept(proposer, ballot, value)
            return acks >= majority, value

        if scenario == "basic":
            propose(1, 1, values[0])
        elif scenario == "crash":
            propose(1, 1, values[0])
        else:  # duel, interleaved by hand
            b1, prom1 = prepare(1, 1)
            if len(prom1) < majority:
                raise EvalError("paxos: آماده‌سازی نخست اکثریت نگرفت")
            # Proposer 2 slips in with a higher ballot and wins.
            ok2, _ = propose(2, 2, values[1])
            # Proposer 1's stale accept is now rejected everywhere
            # it matters: promises at ballot 2 block ballot 1.
            accept(1, b1, values[0])
            # Proposer 1 retries higher; promises reveal the chosen
            # value and force it to re-propose that value.
            propose(1, 3, values[0])

        counts = Counter(acc[1] for acc in accepted if acc)
        fields = ["chosen", "chosenBallotRound", "chosenBallotProposer",
                  "promisedRounds", "acceptedValues", "alive",
                  "majority", "scenario", "trace", "acceptCounts"]
        row = {
            "chosen": chosen if chosen is not None else "",
            "chosenBallotRound": num(chosen_ballot[0]
                                     if chosen_ballot else 0),
            "chosenBallotProposer": num(chosen_ballot[1]
                                        if chosen_ballot else 0),
            "promisedRounds": rowvec(
                [p[0] if p else 0 for p in promised]),
            "acceptedValues": CellArray(
                [[acc[1] if acc else "" for acc in accepted]]),
            "alive": np.array([alive], dtype=bool),
            "majority": num(majority),
            "scenario": scenario,
            "trace": CellArray([[t for t in trace]]),
            "acceptCounts": rowvec(
                [counts.get(v, 0) for v in values]),
        }
        return StructArray(fields, [[row]])

    return {"paxos": (
        paxos,
        "out = paxos(nAcceptors, values, scenario)\n"
        "اجماع Paxos تک‌فرمانی با فازهای واقعی prepare/promise و "
        "accept/accepted روی پذیرنده‌ها و شمارهٔ رأی مرتب (دور، "
        "پیشنهاددهنده). سناریوی 'duel' رقابت دو پیشنهاددهنده را "
        "درهم‌تنیده اجرا می‌کند: پذیرش با رأی کهنه رد می‌شود و "
        "پیشنهاددهندهٔ بازنده در تلاش دوباره، از روی وعده‌ها مقدار "
        "پذیرفته‌شده را می‌بیند و Paxos او را وادار می‌کند همان را "
        "دوباره پیشنهاد دهد، پس مقدار برگزیده هرگز عوض نمی‌شود؛ "
        "'crash' با اقلیت خاموش و اکثریت زنده هنوز مقدار برمی‌گزیند. "
        "خروجی مقدار برگزیده، رأی آن، حالت هر پذیرنده و ردّ کامل "
        "فازها را دارد.\n"
        "مثال: out = paxos(5, {'A', 'B'}, 'duel');",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
