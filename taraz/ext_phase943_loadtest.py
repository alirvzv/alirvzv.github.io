"""Phase 943: load testing by discrete-event simulation
(loadtest).

loadtest(lambda, mu, c, ...) simulates a c-server FIFO queue
under load: arrivals at rate lambda ('poisson', 'constant' or
'bursty' batches), service at rate mu per server ('exp',
'constant' or 'lognormal' with 'ServiceCV'), optional finite
'Capacity' (maximum jobs in system; excess arrivals drop) and
'Warmup' arrivals excluded from metrics.  It reports throughput,
utilisation, mean and percentile waiting/response times, queue
peak, drop rate and a Little's-law check, and -- for the
M/M/c case -- the Erlang-C analytic mean wait beside the
simulated one, so the simulation is verified against theory.
ok is p95 response within 'SLO' when given, else stability
(lambda < c*mu).
"""
import heapq
import math


def _erlang_c(c, a):
    """Probability an arrival waits in M/M/c, offered load a."""
    # Erlang B by the stable recursion, then B -> C relation.
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    rho = a / c
    return b / (1 - rho * (1 - b))


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def opt_num(opts, key, default, lo, hi, integer=False):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"loadtest: {key} عدد است")
        v = float(arr.ravel()[0])
        if integer and v != int(v):
            raise EvalError(f"loadtest: {key} عدد صحیح است")
        if not lo <= v <= hi:
            raise EvalError(
                f"loadtest: {key} میان {lo} و {hi} است")
        return int(v) if integer else v

    def opt_text(opts, key, default, allowed):
        if key not in opts:
            return default
        text = H["text_of"](opts[key])
        if text is None or text.strip().lower() not in allowed:
            raise EvalError(
                f"loadtest: {key} یکی از "
                + " و ".join(f"'{a}'" for a in allowed) + " است")
        return text.strip().lower()

    def loadtest(it, a):
        if len(a) < 3:
            raise EvalError(
                "loadtest سه ورودی می‌خواهد: [ok, info] = "
                "loadtest(lambda, mu, c, 'N', n, 'Seed', s, "
                "'SLO', t)")
        rates = []
        for name, value in (("lambda", a[0]), ("mu", a[1])):
            arr = H["as_array"](value)
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError(
                    f"loadtest: {name} نرخ مثبت اسکالر است")
            v = float(arr.ravel()[0])
            if not np.isfinite(v) or v <= 0:
                raise EvalError(
                    f"loadtest: {name} نرخ مثبت اسکالر است")
            rates.append(v)
        lam, mu = rates
        arr = H["as_array"](a[2])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError("loadtest: c شمار سرورها است")
        c_val = float(arr.ravel()[0])
        if c_val != int(c_val) or not 1 <= c_val <= 10000:
            raise EvalError(
                "loadtest: c عدد صحیح میان 1 و 10000 است")
        servers = int(c_val)
        opts = H["name_value"](
            "loadtest", list(a[3:]),
            ["N", "Duration", "Seed", "SLO", "Capacity",
             "Arrival", "Service", "ServiceCV", "Batch",
             "Warmup"]) if len(a) > 3 else {}
        n = opt_num(opts, "N", 10000, 1, 500000, integer=True)
        duration = opt_num(opts, "Duration", 0, 0, 1e100)
        seed = opt_num(opts, "Seed", 1, 0, 2 ** 31 - 1,
                       integer=True)
        slo = opt_num(opts, "SLO", 0, 0, 1e100)
        capacity = opt_num(opts, "Capacity", math.inf, 1,
                           math.inf)
        arrival_kind = opt_text(
            opts, "Arrival", "poisson",
            ("poisson", "constant", "bursty"))
        service_kind = opt_text(
            opts, "Service", "exp",
            ("exp", "constant", "lognormal"))
        service_cv = opt_num(opts, "ServiceCV", 1, 0.01, 100)
        batch = opt_num(opts, "Batch", 5, 1, 10000)
        warmup = opt_num(opts, "Warmup", 0, 0, 499999,
                         integer=True)
        if warmup >= n and duration == 0:
            raise EvalError(
                "loadtest: Warmup از شمار ورودها کوچک‌تر است")

        rng = np.random.default_rng(seed)
        if arrival_kind == "constant":
            arrivals = np.arange(n) / lam
            if duration > 0:
                arrivals = arrivals[arrivals < duration]
        elif arrival_kind == "poisson":
            if duration > 0:
                chunks = []
                t = 0.0
                total = 0
                while total < 500000:
                    gaps = rng.exponential(1 / lam, 10000)
                    times = t + np.cumsum(gaps)
                    keep = times[times < duration]
                    chunks.append(keep)
                    total += len(keep)
                    if len(keep) < len(times):
                        break
                    t = float(times[-1])
                arrivals = np.concatenate(chunks) \
                    if chunks else np.zeros(0)
            else:
                arrivals = np.cumsum(
                    rng.exponential(1 / lam, n))
                arrivals -= arrivals[0]
        else:  # bursty: Poisson batches, mean batch size Batch
            times = []
            t = 0.0
            count = 0
            while count < n and (duration == 0 or t < duration):
                t += rng.exponential(batch / lam)
                if duration > 0 and t >= duration:
                    break
                size = 1 + rng.poisson(batch - 1)
                times.extend([t] * size)
                count += size
            arrivals = np.array(times[:n], dtype=float)
            if len(arrivals):
                arrivals -= arrivals[0]
        n_arrivals = len(arrivals)
        if n_arrivals == 0:
            raise EvalError(
                "loadtest: در Duration هیچ ورودی نیامد")
        if service_kind == "constant":
            services = np.full(n_arrivals, 1 / mu)
        elif service_kind == "exp":
            services = rng.exponential(1 / mu, n_arrivals)
        else:
            sigma2 = math.log(1 + service_cv ** 2)
            services = rng.lognormal(
                -math.log(mu) - sigma2 / 2, math.sqrt(sigma2),
                n_arrivals)

        server_free = [0.0] * servers
        heapq.heapify(server_free)
        completions = []
        waits = []
        responses = []
        queue_events = []
        accepted_service = 0.0
        all_resp_sum = 0.0
        n_dropped = 0
        for i in range(n_arrivals):
            t = float(arrivals[i])
            while completions and completions[0] <= t:
                heapq.heappop(completions)
            if len(completions) >= capacity:
                n_dropped += 1
                continue
            free = heapq.heappop(server_free)
            start = max(t, free)
            finish = start + float(services[i])
            heapq.heappush(server_free, finish)
            heapq.heappush(completions, finish)
            accepted_service += float(services[i])
            all_resp_sum += finish - t
            if start > t:
                queue_events.append((t, 1))
                queue_events.append((start, -1))
            if i >= warmup:
                waits.append(start - t)
                responses.append(finish - t)
        waits = np.array(waits)
        responses = np.array(responses)
        if responses.size == 0:
            raise EvalError(
                "loadtest: پس از Warmup ورودی پذیرفته‌ای نماند")
        span = float(max(server_free) - arrivals[0])
        if span <= 0:
            span = float(responses.max())
        queue_events.sort(key=lambda e: (e[0], e[1]))
        depth = max_queue = 0
        for _, delta in queue_events:
            depth += delta
            max_queue = max(max_queue, depth)
        rho = lam / (servers * mu)
        stable = rho < 1
        if arrival_kind == "poisson" and service_kind == "exp" \
                and stable:
            prob_wait_analytic = _erlang_c(servers, lam / mu)
            analytic_wait = prob_wait_analytic \
                / (servers * mu - lam)
            analytic_resp = analytic_wait + 1 / mu
        elif stable:
            prob_wait_analytic = float("nan")
            analytic_wait = float("nan")
            analytic_resp = float("nan")
        else:
            prob_wait_analytic = 1.0
            analytic_wait = math.inf
            analytic_resp = math.inf
        mean_resp = float(responses.mean())
        little_l = float(all_resp_sum / span)
        lambda_eff = (n_arrivals - n_dropped) / span
        p95 = float(np.percentile(responses, 95))
        ok = p95 <= slo if slo > 0 else stable
        fields = ["nArrivals", "nAccepted", "nDropped",
                  "dropRate", "throughput", "utilization",
                  "meanWait", "meanResp", "p50Resp", "p95Resp",
                  "p99Resp", "maxResp", "maxQueue", "probWait",
                  "analyticWait", "analyticResp",
                  "analyticProbWait", "rho", "stable",
                  "littleL", "littleResidual", "simTime"]
        row = {
            "nArrivals": num(n_arrivals),
            "nAccepted": num(n_arrivals - n_dropped),
            "nDropped": num(n_dropped),
            "dropRate": num(n_dropped / n_arrivals),
            "throughput": num(
                (n_arrivals - n_dropped) / span),
            "utilization": num(
                accepted_service / (servers * span)),
            "meanWait": num(float(waits.mean())),
            "meanResp": num(mean_resp),
            "p50Resp": num(float(np.percentile(responses, 50))),
            "p95Resp": num(p95),
            "p99Resp": num(float(np.percentile(responses, 99))),
            "maxResp": num(float(responses.max())),
            "maxQueue": num(max_queue),
            "probWait": num(float(np.mean(waits > 1e-12))),
            "analyticWait": num(analytic_wait),
            "analyticResp": num(analytic_resp),
            "analyticProbWait": num(prob_wait_analytic),
            "rho": num(rho),
            "stable": num(1 if stable else 0),
            "littleL": num(little_l),
            "littleResidual": num(abs(
                little_l - lambda_eff * all_resp_sum
                / max(1, n_arrivals - n_dropped))),
            "simTime": num(span),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    help_text = (
        "[ok, info] = loadtest(lambda, mu, c, 'N', n, 'Seed', s, "
        "'SLO', t, 'Capacity', k, 'Arrival', a, 'Service', v)\n"
        "آزمون بار با شبیه‌سازی رویداد گسستهٔ صف FIFO با c سرور: "
        "ورود با نرخ lambda ('poisson' یا 'constant' یا دسته‌های "
        "'bursty') و خدمت با نرخ mu هر سرور ('exp' یا 'constant' یا "
        "'lognormal' با ServiceCV)، ظرفیت متناهی اختیاری Capacity "
        "(بیشینهٔ کار در سامانه و ورود اضافی حذف می‌شود) و Warmup "
        "ورودی آغازین بیرون از سنجه‌ها. گذردهی، بهره‌برداری، میانگین "
        "و صدک‌های انتظار و پاسخ، اوج صف، نرخ حذف و وارسی قانون "
        "لیتل گزارش می‌شود و در حالت M/M/c میانگین انتظار تحلیلی "
        "ارلانگ C کنار مقدار شبیه‌سازی می‌نشیند تا شبیه‌سازی با "
        "نظریه سنجیده شود. ok با SLO یعنی صدک 95 پاسخ درون آن و "
        "بی آن یعنی پایداری lambda < c*mu.\n"
        "مثال: [ok, info] = loadtest(5, 10, 1, 'N', 20000, "
        "'Seed', 1, 'SLO', 1)")
    return {"loadtest": (loadtest, help_text, (-1, 2),
                         "آزمون و راستی‌آزمایی")}
