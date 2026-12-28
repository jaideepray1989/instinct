"""Single-field planning tools operating on public gateway state and a proposal."""


def _number(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError
    return value


def _ids(values, *, unique=True):
    if not isinstance(values, list):
        raise TypeError
    ids = [_number(value, 1) for value in values]
    if unique and len(set(ids)) != len(ids):
        raise ValueError
    return ids


def _bind(state, calls, first, field):
    fields = state["fields"]
    tags = [_number(fields[key][0], 1) for key in calls[0][1]]
    if not field:
        return sorted(tags)
    sizes = {_number(tag, 1): (size, align) for tag, size, align in fields.values()}
    offset = _number(state["header"])
    for tag in _ids(first):
        size, alignment = sizes[tag]
        offset += (-offset % _number(alignment, 1)) + _number(size)
    block = _number(state["block"], 1)
    return offset + (-offset % block)


def _route(state, calls, first, field):
    providers = state["providers"]
    exclude = providers[_number(first, 1) - 1][0] if field else None
    keys = len(calls[0][1])
    costs = {}
    for index, (zone, setup, rate, included, service, queue) in enumerate(providers, 1):
        if zone != exclude and _number(service) + _number(queue) <= _number(
            state["limit"]
        ):
            costs[index] = _number(setup) + max(0, keys - _number(included)) * _number(
                rate
            )
    return min(costs, key=costs.get)


def _batch(state, calls, first, field):
    ready = [_number(t) for t in state["ready"]]
    rates = [_number(r) for r in state["rate"]]
    overhead = _number(state["overhead"])
    if len(ready) != len(rates):
        raise ValueError
    if field:
        lanes = _ids(first, unique=False)
        for lane, (_, args) in zip(lanes, calls, strict=True):
            ready[lane - 1] += overhead + len(args) * rates[lane - 1]
        return max(ready[lane - 1] for lane in lanes)

    lanes = []
    for _, args in calls:
        finishes = [t + overhead + len(args) * r for t, r in zip(ready, rates)]
        lane = finishes.index(min(finishes))
        ready[lane] = finishes[lane]
        lanes.append(lane + 1)
    return lanes


def _gate(state, decision, first, field):
    rows = state["workspaces"]
    balances = [_number(q) - _number(r) for _, _, q, r in rows]
    for i, delta, status in state["ledger"]:
        if status == "posted":
            balances[_number(i, 1) - 1] += delta
    if field:
        return sum(balances[i - 1] for i in _ids(first))
    return [
        i
        for i, (scope, expiry, _, _) in enumerate(rows, 1)
        if scope in (state["need"], "*")
        and _number(expiry) > _number(state["now"])
        and balances[i - 1] > 0
    ]


def _dialogue(state, calls, first, field):
    key = "timeout" if field else "region"
    if field and (not isinstance(first, str) or not first):
        raise ValueError
    latest = -1
    value = state["defaults"][key]
    for revision, status, name, patch in state["patches"]:
        if name == key and status == "committed" and _number(revision) > latest:
            latest = revision
            value = state["defaults"][key] if patch is None else patch
    if not isinstance(value, str) or not value:
        raise ValueError
    if not field:
        return value
    for suffix, scale in (("ms", 1), ("s", 1000)):
        if value.endswith(suffix) and value.removesuffix(suffix).isdecimal():
            remaining = _number(state["deadline_ms"]) - _number(state["elapsed_ms"])
            return min(int(value.removesuffix(suffix)) * scale, remaining)
    raise ValueError


def _triage(state, decision, first, field):
    now = _number(state["now"])
    desks = state["desks"]

    def wait(index):
        _, opening, closing, queue = desks[index - 1]
        start = max(now, _number(opening)) + _number(queue)
        if start >= _number(closing):
            start = 1440 + opening + queue
        return start - now

    if field:
        return wait(_number(first, 1))
    choices = (i for i, desk in enumerate(desks, 1) if desk[0] in (decision, "*"))
    return min(choices, key=wait)


_TOOLS = {
    "bfcl-arguments": _bind,
    "bfcl-router": _route,
    "bfcl-parallel": _batch,
    "bfcl-relevance": _gate,
    "api-bank-dialogue": _dialogue,
    "when2call-clarify": _triage,
}


def _valid_decision(task, decision):
    if task == "bfcl-relevance":
        return decision in ("call", "decline")
    if task == "when2call-clarify":
        return decision in ("call", "ask", "decline")
    limit = 12 if task == "bfcl-parallel" else 1
    return (
        isinstance(decision, list)
        and 1 <= len(decision) <= limit
        and all(
            isinstance(call, list)
            and len(call) == 2
            and type(call[0]) is int
            and call[0] >= 1
            and (task != "bfcl-arguments" or call[0] == 1)
            and isinstance(call[1], dict)
            for call in decision
        )
    )


def assist(task: str, state: dict, decision, plan: list, field: int) -> list:
    """Return a copy with one component computed. Leave invalid proposals alone."""
    if not isinstance(plan, list):
        return plan
    result = plan.copy()
    if len(plan) != 2 or type(field) is not int or field not in (0, 1):
        return result
    try:
        tool = _TOOLS[task]
        if _valid_decision(task, decision):
            result[field] = tool(state, decision, plan[0], field)
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        # A model may propose an unknown argument, tag, provider or other ID.
        pass
    return result
