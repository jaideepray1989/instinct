"""Build the two views, bind the submitted choice to each task, and replay feedback."""
from design import DOMAINS, TASKS, allocation, read
from modelgrove import ExperimentMemory, Trial, reflect
from modelgrove.memory.records import text
from benchmark.incremental.provision import QUERY


def options(db, cell, wave):
    d, f = cell.split("/")
    return dict(question=QUERY, dataset=d, model=f, graph="all", memory=db, k=12,
                conditions={"epochs":5}, baseline={"edit":"mixed"},
                context="TASK.md. Frozen network and fixed features. Wave "+str(wave),
                run=cell if wave == 2 else None)


def local(db, name, cell, first, record):
    d, f = cell.split("/")
    base = cell+"/0"
    plan = first[cell]
    for row in record[cell]:
        t = row["trial"]
        linked = t == plan["trial"]
        ident = cell+"/"+str(t)
        db.add(Trial(id=ident, run=cell, step=t+1, dataset=d, split_id=d+"/validation",
                     model=f, seed=allocation()[name]["seed"], conditions={"epochs":5},
                     config={"edit":"mixed" if t==0 else str(t)}, baseline=base if t else None,
                     hypothesis=plan["why"] if linked else ("starter" if not t else "other proposal"),
                     score=row["ndcg"], status="failed" if row["error"] else "completed",
                     reason=row["error"], **((plan["trial_fields"] or {}) if linked else {})))


def packets(name, wave, first=None, record=None, choices=None):
    with ExperimentMemory() as db:
        db.seed("pilot")
        db.seed("patio")
        assert db.snapshot()==270
        assert not any({t.dataset,*t.exposure}.intersection(DOMAINS) for t in db.records())
        if wave==2:
            for cell in TASKS:
                local(db, name, cell, first, record["scores"])
        result = {}
        for cell in TASKS:
            kwargs = options(db,cell,wave)
            if choices is None:
                result[cell] = reflect(**kwargs)
            else:
                result[cell] = reflect(**kwargs,decision=choices[cell])["decision"]
        return result


def render(data):
    if not data:
        return ("Plan independently based on TASK.md and your own results so far. "
                "Use a short free-text choice describing the main idea or null to abstain.\n")
    lines = ["Use Reflect to choose the most applicable knowledge for your designated trial. "
             "Read the evidence critically. You choose, the runner binds the packet IDs. "
             "Use the exact candidate ID for choice or null to abstain if nothing fits. "
             "A hold requires an extra field retest describing the changed experiment. "
             "Blocked ideas cannot be chosen. Status applies per cell. Do not transfer coefficients blindly.",
             "External validation on matched five-epoch mixed references. Gains are absolute NDCG@10. "
             "These are hypotheses, not target results. Your scores are in scores1.json after wave 1."]
    entries = {}
    for cell, packet in data.items():
        for item in packet["candidates"]+packet["blocked"]:
            entries.setdefault(item["id"],{})[cell] = item
    for key, group in entries.items():
        item = next(iter(group.values()))
        lines += ["",key+" | "+item["idea"],item["guidance"]+" "+item["check"]]
        limits = list(dict.fromkeys(e["limit"] for e in item["evidence"]))
        if limits:
            lines.append("Limits: "+" ".join(limits))
        if item["prior"]:
            seen = set()
            for c in group.values():
                for r in c["prior"]:
                    label = r["dataset"]+"/"+r["trials"][0].split("/")[-2]
                    if label not in seen:
                        seen.add(label)
                        lines.append(f"{label} {r['mean_gain']:+.5f} {r['outcomes']}")
        states = {}
        for cell,c in group.items():
            states.setdefault(c["status"],[]).append(cell)
            for obs in c["local"]:
                lines.append("Local "+cell+" "+str(obs))
        for state,cells in states.items():
            lines.append(state+" = "+("all" if len(cells)==6 else ", ".join(cells)))
    return "\n".join(lines)+"\n"


def resolve(name, wave, plan, first=None, record=None):
    if not isinstance(plan,dict) or set(plan)-set(TASKS)-{"*"}:
        raise ValueError("Use task IDs or *")
    assisted = allocation()[name]["arm"]=="reflect"
    data = packets(name,wave,first,record) if assisted else {}
    choices, slots = {}, {}
    for cell in TASKS:
        item = dict(plan.get(cell,plan.get("*",{})))
        slots[cell] = item.pop("trial",None)
        if type(slots[cell])!=int or slots[cell] not in range(3*wave-2,3*wave+1):
            raise ValueError("Invalid trial number for "+cell)
        if assisted:
            choices[cell] = dict(item,packet_id=data[cell]["packet_id"])
        else:
            if (set(item)!={"choice","why","check"} or not text(item["why"]) or not text(item["check"])
                    or (item["choice"] is not None and not text(item["choice"]))):
                raise ValueError("Expected choice, why and check")
            choices[cell] = item
    if assisted:
        choices = packets(name,wave,first,record,choices)
    return render(data), {cell:dict(choice,trial=slots[cell]) for cell,choice in choices.items()}
