"""Reconstruct validation-only critiques and bind optional choices to the visible brief."""
import shutil

from design import (CHANNELS, DOMAINS, FAMILIES, HERE, OUT, TASKS, WORK, allocation,
                    read, sha, starts, write)
from benchmark.incremental.provision import QUERY
from modelgrove import ExperimentMemory, Trial, reflect
from modelgrove.memory.records import text

ACTIONS = {
    "patio/description": {"add": "desc"},
    "patio/leaf": {"add": "category"},
    "patio/brand": {"add": "brand"},
    "patio/intervals": {"add": "decay", "requires": ["title"]},
    "patio/same_day": {"add": "same_day"},
    "patio/graph": {"add": "graph"},
    "patio/reverse": {"add": "reverse", "requires": ["forward"]},
    "patio/no_pop": {"drop": "pop"},
    "patio/no_title": {"drop": "title"},
}
PREFIX = ("wave1.py","plan1.json","scores1.json","review1.json")


def scope(domain):
    counts = read(OUT/"input_hashes.json")[domain]
    coverage = {"desc":counts["descriptions"], "brand":counts["brands"], "category":counts["paths"]}
    available = [k for k in CHANNELS if k not in ("desc_c","title_c")
                 and 2*coverage.get(k,counts["items"]) >= counts["items"]]
    return dict(available=available,actions=ACTIONS)


def probe(folder, seed, wave):
    """Zero paired raw/centered channels together and update the starter consistently."""
    import engine
    torch = engine.torch
    fn = engine.load(folder/f"wave{wave}.py")
    topics = [k for k in CHANNELS if k not in ("desc_c","title_c")] + ["neural"]
    effects = {}
    with torch.inference_mode():
        for d in DOMAINS:
            get, common, _, _ = engine.arrays("val",d)
            for f in FAMILIES:
                x = {k:v[:32] for k,v in common.items()}
                x["base"] = get(f"{seed}-{f}")[:32]
                x["neural"] = x["base"]-2*x["forward"]-5*x["title"]-.3*x["pop"]
                terms = dict(neural=1,forward=2,title=5,pop=.3)
                rows = []
                for t in range(3*wave-2,3*wave+1):
                    score = fn(t,d,f,dict(x))
                    active = []
                    for k in topics:
                        altered = dict(x)
                        altered[k] = torch.zeros_like(x[k])
                        if k+"_c" in x:
                            altered[k+"_c"] = altered[k]
                        if k in terms:
                            altered["base"] = x["base"] - terms[k]*x[k]
                        if (fn(t,d,f,altered)-score).abs().max().item()>1e-4:
                            active.append(k)
                    rows.append(active)
                effects[d+"/"+f] = rows
    return effects


def packets(name, plan, scores, effects, decisions=None):
    if allocation()[name]["arm"]=="no_kb":
        return {}
    with ExperimentMemory() as db:
        db.seed("pilot")
        db.seed("patio")
        assert db.snapshot()==270
        assert not any({t.dataset,*t.exposure}.intersection(DOMAINS) for t in db.records())
        for cell in TASKS:
            d,f = cell.split("/")
            for row in scores[cell]:
                t = row["trial"]
                signals = effects[cell][t-1] if t else ["forward","title","pop","neural"]
                db.add(Trial(id=cell+"/"+str(t),run=cell,step=t+1,model=f,dataset=d,
                             split_id=d+"/validation",seed=allocation()[name]["seed"],
                             hypothesis=plan[t-1] if t else "starter",score=row["ndcg"],
                             conditions={"epochs":5},patterns=["independent"] if t else [],
                             config={"edit":str(t) if t else "mixed","signals":signals},
                             baseline=cell+"/0" if t else None))
        result = {}
        for cell in TASKS:
            d,f = cell.split("/")
            result[cell] = reflect(QUERY,mode="critique",scope=scope(d),memory=db,run=cell,
                                   dataset=d,model=f,k=2,baseline={"edit":"mixed"},
                                   conditions={"epochs":5},context="Fixed reranking, TASK.md",
                                   decision=decisions[cell] if decisions else None)
        return result


def render(data):
    lines = [(HERE/"CONTINUE.md").read_text()]
    if data:
        lines += ["Optional evidence from Amazon Patio. Compare to your local winner. "
                  "All gains are absolute validation NDCG@10 against the five-epoch mixed starter "
                  "on another dataset. They cannot estimate lift over your current winner. "
                  "A warning motivates a diagnostic only. Avoid copying coefficients. "
                  "A signal in a winning bundle can help locally even when it hurt on Patio. "
                  "Only IDs listed for that task can be cited."]
    for cell,p in data.items():
        lines.append("\n"+cell+" | local winner "+p["progress"]["incumbent"].split("/")[-1])
        for kind,label in [("candidates","Untested option"),("counterevidence","Warning")]:
            for c in p[kind]:
                lines.append(" ".join([label,c["id"],str(c["action"]),c["idea"],c["guidance"],c["check"]]))
                for r in c["prior"]:
                    lines.append(f'{r["dataset"]} {r["mean_gain"]:+.6f} {r["outcomes"]}')
        if not p["candidates"] and not p["counterevidence"]:
            lines.append("No applicable evidence.")
    return "\n".join(lines)+"\n"


def resolve(name, first, scores, effects, plan):
    if not isinstance(plan,dict) or set(plan)-set(TASKS)-{"*"}:
        raise ValueError("Use task IDs or *")
    data = packets(name,first,scores,effects)
    choices, focus = {}, {}
    for cell in TASKS:
        item = plan.get(cell,plan.get("*"))
        if (not isinstance(item,dict) or set(item)!={"trial","choice","why","check"}
                or not text(item["why"]) or not text(item["check"])):
            raise ValueError("Expected trial, choice, why and check in "+cell)
        t, key = item["trial"],item["choice"]
        if key is None:
            if t is not None:
                raise ValueError("Use null trial when choice is null")
            kind = "independent"
        else:
            if not data or type(t)!=int or t not in (4,5,6):
                raise ValueError("Expected an optional evidence ID and trial 4, 5 or 6")
            kind = next((k for k in ("candidates","counterevidence")
                         if key in [x["id"] for x in data[cell][k]]),None)
            if not kind:
                raise ValueError("ID unavailable for "+cell)
        focus[cell] = dict(item,kind=kind)
        if data:
            # A warning citation is diagnostic. It never authorizes the original intervention.
            choices[cell] = dict(packet_id=data[cell]["packet_id"],why=item["why"],check=item["check"],
                                 choice=key if kind=="candidates" else None)
    if data:
        checked = packets(name,first,scores,effects,choices)
        for cell in TASKS:
            focus[cell]["decision"] = checked[cell]["decision"]
    return render(data),focus


def prefix(lab):
    from session import blind
    plan = read(lab/"plan1.json")
    blind(plan)
    record = read(lab/"scores1.json")
    assert sha(lab/"plan1.json")==read(lab/"review1.json")["plan"]
    assert sha(lab/"wave1.py")==record["program"]
    return plan,record["scores"]


def start_id(name):
    return "B%02d"%allocation()[name]["pair"]


def fork(prepare):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    active = {}
    for name,info in starts().items():
        source = WORK/"labs"/name
        assert sha(source/"brief.md")==sha(HERE/"BLIND.md")
        assert sha(source/"TASK.md")==sha(HERE/"TASK.md")
        prefix(source)
        active[name] = probe(source,info["seed"],1)
    write(OUT/"signals.json",active)
    for name in allocation():
        orig = start_id(name)
        source = WORK/"labs"/orig
        data = packets(name,*prefix(source),active[orig])
        lab = prepare(name,render(data))
        for p in PREFIX:
            shutil.copyfile(source/p,lab/p)


def submit(lab,engine):
    orig = start_id(lab.name)
    assert all(sha(lab/p)==sha(WORK/"labs"/orig/p) for p in PREFIX)
    plan = lab/"plan2.json"
    brief, decisions = resolve(lab.name,*prefix(lab),read(OUT/"signals.json")[orig],read(plan))
    assert brief==(lab/"brief.md").read_text()
    engine.stage(lab,2)
    write(lab/"review2.json",dict(plan=sha(plan),decisions=decisions))
