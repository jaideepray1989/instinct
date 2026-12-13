"""Lock both continuations to the same first wave and select on validation only."""
import gzip
import json
import shutil

from design import HERE, OUT, PREVIOUS, SHARED, TASKS, WORK, allocation, read, sha, write
from benchmark.incremental.lock import select
from review import PREFIX, prefix, resolve, start_id

ARCHIVE = OUT/"validation.jsonl.gz"
LOCK = OUT/"selection.json"
PROGRAMS = HERE/"programs"


def locked_files():
    paths = [HERE/n for n in ("PLAN.md","TASK.md","BLIND.md","CONTINUE.md","PROMPT.txt",
                              "design.py","review.py","session.py","run.py","lock.py")]
    paths += [OUT/n for n in ("validation.jsonl.gz","assignment.json","decisions.json.gz",
                              "datasets.json","input_hashes.json","val_inputs.json","signals.json")]
    for n in allocation():
        paths.extend(PROGRAMS/n/p for p in ("wave1.py","wave2.py","plan1.json","plan2.json","notes.md"))
    checks = {str(p.relative_to(HERE)):sha(p) for p in paths}
    for n in ("design.py","engine.py","provision.py","lock.py","analyze.py","refit.py","matrix.py","packs.py"):
        checks["../incremental/"+n] = sha(SHARED/n)
    for n in ("inputs.py","evaluate.py","aggregate.py"):
        checks["../agent_reflect/"+n] = sha(PREVIOUS/n)
    for n in ("reflection.py","critique.py"):
        checks["../../modelgrove/"+n] = sha(HERE.parents[1]/"modelgrove"/n)
    return checks


def validate():
    obj = read(LOCK)
    if read(OUT/"assignment.json")!=allocation() or locked_files()!=obj["sha256"]:
        raise ValueError("Changed study or files")
    with gzip.open(ARCHIVE,"rt") as fp:
        rows = list(map(json.loads,fp))
    if select(rows)!=obj["winners"]:
        raise ValueError("Changed validation selection")
    observed = {}
    for r in rows:
        if r["trial"]<=3:
            key = (r["pair"],r["cell"],r["trial"])
            if observed.setdefault(key,r["ndcg"]) != r["ndcg"]:
                raise ValueError("Unmatched prefix")
    return obj["winners"]


def freeze():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    rows, reviews = [], {}
    for name, info in allocation().items():
        lab, dest = WORK/"labs"/name, PROGRAMS/name
        dest.mkdir(exist_ok=True,parents=True)
        origin = start_id(name)
        assert all(sha(lab/p)==sha(WORK/"labs"/origin/p) for p in PREFIX)
        assert sha(lab/"TASK.md")==sha(HERE/"TASK.md")
        first,scores = prefix(lab)
        second, review = read(lab/"scores2.json"),read(lab/"review2.json")
        assert sha(lab/"wave2.py")==second["program"] and sha(lab/"plan2.json")==review["plan"]
        brief,decisions = resolve(name,first,scores,read(OUT/"signals.json")[origin],read(lab/"plan2.json"))
        assert brief==(lab/"brief.md").read_text() and decisions==review["decisions"]
        reviews[name] = dict(brief=brief,decisions=decisions)
        for p in ("wave1.py","wave2.py","plan1.json","plan2.json","notes.md"):
            shutil.copyfile(lab/p,dest/p)
        for cell in TASKS:
            obs = second["scores"][cell]
            assert [r["trial"] for r in obs]==[0,4,5,6]
            assert [r["trial"] for r in scores[cell]]==[0,1,2,3]
            assert obs[0]["ndcg"]==scores[cell][0]["ndcg"]
            rows.extend(dict(lab=name,cell=cell,**info,**r) for r in scores[cell]+obs[1:])
    winners = select(rows)
    for path, objects in [(ARCHIVE,rows),(OUT/"decisions.json.gz",[reviews])]:
        with path.open("xb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as fp:
            for obj in objects:
                fp.write((json.dumps(obj,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n").encode())
    write(LOCK,dict(winners=winners,sha256=locked_files()))
    validate()
    print(len(rows),"records,",sum(r["ndcg"] is None for r in rows),"failed")


if __name__=="__main__":
    freeze()
