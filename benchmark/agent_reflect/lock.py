"""Freeze agent code, API decisions and pre-test winners. Validate with the shared keep rule."""
import gzip
import json
import shutil

from design import HERE, OUT, SHARED, TASKS, WAVES, WIDTH, WORK, allocation, read, sha, write
from benchmark.incremental.lock import select
from review import resolve

ARCHIVE = OUT/"validation.jsonl.gz"
LOCK = OUT/"selection.json"
PROGRAMS = HERE/"programs"


def locked_files():
    paths = [HERE/n for n in ("PLAN.md","TASK.md","PROMPT.txt","design.py","review.py",
                              "inputs.py","session.py","lock.py","evaluate.py")]
    paths += [OUT/n for n in ("validation.jsonl.gz","assignment.json","decisions.json.gz",
                             "datasets.json","input_hashes.json","val_inputs.json")]
    for name in allocation():
        paths.extend(PROGRAMS/name/n for n in ("wave1.py","wave2.py","plan1.json","plan2.json","notes.md"))
    checks = {str(p.relative_to(HERE)): sha(p) for p in paths}
    for n in ("design.py","engine.py","provision.py","lock.py","analyze.py","refit.py","matrix.py","packs.py"):
        checks["../incremental/"+n] = sha(SHARED/n)
    checks["../../modelgrove/reflection.py"] = sha(HERE.parents[1]/"modelgrove/reflection.py")
    return checks


def validate():
    obj = read(LOCK)
    if read(OUT/"assignment.json") != allocation() or locked_files()!=obj["sha256"]:
        raise ValueError("Changed study or files")
    with gzip.open(ARCHIVE,"rt") as f:
        if select(map(json.loads,f))!=obj["winners"]:
            raise ValueError("Changed validation selection")
    return obj["winners"]


def freeze():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    rows, reviews = [], {}
    for name, info in allocation().items():
        lab, dest = WORK/"labs"/name, PROGRAMS/name
        dest.mkdir(exist_ok=True,parents=True)
        assert sha(lab/"TASK.md")==sha(HERE/"TASK.md")
        shutil.copyfile(lab/"notes.md",dest/"notes.md")
        reviews[name] = []
        first = previous = None
        for wave in WAVES:
            program, plan = lab/f"wave{wave}.py", lab/f"plan{wave}.json"
            record, review = read(lab/f"scores{wave}.json"),read(lab/f"review{wave}.json")
            assert sha(program)==record["program"] and sha(plan)==review["plan"]
            brief, decisions = resolve(name,wave,read(plan),first,previous)
            assert brief==(lab/f"brief{wave}.md").read_text() and decisions==review["decisions"]
            reviews[name].append(dict(brief=brief,decisions=decisions))
            for p in (program,plan):
                shutil.copyfile(p,dest/p.name)
            for cell in TASKS:
                obs = record["scores"][cell]
                assert [r["trial"] for r in obs]==[0,*range((wave-1)*WIDTH+1,wave*WIDTH+1)]
                if wave==2:
                    assert obs[0]["ndcg"]==previous["scores"][cell][0]["ndcg"]
                    obs = obs[1:]
                rows.extend(dict(lab=name, cell=cell, **info, **r) for r in obs)
            first, previous = decisions, record
    winners = select(rows)
    for path, objects in [(ARCHIVE,rows),(OUT/"decisions.json.gz",[reviews])]:
        with path.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as fp:
            for obj in objects:
                fp.write((json.dumps(obj, separators=(",",":"),sort_keys=True,allow_nan=False)+"\n").encode())
    write(LOCK,dict(winners=winners,sha256=locked_files()))
    validate()
    print(len(rows), "records,", sum(r["ndcg"] is None for r in rows), "failed")


if __name__=="__main__":
    freeze()
