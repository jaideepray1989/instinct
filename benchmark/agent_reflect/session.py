"""Prepare lab directories or score an immutable submission."""
import shutil
import sys
from pathlib import Path

from design import HERE, OUT, WORK, allocation, read, sha, write
from review import packets, render, resolve


def setup():
    write(OUT/"assignment.json",allocation())
    for name, info in allocation().items():
        lab = WORK/"labs"/name
        lab.mkdir(parents=True)
        shutil.copy(HERE/"TASK.md",lab/"TASK.md")
        initial = packets(name,1) if info["arm"]=="reflect" else {}
        (lab/"brief1.md").write_text(render(initial))
        runner = lab/"run"
        runner.write_text("#!/bin/bash\nexport OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0\n"
                          f'exec "{sys.executable}" "{HERE}/session.py" "$@"\n')
        runner.chmod(0o755)


def score(wave):
    lab = Path.cwd()
    name = lab.name
    assert lab == WORK/"labs"/name and wave in (1,2)
    record = first = None
    if wave==2:
        record, first = read(lab/"scores1.json"), read(lab/"review1.json")
        if sha(lab/"plan1.json")!=first["plan"] or sha(lab/"wave1.py")!=record["program"]:
            raise ValueError("Modified first submission")
        first = first["decisions"]
    plan = lab/f"plan{wave}.json"
    brief, decisions = resolve(name,wave,read(plan),first,record)
    assert (lab/f"brief{wave}.md").read_text()==brief
    import engine
    engine.torch.set_num_threads(1)
    engine.torch.set_num_interop_threads(1)
    engine.stage(lab,wave)
    write(lab/f"review{wave}.json",dict(plan=sha(plan),decisions=decisions))
    if wave==1:
        data = packets(name,2,decisions,read(lab/"scores1.json")) if allocation()[name]["arm"]=="reflect" else {}
        (lab/"brief2.md").write_text(render(data))


if __name__=="__main__":
    if sys.argv[1]=="setup":
        setup()
    else:
        score(int(sys.argv[1]))
