"""Run independent searches first. Fork the frozen files into matched continuations."""
import shutil
import sys
from pathlib import Path

from design import HERE, OUT, WORK, allocation, read, sha, starts, write
from modelgrove.memory.records import text


def prepare(name, brief):
    lab = WORK/"labs"/name
    lab.mkdir(parents=True)
    shutil.copy(HERE/"TASK.md",lab/"TASK.md")
    (lab/"brief.md").write_text(brief)
    runner = lab/"run"
    runner.write_text("#!/bin/bash\nexport OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0\n"
                      f'exec "{sys.executable}" "{HERE}/session.py" score\n')
    runner.chmod(0o755)
    return lab


def setup():
    write(OUT/"assignment.json",allocation())
    for name in starts():
        prepare(name, (HERE/"BLIND.md").read_text())


def blind(plan):
    if not isinstance(plan,list) or len(plan)!=3 or not all(map(text,plan)) or len(set(plan))!=3:
        raise ValueError("Give three distinct hypotheses in a JSON list")


def score():
    lab = Path.cwd()
    name = lab.name
    assert lab==WORK/"labs"/name
    import engine
    engine.torch.set_num_threads(1)
    engine.torch.set_num_interop_threads(1)
    if name in starts():
        blind(read(lab/"plan1.json"))
        engine.allocation = starts
        engine.stage(lab,1)
        write(lab/"review1.json",dict(plan=sha(lab/"plan1.json")))
    else:
        from review import submit
        submit(lab, engine)


if __name__=="__main__":
    if sys.argv[1]=="setup":
        setup()
    elif sys.argv[1]=="score":
        score()
    elif sys.argv[1]=="fork":
        from review import fork
        fork(prepare)
    else:
        raise ValueError(sys.argv[1])
