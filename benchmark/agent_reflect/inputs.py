"""Use the same raw files, frozen split hashes and model recipe for both arms."""
import sys
from design import DOMAINS, HERE, OUT, SHARED, WORK, read, write
import torch
import packs
import prepare

def pin(name, value):
    path = OUT/name
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Mismatch in {name}")
    else:
        write(path,value)


def prepare_splits():
    packs.check_files()
    prepare.WORK = packs.DATA
    encoder = prepare.Vectors(str(packs.DATA/"encoder"))
    original = read(HERE.parent/"results/datasets.json")
    datasets = {d:prepare.prepare(d,encoder) for d in DOMAINS}
    for d in DOMAINS:
        for field, val in datasets[d].items():
            if field != "train_hash" and original[d][field] != val:
                raise ValueError(f"Different split or counts for {d}/{field}")
    pin("datasets.json",datasets)


def features():
    packs.check_files()
    # Point the incremental loader at this run's feature hashes, leaving raw DATA fixed.
    packs.BENCH, packs.WORK = HERE, WORK
    original = read(SHARED/"results/input_hashes.json")
    current = {d:packs.prepare(d) for d in DOMAINS}
    for d in DOMAINS:
        for k in ("maker", "leaf", "tied"):
            if current[d]["digests"][k] != original[d]["digests"][k]:
                raise ValueError(f"Different side data {d}/{k}")
    pin("input_hashes.json",current)


def matrices(stage):
    import lock
    import matrix
    from design import SCREEN, REFIT
    packs.BENCH, packs.WORK = HERE, WORK
    if stage == "test":
        lock.validate()
    seeds = SCREEN if stage == "val" else REFIT
    pin(stage+"_inputs.json",{d:matrix.build(d,stage,seeds) for d in DOMAINS})


if __name__=="__main__":
    stage, = sys.argv[1:]
    WORK.mkdir(exist_ok=True)
    torch.set_num_threads(3 if stage in ("splits","features") else 1)
    torch.set_num_interop_threads(1)
    if stage=="splits":
        prepare_splits()
    elif stage=="features":
        features()
    elif stage in ("val","test"):
        matrices(stage)
    else:
        raise ValueError(stage)
