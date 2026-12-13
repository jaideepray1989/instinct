# Patio research index

These sources motivated the feature comparisons. Each paper card links to a section of the primary paper. Each implementation card links to a pinned GitHub revision and records whole-file and line-range SHA-256 values. [The manifest](sources.jsonl) stores the six reviews with 14 implementation spans. ModelGrove indexes the selected methods and their limits. No third-party source code or paper PDFs are redistributed.

| Data or decision | Paper | Implementation inspected | Limit of the local evidence |
|---|---|---|---|
| Product descriptions | [UniSRec, §2.2](https://arxiv.org/pdf/2206.05941#page=3) | [Text adaptor and ranking](https://github.com/RUCAIBox/UniSRec/blob/05aa5cba2809112c32808f70d16abc61c05c6538/unisrec.py#L28-L59) | Frozen MiniLM similarity tests text availability and alignment. It does not evaluate learned cross-domain transfer. |
| Category and brand channels | [DIF-SR, §4.2](https://arxiv.org/pdf/2204.11046#page=4) | [Attribute attention fusion](https://github.com/AIM-SE/DIF-SR/blob/b60005275579b050bcab6af2c3a2c10c015b5d8b/recbole/model/layers.py#L473-L517) | The Patio tests add matching scores after training. |
| Attribute supervision | [S3-Rec, §4.3](https://arxiv.org/pdf/2008.07873#page=4) | [Visible and masked losses](https://github.com/RUCAIBox/CIKM2020-S3Rec/blob/2a81540ae18615d88ef88227b0c066e5b74781e5/models.py#L101-L124) | The fixed matching tests leave the value of pretraining open. |
| Review intervals | [TiSASRec, §3.4](https://cseweb.ucsd.edu/~jmcauley/pdfs/wsdm20b.pdf#page=4) | [Time-aware attention](https://github.com/JiachengLi1995/TiSASRec/blob/0e831e161a89b3be6b0bd7164db30c85d6f91955/modules.py#L181-L193) | A 90-day half-life probes one recency rule. |
| Shared reviewers | [LightGCN, §3.2.3](https://arxiv.org/pdf/2002.02126#page=5) | [Graph normalization](https://github.com/gusye1234/LightGCN-PyTorch/blob/947ca2b3b1d2d3545b114145710cb06c4e57b3d2/code/dataloader.py#L340-L358) | A fixed two-hop score leaves learned graph propagation untested. |
| Co-occurrence, transition direction and recency | [Empirical Analysis of Session-Based Recommendation Algorithms, p. 5](https://arxiv.org/pdf/1910.12781#page=5) | [Item neighbors](https://github.com/rn5l/session-rec/blob/5dcd583cbd8d44703a5248b9a308945f24b91390/algorithms/knn/iknn.py#L65-L84) | Review dates lack transaction and session IDs. |

## Verify provenance

From the project root, `python -m modelgrove verify patio --source .` checks the local notes and probe code. To verify all external implementation spans against the original repositories, use the following commands in a fresh directory under the project. No external Python module is imported.

```bash
python - <<'PY'
import json, subprocess
from pathlib import Path
for line in Path("benchmark/patio/knowledge/sources.jsonl").read_text().splitlines():
    p = json.loads(line)
    target = Path(".grove/upstream") / p["id"]
    target.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{p['repo']}.git"
    subprocess.run(["git", "init", "-q", str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "fetch", "--depth=1", url, p["commit"]], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--detach", p["commit"]], check=True)
PY
python -m scripts.build_patio --upstream .grove/upstream
```

Rebuild the optional semantic cache with `python -m scripts.build_patio --encoder benchmark/.work/encoder` after preparing the model. The [20 authored queries](../../../modelgrove/assets/patio-queries.json) exercise all twelve playbooks. They are regression checks, with 19 of 20 complete at three for lexical search and 20 of 20 for both hybrid and routed search. They do not measure generalization to unseen prompts.
