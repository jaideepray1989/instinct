# IdeaBench in Instinct

Can an agent propose a change that beat the alternatives when someone tried it? Give the agent one situation, an objective, and constraints. A separate judge maps its proposals to tested changes. The measured effects determine credit.

| Edition | Quality | Performance | Cases | Calibration items |
|---|---:|---:|---:|---:|
| [Original archive](archive/original/README.md) | 54 | 18 | 72 | 216 |
| [Archived SLM suite](archive/slm/README.md) | 14 | 13 | 27 | 81 |
| [OSS experiments](oss/README.md) | 87 | 19 | 106 | 318 |
| Total | 155 | 50 | 205 | 615 |

**For a blind evaluation**, send only the contents of the [OSS case file](oss/data/cases.jsonl), one case at a time. The [catalog](oss/catalog.md), answer keys, code, measurements, and calibration items reveal the results.

The [complete import](archive/README.md) preserves all 485 files from `idea-bench-complete.zip` including its six release archives, reports, source references, drafts, licenses, and checksums. The uploaded ZIP's SHA-256 is `a6a2f3da9da149d8fcb833ef5c0707472300031af0bfd85db46f014d01c5c164`. The counts above exclude duplicate editions, authoring drafts, rejudgments, and four OSS candidates that missed the repeatability criterion. Existing model scores apply only to their recorded cohorts.

## Verify from the repository root

```bash
python benchmark/idea_bench/archive/verify.py
python benchmark/idea_bench/oss/bench.py validate
python -m unittest discover -s tests
```

The first command verifies the original bundle and replays its saved reports. The second checks the OSS files, measurements, winners, and fixtures without any network access. The repository tests also exercise prompt separation and the replay CLI. To run the underlying OSS experiments again, follow the [reproduction instructions](oss/README.md#reproduce-the-experiments).
