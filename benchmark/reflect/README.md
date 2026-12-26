# Reflection feedback audit

**A one-seed hold can prevent repeated regressions, but it can also suppress gains.** In the archived Patio validation screen, holding every idea after a single loss would have avoided 90 of 116 regressions (77.6%) and missed 26 of 82 improvements (31.7%). The [API](../../REFLECT.md) lets the coding agent revisit such a decision with a specific retest plan.

## What was measured

1. Take one model and seed from the [Patio validation screen](../patio/README.md). Load just that run, including its mixed reference and eleven trials, into an empty ledger.
2. For each intervention, use the exact playbook question to inspect how `reflect` classifies its attributed result. Check that the packet cites only the observed trial for that idea. This step tests the feedback rule with the relevant playbook already known.
3. Score the rule against the same intervention on each of the other two seeds. If the rule says `hold`, use that other seed's mixed reference score. Otherwise use its recorded intervention score. No agent generated substitutes.
4. Rotate over three observed seeds, three model families and eleven interventions. This gives 99 decisions and 198 comparisons. Each observed intervention is reused twice as a comparison result. The comparisons share users and models.

| Metric | Value |
|---|---:|
| Decisions to hold | 58 of 99 |
| Regressions avoided | 90 of 116 |
| Improvements missed | 26 of 82 |
| Mean validation NDCG@10, mixed reference | 0.07650 |
| Mean if every intervention repeats | 0.07353 |
| Mean if held interventions revert to the reference | 0.07678 |

The mean depends on the intervention mix. The large loss from adding reversed transitions accounts for much of the difference between the last two rows. The replay measures one feedback rule on known validation data. It provides no estimate of held-out lift for a coding agent, the quality of an agent's retest plans or time saved in an adaptive search.

## Other checks

On the 201 existing labeled implementation queries, both lexical `ask` and the implementation-only `reflect` shortlist returned every required playbook within three results for the same 134 queries. This checks compatibility on a named graph. It leaves open how well an agent selects among sources when searching across the catalog.

[The example decision](decision.json) is a separate coding-agent walkthrough using Digital Music catalog coverage and external Patio evidence. It is excluded from the replay. Its packet ID was refreshed for the Instinct repository URLs after verifying that the evidence differed only in those URLs. The choice and rationale are unchanged.

## Reproduce

Run from the repository root. Only the standard library and bundled assets are required.

```bash
python -m benchmark.reflect.audit
python -m unittest discover -s tests -p 'test_reflection.py' -v
```

[Summary](summary.json) · [All comparisons](replay.csv) · [Audit code](audit.py)
