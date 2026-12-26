"""Map blind labels back to models, then compare the new judge with the original one."""
import collections
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent
P = R.parent / "original"
sys.path.insert(0, str(P))
from winidea import core, scoring
from winidea.__main__ import judge_accuracy

SELF = '--self-test' in sys.argv
cases, answers, gold = core.load_cases(), core.load_answers(), core.load_gold()
key = json.load(open(R/'private/key.json'))
old_rows = core.read_jsonl(P/'results/judged.jsonl')
old = {(r['case_id'], r['model']): r['labels'] for r in old_rows}
ideas = {(r['case_id'], r['model']): r['ideas'] for r in old_rows}
goldby = {(g['case_id'], g['item']): g for g in gold}
oldgold = {(g['case_id'], g['item']): g['judge'] for g in json.load(open(P/'results/judge-check.json'))}

new, newgold, reason, problems = collections.defaultdict(dict), {}, {}, []
for name, k in sorted(key.items()):
    cid, items = k['case_id'], k['items']
    if SELF:
        labels = [old[cid, x[1]][x[2]] if x[0] == 'reply' else oldgold[cid, x[1]] for x in items]; why = [''] * len(items)
    else:
        f = R/f'labels/{name}.json'
        if not f.exists(): problems.append(f'{name}: missing'); continue
        text = f.read_text(encoding='utf-8')
        labels = core.parse_matches(text, len(items), set(k['valid']))
        rows = (core.extract_json(text) or {}).get('matches') or []
        if labels is None or len(rows) != len(items): problems.append(f'{name}: {len(rows)} rows for {len(items)} proposals, usable={labels is not None}'); continue
        why = [str(r.get('reason', '')) for r in rows]
    for x, l, w in zip(items, labels, why):
        if x[0] == 'reply': new[cid, x[1]][x[2]] = l; reason[cid, x[1], x[2]] = w
        else: newgold[cid, x[1]] = l
new = {k: [v[i] for i in range(len(v))] for k, v in new.items()}
print('problems:', problems or 'none', '| cases judged:', len({c for c, _ in new}), '| replies:', len(new), '| ideas:', sum(map(len, new.values())))

acc = judge_accuracy([(goldby[k], v) for k, v in newgold.items()], answers)
print('\nKNOWN ANSWERS new judge:', {k: (v if isinstance(v, int) else round(100*v, 1)) for k, v in acc.items()})
for k, v in sorted(newgold.items()):
    if v != goldby[k]['label']: print('   miss', k, 'key', goldby[k]['label'], 'judge', v, '|', goldby[k]['idea'][:150])

pairs = [(c, m, i, old[c, m][i], new[c, m][i]) for (c, m) in new for i in range(len(new[c, m]))]
n = len(pairs); same = sum(a == b for *_, a, b in pairs)
A = collections.Counter((c, a) for c, m, i, a, b in pairs)
wins = lambda c, x: x in answers[c]['winners']
po = same/n
bycase = collections.defaultdict(list)
for p in pairs: bycase[p[0]].append(p)
pe = 0
for c, ps in bycase.items():
    ca, cb = collections.Counter(p[3] for p in ps), collections.Counter(p[4] for p in ps)
    pe += sum(ca[l]*cb[l] for l in ca)/len(ps)
pe /= n
print(f'\nAGREEMENT on ideas: {same} of {n} = {100*po:.1f}% | kappa (within-case chance) {(po-pe)/(1-pe) if pe < 1 else 1:.3f}')
wsame = sum(wins(c, a) == wins(c, b) for c, m, i, a, b in pairs)
print(f'agreement on "is this the winning change": {wsame} of {n} = {100*wsame/n:.1f}%')
print('kinds of disagreement:', collections.Counter(('old NONE -> new letter' if a == 'NONE' else 'old letter -> new NONE' if b == 'NONE' else 'different letters') for *_, a, b in pairs if a != b))
order = ['Opus 5.6 max', 'Opus 5.6 xhigh', 'Opus 5.5 max', 'Opus 5.5 xhigh', 'Opus 5.5 medium']
print('\nPER CONTESTANT: ideas | winner calls old/new | matched-something old/new | agreement')
for m in order:
    ps = [p for p in pairs if p[1] == m]
    print(f'  {m:16s} {len(ps)} | {sum(wins(p[0], p[3]) for p in ps)}/{sum(wins(p[0], p[4]) for p in ps)} | {sum(p[3] != "NONE" for p in ps)}/{sum(p[4] != "NONE" for p in ps)} | {100*sum(p[3] == p[4] for p in ps)/len(ps):.1f}%')

both = {k: core.majority([old[k], new[k]]) for k in new}
T = {}
for name, lab in (('old', {k: old[k] for k in new}), ('new', new), ('both', both)):
    T[name] = scoring.by_case([{'case_id': c, 'model': m, 'sample': 1, 'labels': l} for (c, m), l in lab.items()], answers)
print('\nSCORES (Win@1 / Win@5 / Gain@5 / MRR)')
for m in order:
    print(f'  {m:16s}', ' || '.join(f'{j}: ' + ' / '.join(f'{100*sum(v[k] for v in T[j][m].values())/len(T[j][m]):.1f}' for k in ('win@1', 'win@5', 'gain@5')) + f" / {sum(v['mrr'] for v in T[j][m].values())/len(T[j][m]):.2f}" for j in ('old', 'new', 'both')))

EFF = (('Opus 5.6 max', 'Opus 5.5 max'), ('Opus 5.6 xhigh', 'Opus 5.5 xhigh'))
def lead(t, S, k, eff=EFF):
    d = []
    for c in S:
        xs = [t[a][c][k]-t[b][c][k] for a, b in eff if c in t[a] and c in t[b]]
        if xs: d.append(sum(xs)/len(xs))
    return d
allc = sorted({c for c, _ in new}); late = [c for c in allc if answers[c]['source']['published'] > '2026-10-31']; early = [c for c in allc if c not in late]
G = {g: [c for c in allc if cases[c]['group'] == g] for g in core.GROUPS}
print('\nLEAD of Opus 5.6 over Opus 5.5 (points, 95% CI, p)')
for label, S, eff in [('all, both efforts', allc, EFF), ('max only', allc, EFF[:1]), ('xhigh only', allc, EFF[1:]), ('newer than Oct 2026', late, EFF), ('older', early, EFF)] + [(g, s, EFF) for g, s in G.items()]:
    for j in ('old', 'new', 'both'):
        out = []
        for k in ('win@1', 'win@5', 'gain@5'):
            d = lead(T[j], S, k, eff); (m, lo, hi) = scoring.interval(d); out.append(f'{k} {100*m:+.1f} ({100*lo:+.0f} to {100*hi:+.0f}) p={scoring.sign_flip_p(d):.3f}')
        print(f'  {label:20s} {j:5s} n={len(d):2d} ' + ' | '.join(out))

print('\nCASES WHERE THE JUDGES GIVE A DIFFERENT Win@1 OR Win@5')
for c in allc:
    for m in order:
        if c in T['old'][m]:
            o, w = T['old'][m][c], T['new'][m][c]
            if (o['win@1'], o['win@5']) != (w['win@1'], w['win@5']):
                print(f"  {c:34s} {m:16s} W@1 {o['win@1']:.0f}->{w['win@1']:.0f}  W@5 {o['win@5']:.0f}->{w['win@5']:.0f}  old {' '.join(old[c, m])} | new {' '.join(new[c, m])} | winner {answers[c]['winners']}")
print('\nTHE EIGHT BORDERLINE CALLS')
full = lambda p: next(c for c in cases if c.startswith(p))
for p, m in (('p03', 'Opus 5.5 max'), ('p03', 'Opus 5.5 xhigh'), ('q36', 'Opus 5.5 max'), ('q36', 'Opus 5.5 xhigh'), ('q16', 'Opus 5.5 max'), ('q32', 'Opus 5.5 max'), ('p15', 'Opus 5.5 max'), ('q31', 'Opus 5.6 max')):
    c = full(p)
    if (c, m) in new: print(f"  {c:34s} {m:16s} winner {answers[c]['winners']} old {' '.join(old[c, m])} | new {' '.join(new[c, m])}")
if problems:
    raise SystemExit("One or more judging sheets could not be replayed.")
if not SELF:
    frozen = R / "private" / "judged-new.jsonl"
    records = [
        {"case_id": c, "sample": 1, "model": m, "ideas": ideas[c, m], "labels": l,
         "votes": {"gpt-6.2-sol": l}}
        for (c, m), l in sorted(new.items())
    ]
    if records != core.read_jsonl(frozen):
        raise ValueError("Replay differs from the saved judged rows")
    print("\nverified new judged rows")
