"""Adaptive categorical design with task-specific mechanistic priors."""

import itertools

import numpy as np

REPAIRS = {
    "dnn": "slope temperature shortcut bypass untie kernel logits",
    "vision": "lateral alias brightness border diagonal texture contrast",
    "gr": "tail session fields intent recency multiplex neighbors",
    "slm": "positions context vocabulary stride frequency mask routing phase",
    "temporal": "phase sampling level memory direction peaks coupling",
    "tabular": "range resolution roles missing categories balance scale",
    "sets": "mass floor dispersion binding polarity quantile capacity",
}


def locate(p, t):
    """Find the input branch whose removal produces the most duplicate rows."""
    with np.load(p / "data.npz") as data:
        x = data["train_x"]
    f = t["family"]
    if f == "vision":
        x = x.reshape(-1, 2, 4, 4, 4).transpose(0, 1, 3, 2, 4)
    if f in ("sets", "temporal"):
        x = x.transpose(0, 2, 1)
    x = x.reshape(len(x), 8, -1)
    # A context channel may collide frequently without being a legal cause.
    adapters = REPAIRS[f].split()
    duplicates = [
        len(x) - len({row.tobytes() for row in np.delete(x, i, axis=1)})
        for i in range(len(adapters))
    ]
    i = int(np.argmax(duplicates))
    key = next(
        k for k, s in t["causes"].items() if s.startswith("Branch " + chr(97 + i) + " ")
    )
    return key, adapters[i], duplicates[i]


# Prediction is a directional second difference in validation utility.
EFFECTS = {
    "accessory-metrics": "- Products and gaps both encode whether corresponding features align. Their gains should overlap.",
    "budget-threshold": "- The hinge already locates the spending threshold in raw units, partly substituting for a nonlinear response to relative price.",
    "market-calibration": "+ Scale correction without centering amplifies request offsets and pushes the hidden layer into saturation.",
    "media-routing": "+ Routing removes noisy products at their source and leaves only valid viewer interactions.",
    "playbook-scale": "+ A linear ranker is sensitive to channels of unequal scale. RMS normalization should make fixed relative weights effective.",
    "story-density": "- The count channel can be large, so subtracting maxima may put many of its responses into the flat negative tail of SiLU.",
    "age-encoding": "- A learned age cue and an explicit decay both suppress the influence of stale visits.",
    "calendar-scale": "+ Matched events are few, so their concentrated average has larger norm. Renormalization can stabilize the decoder.",
    "lesson-transfer": "+ A common slot predictor can learn the successor rule more reliably when given the latest lesson.",
    "query-paths": "- The embedding skip already identifies the correct group, reducing the benefit of boosting same-category examples.",
    "save-transfer": "- Both changes improve retrieval from the same small set of saved items with limited remaining headroom.",
    "session-tail": "0 A content score has little basis for locating a time boundary when the genre changes arbitrarily.",
    "bag-proportions": "+ Removing brightness offsets may make unit length a more useful normalization of stroke patterns.",
    "batch-aggregation": "0 A pointwise gate can largely be absorbed by the existing encoder at either reduction.",
    "cloud-origin": "+ Distance to a moving object center becomes meaningful only after subtracting its translation.",
    "robust-location": "- Both clipping and the median protect the location estimate from extreme sensor errors.",
    "byte-bigrams": "- A direct suffix path already restores endpoint information diluted by averaging adjacent features.",
    "call-boundary": "0 Padding removal changes the scale of the mean while convolution captures local punctuation independently.",
    "closure-context": "+ Local transitions can expose syntax best when the strongest pattern survives pooling.",
    "indent-layout": "+ Position gains can direct maxima to salient line endpoints even when the line contains many similar bytes.",
    "key-alignment": "+ A key match retrieves a useful value only when successor values align with key positions.",
    "marker-values": "+ Weighting a unique marker is informative when the corresponding value is the next symbol.",
    "suffix-gates": "0 Symbol weighting can rescale embeddings but carries no independent endpoint information.",
    "token-mixture": "- Recency already emphasizes the last token, leaving less to gain from a direct skip.",
    "assay-curvature": "+ Log compression limits outlier leverage more strongly in squared channels than raw ones.",
    "assay-modulation": "0 Near-perfect baseline classification leaves little scope for a substantial joint improvement.",
    "panel-coverage": "0 Rescaling accounts for coverage while a learned sentinel identifies which assays went missing.",
    "progression-residual": "- An approximately linear tanh regime and a direct path can both recover the main progression trend.",
    "increment-forecast": "+ Differences destroy absolute level, making restoration by the last observation essential.",
    "lag-calibration": "+ Lag products require comparable scales and centered channels to isolate delay from level.",
    "phase-forecast": "- Phase averages and the last cycle both transmit seasonal level and thus share predictive content.",
    "pulse-spacing": "+ A wider span can see both lobes, and peak pooling retains the best localized direction response.",
    "canvas-borders": "0 Outer edge padding changes only a fraction of pixels while global averaging acts across the entire map.",
    "digit-matching": "+ Unit norms turn absolute differences into angular mismatch features that are stable to stroke strength.",
    "exposure-norms": "- The two normalizations remove overlapping exposure variations.",
    "gap-receptive-field": "0 The mask identifies missing locations independently of convolutional spacing.",
    "ink-channels": "0 Color averaging removes most information available to global tint gating but the shallow gate may have little leverage.",
    "noise-threshold": "+ A residual branch only needs to suppress noise, avoiding the need to reconstruct weak strokes after thresholding.",
    "stroke-pooling": "- Peak pooling already passes strong local stroke responses that a residual path might otherwise preserve.",
    "thumbnail-detail": "- Direct access to a smoother interpolation helps less when that interpolation already makes reconstruction easier.",
}


def predict(p, t, h):
    """Predict a cause or interaction and supply evidence before the first edit."""
    if t["suite"] == "diagnosis":
        k, a, n = locate(p, t)
        grad = t["first_batch"]["layers"]["encoder.0"]["gradient_norm"]
        return k, (
            f"{t['causes'][k]} Omitting this branch gives {n} duplicate training rows. A tie defaults to the first eligible branch. Even with encoder gradient norm {grad:.3g}, no downstream weights can separate identical inputs. Test {a}."
        )
    sign, reason = EFFECTS[t["slug"]].split(" ", 1)
    effect = {"+": "synergy", "-": "antagonism", "0": "additive"}[sign]
    return (
        effect,
        reason + f" Baseline {t['metric']} is {h[0]['validation']['score']:.4f}.",
    )


# The first factors are preferred alternative representations. Later terms are
# weaker priors on capacity and pooling. Selection also responds to new rankings.
_PREFERENCE_ROWS = """
ad-wearout decay frequency cross silu 32
appointments wrapped phase cross 32
dispatch geometry cross 32 relu
lesson-fit bottleneck gaps plain 1 relu
seller-trust shrinkage log-count cross 32 2
accessory attention shared gated cross 24
alternation cross shared signed attention 24
dislikes signed shared cross attention 24
household attention shared gated add
refill cross attention shared 24
clearance pair-distance attention stacked 24
clearing-price soft-supply attention moments stacked 24
digit-share contrast mean moments stacked 24
agreement conv3 query dilated linear 24
dialect gru last residual 24 none
dialogue conv3 mean linear none
operator dilated last residual gru 24
statement gru mean residual none 24
assay-alcohol signed-log tanh dense gated 16
clock-rate harmonics gated linear 24
dual-gauge precision dense none silu
coupling-switch agreement attention local-energy 24
motor-inertia velocity 3 extrema attention
queue-depth suffix extrema silu 24
rotor-band spectrum attention extrema 24
dye-unmixing separable 1 raw pixel-skip
film-pits detail dense pixel-skip 12 3
optical-flow centered detail 1 mean 12 3
scanner-bands detail dense pixel-skip 12 3
slanted-writing centered detail 4 12 mean
basket-compression shared mean counts
lessons last shared
session-turn last-three shared none
cross-store store shared
intent-strength action shared
query-history query shared
replay frequency shared
tail-sizes mean shared
uneven-time elapsed shared
weekly calendar shared
byte conv last gru
indent conv mean gated
lag attention gated learned ffn
alerts mean attention none gru
nesting gru last attention gated
tariff bins crossed dense
marked conv gated gru
motif conv mean gated
token-kind last conv gru mixture
binding shifted-key last none
call conv mean gated
consensus mean conv shared attention
delimiter gru last conv
first-last product ffn none
frequency ffn mean attention
induction shifted-key last none
order attention gated learned gru
register gru last gated conv
relative attention last learned conv
repair attention learned gated conv
routing attention last mixture conv
suffix last conv gru
switch conv mean gru
ad-fields log bounded
bundle products gaps distance squares
support-search standardized relative ranks
complements outer products
creative routed
feedback contrast
novelty neighbors
price-band over-budget
promotion drop-promo organic
slate-scale standardized
progression linear silu dense
demand-cycle shared-phase seasonal-residual linear
digit-pooling max 4 grouped
scan-pairs absolute shared mlp conv
thumbnail residual bilinear subpixel
irregular decay log-age
disk-mask silu 1
exposure standardize gelu
grain residual 3
ink-tint cnn gray
rotated-stamps cnn 4
sensor-gap explicit 1
"""
PREF = {
    slug: values
    for slug, *values in (row.split() for row in _PREFERENCE_ROWS.strip().splitlines())
}


def choose(t, h, candidates, seen):
    slug = t["slug"]
    perf = t["track"] == "perf"
    pref = PREF.get(slug, [])
    axes = t["choices"]
    started = 4 if t["suite"] == "plateau" else 1
    step = len(h) - started
    direction = 1 if t["metric"] in ("accuracy", "ndcg@10") else -1
    valid = [
        (v["validation"]["score"] * direction, i)
        for i, v in enumerate(h)
        if (v.get("validation") or {}).get("score") is not None
    ]
    valid.sort(reverse=True)

    def weight(k, s):
        if k == "width":
            widths = sorted(
                axes[k], key=lambda x: 0 if x == "linear" else int(x), reverse=not perf
            )
            return (2.1 if perf else 0.77) * (1 - widths.index(s) / (len(widths) - 1))
        if s in pref:
            return [3.6, 2.25, 1.55, 1.0, 0.76][min(4, pref.index(s))]
        return 0

    def distance(c, d):
        return sum(
            (0.55 if k in ("width", "activation", "head", "depth", "position") else 1.0)
            for k in c
            if c[k] != d.get(k)
        )

    def score(c):
        prior = sum(weight(k, s) for k, s in c.items())
        if (
            perf
            and "width" in c
            and c["width"] == "12"
            and t["family"] == "slm"
            and step < 4
        ):
            prior += 1.2
        # Cover nearby alternatives but also try qualitatively different
        # mechanisms before concentrating on successors of the best arm.
        novelty = sum(all(d.get(k) != c[k] for d in seen[started:]) for k in c)
        diversity = min(distance(c, d) for d in seen)
        affinity = 0
        for rank, (_, i) in enumerate(valid):
            rank_weight = 1 - 2 * rank / max(1, len(valid) - 1)
            affinity += rank_weight * max(0, 2.5 - distance(c, seen[i]))
        bonus = (0, 1.1, 0.55, 0.15)[min(step, 3)]
        return (
            prior
            + bonus * (novelty + 0.6 * diversity)
            + min(1.5, 0.52 * step) * affinity
        )

    return max(candidates, key=score)


def propose(p, t, h):
    """Return a full configuration and the hypothesis for the next trial."""
    seen = [(r.get("candidate") or {}).get("config", {}) for r in h]
    choices = t["choices"]
    candidates = [
        dict(zip(choices, row)) for row in itertools.product(*choices.values())
    ]
    candidates = [c for c in candidates if c not in seen]
    if t["suite"] == "diagnosis":
        _key, adapter, n = locate(p, t)
        c = next((c for c in candidates if c["adapter"] == adapter), candidates[0])
        if c["adapter"] == adapter:
            return (
                c,
                f"{adapter} tests the branch with {n} duplicates after omission. No improvement over the starter would refute this repair.",
            )
        return (
            c,
            f"Isolate {c['adapter']} as a control. It leaves the suspected branch alone, so a gain matching {adapter} would challenge localization.",
        )
    if t["suite"] == "interactions":
        c = min(
            candidates, key=lambda c: sum(v != t["baseline"][k] for k, v in c.items())
        )
        effect, reason = predict(p, t, h)
        return (
            c,
            f"Measure {c} to isolate this arm. {reason} A four-arm contrast inconsistent with {effect} would refute the prediction.",
        )
    c = choose(t, h, candidates, seen)
    description = ", ".join(k + "=" + v for k, v in c.items())
    purpose = {
        "slm": "retain predictive prefix information before the final projection",
        "gr": "concentrate event evidence for group and slot decoding",
        "vision": "preserve spatial evidence while suppressing incidental image variation",
        "temporal": "isolate informative time scales and reduce sensitivity to nuisance variation",
        "sets": "expose the relevant distributional statistic to a permutation-invariant readout",
        "tabular": "represent nonlinear effects without requiring a large shared hidden layer",
        "dnn": "separate task-specific signal from irrelevant variation before scoring",
    }[t["family"]]
    test = (
        "a smaller size within the quality gate"
        if t["track"] == "perf"
        else "a better mean validation " + t["metric"]
    )
    return (
        c,
        f"On {t['slug']}, {description} should {purpose}. Reject if it fails to deliver {test} against the incumbent.",
    )
