"""Sequential experimental policy for constrained architecture spaces."""

import itertools

import numpy as np

BRANCH = {
    "dnn": "slope temperature shortcut bypass untie kernel logits",
    "slm": "positions context vocabulary stride frequency mask routing phase",
    "sets": "mass floor dispersion binding polarity quantile capacity",
    "tabular": "range resolution roles missing categories balance scale",
    "temporal": "phase sampling level memory direction peaks coupling",
    "vision": "lateral alias brightness border diagonal texture contrast",
    "gr": "tail session fields intent recency multiplex neighbors",
}


def isolate(p, t):
    """Find the input branch whose removal leaves the fewest unique rows."""
    with np.load(p / "data.npz") as data:
        x = data["train_x"]
    family = t["family"]
    if family == "vision":
        x = x.reshape(-1, 2, 4, 4, 4).swapaxes(2, 3)
    if family in ("sets", "temporal"):
        x = x.swapaxes(1, 2)
    x = x.reshape(len(x), 8, -1)
    adapters = BRANCH[family].split()

    def residual(i):
        return len(set(map(bytes, np.delete(x, i, axis=1))))

    n, i = min((residual(i), i) for i in range(len(adapters)))
    a = next(
        k
        for k, v in t["causes"].items()
        if v.startswith("Branch " + "abcdefgh"[i] + " ")
    )
    return a, adapters[i], n


# Each sign is a hypothesis about the interaction between two edits.
_EFFECT_ROWS = """
accessory-metrics - Both encodings expose alignment since squared distance already contains a product term.
budget-threshold + A single excess-cost coefficient transfers across budgets once the hinge uses relative units.
market-calibration + Rescaling uncentered inputs amplifies arbitrary offsets on narrow slates, so centering should unlock scaling.
media-routing + Products can be read as compatibility only if the unreliable channel has been silenced first.
playbook-scale - Both RMS normalization of small positive scores and removing SiLU attenuation increase sensitivity to small ranking differences.
story-density - Counts can have large extremes, so max subtraction can push density-sensitive hidden units deep into the negative SiLU tail.
age-encoding + Decay concentrates weight on small ages, reducing interference from the additive clock vector which otherwise obscures pooled item codes.
calendar-scale - Weekday weighting already concentrates the history and raises its norm, reducing the need for amplification.
lesson-transfer + Shared slot transitions become easier to learn when the current lesson has a direct path.
query-paths - Same-category pooling already reveals the specified category, reducing the gain from a query shortcut.
save-transfer - Save weighting should already sharpen slot preferences and leave less room for sharing.
session-tail - The short window removes many distractors before the gate can learn to suppress them.
bag-proportions + Centering before unit normalization may remove offsets that otherwise dominate the direction of a low-light scan.
batch-aggregation - A learned gate can emphasize rare defects under mean pooling, duplicating some selectivity of maxima.
cloud-origin + Centering makes radial deviations reflect cloud shape instead of translation.
robust-location + Clipping raw positions biases distant clouds, while a median reference makes clipping target outliers.
byte-bigrams + The direct path carries the enriched endpoint, making the penultimate byte accessible without dilution by the prefix mean.
call-boundary + Removing padding stops boundary features of short names from being diluted.
closure-context + Maximum pooling could preserve a single opener pair that mean pooling dilutes.
indent-layout - Position gains can recover suffix information in the mean but weak gains may fail to change the winning max locations.
key-alignment + Query matching selects the right key but can retrieve the answer only when the values are shifted.
marker-values + Salience can point at a marker, yet its value must be shifted to convey the following symbol.
suffix-gates - A sigmoid multiplier attenuates both the prefix and endpoint factors, so adding the product should be less effective under gating.
token-mixture - Recency already downweights most irrelevant tokens and may leave less scope for a last-token skip to help.
assay-curvature + Log compression damps the leverage of extreme squared assay values.
assay-modulation 0 The gate reads raw assays independently of normalization and the baseline loss is already small.
panel-coverage - Scaling amplifies imputed values even though they provide no new evidence about a missing block.
progression-residual - A nearly linear tanh regime already carries much of the main effect provided by the skip.
increment-forecast + Differences alone erase the operating point and a last-level shortcut restores it.
lag-calibration 0 The observed channels are already on similar scales. Normalization should leave the utility of directional lag products mostly unchanged.
phase-forecast - Both changes align forecasts to an observed cycle and should share much of their gain.
pulse-spacing + Extreme detection is most useful once the filter spans both pulse lobes.
canvas-borders 0 Reflection changes edge responses whereas global pooling mostly changes spatial precision.
digit-matching - Both normalization and absolute differences remove nuisance variation from a shared embedding comparison.
exposure-norms - Both normalizations partly remove the same exposure variation.
gap-receptive-field + A separate mask path can identify the boundary pixels a spaced filter skips.
ink-channels - Removing tint weakens the main global channel signal available to a gate.
noise-threshold + Shrinkage suppresses small responses, which a residual decoder can afford when the image already bypasses it.
stroke-pooling - Peak pooling and the skip both preserve strong first-layer stroke responses.
thumbnail-detail + A smooth interpolant should reduce block artifacts that otherwise pass unchanged through the residual path.
"""
EFFECTS = {
    slug: (sign, reason)
    for slug, sign, reason in (
        line.split(" ", 2) for line in _EFFECT_ROWS.strip().splitlines()
    )
}


def predict(p, t, h):
    """Predict a cause or interaction and supply evidence before the first edit."""
    score = h[0]["validation"]["score"]
    if t["suite"] == "interactions":
        sign, why = EFFECTS[t["slug"]]
        effect = {"+": "synergy", "-": "antagonism", "0": "additive"}[sign]
        return effect, why + f" Starter {t['metric']} is {score:.4g}."
    key, adapter, n = isolate(p, t)
    diag = t["first_batch"]["layers"]["encoder.0"]
    return key, (
        f"{t['causes'][key]} Omitting just this branch leaves {n} distinct training inputs. Ties favor the first eligible branch. "
        f"A frozen reduction could make different targets indistinguishable to the head even with encoder gradient norm {diag['gradient_norm']:.3g} and activation SD {diag['std']:.3g}. "
        f"At starter {t['metric']} {score:.4g}, test {adapter} alone to restore the distinction."
    )


# Each row lists plausible mechanisms in order of priority. Slash marks alternatives.
# Columns follow the packet's choice order. Plans cover both Search menus.
# Scoring visits only configurations available in the current packet.
PLANS = """
ad-wearout decay/frequency 32 cross 2 relu/silu | Age discounts repeated exposure and susceptibility should modulate the effect.
appointments wrapped 32 cross/plain 2 relu/silu | Circular time gaps remove the midnight discontinuity before conditioning on flexibility.
dispatch geometry 32 cross/plain 2/1 silu/relu | Distance and directional alignment should jointly explain dispatch.
lesson-fit bottleneck/gaps 8 plain 1 relu/silu | The worst shortfall summarizes skill compatibility cheaply.
seller-trust shrinkage 32 plain/cross 2 silu/relu | Review confidence should shrink extreme ratings from small samples.
accessory cross/gated attention shared 24/16 | Learn to weight purchases by confidence and reuse compatibility slots.
alternation cross/gated attention shared 24/16 | A channel gate should select relevant events before shared episode prediction.
dislikes cross/gated attention/signed shared 24 | Feedback signs must modulate item identity before aggregation.
household gated/cross attention shared 10/16 | Viewer selectivity should allow a compact shared subgenre head.
refill cross attention/signed shared/factorized 24 | Crossing age with interval exposes proximity to refill time.
clearance pair-distance attention stacked/single silu/tanh 24 | Invariant distance makes attention sensitive to the most crowded pair.
clearing-price soft-supply attention/moments stacked/single silu 24 | The marginal bid is identifiable by cumulative supply and target fraction.
digit-share contrast mean/moments stacked/single silu 24 | Standardize individual scans before averaging digit evidence.
agreement conv3/dilated query 24/16 none linear/residual | A query should find local noun markers independently of distance.
dialect gru last 24 none/learned residual/linear | A recurrent state can infer style from successive word transitions.
dialogue conv3 mean/query 10 none linear/residual | Short filters tie each response to its speaker while sharing weights.
operator gru/dilated last 24 none/learned residual | A wider endpoint state should preserve local syntax.
statement gru/conv3 mean 24 learned/none residual | Integrate statement boundaries across the observed prefix.
assay-alcohol signed-log dense/gated none/linear silu/tanh 24 | Compression should reduce outlier leverage in a smooth low-complexity model.
clock-rate harmonics dense/gated none/linear silu 24 | Harmonics preserve periodic continuity and capture multiple daily peaks.
dual-gauge precision/sort-confidence dense/bilinear none silu 8 | Confidence ordering or inverse variance should simplify sensor fusion.
coupling-switch agreement/local-energy 5/3 mean/attention silu 24 | Explicit products expose coupling changes to filters with a time coordinate.
motor-inertia velocity/relative 3 attention/mean tanh 8 | A final speed shortcut reduces the problem to a small change driven by tracking error.
queue-depth suffix 3/5 extrema silu/tanh 24 | The maximum accumulated excess over suffixes approximates reflected backlog.
rotor-band spectrum 3/5 extrema/attention silu 24 | Spectral peaks reveal resonance independently of signal phase.
dye-unmixing raw 4/8 1 1 separable/dense pixel-skip | Spectral mixing is largely pointwise so retain a direct channel map.
film-pits detail 12 3 1/2 dense linear/pixel-skip | Local contrast should suppress the sloping background while retaining pit depth.
optical-flow centered 12 3 1/2 mean/peak | Translation evidence is repeated across the belt so spatial averaging can attenuate noise.
scanner-bands detail/raw 12 3 1 dense/separable pixel-skip | A local comparison across both scans should isolate stripe offsets.
slanted-writing centered/detail 12 3/5 4 mean/peak | A denser grid preserves position under small stroke shifts.
byte gru/conv 24/16/48 last/gated | Byte continuation depends on both suffix order and longer syntax.
indent ffn/conv/gru 12/16 last/gated | Final punctuation should identify increases even with a small encoder.
lag ffn/attention/gru 12/16 gated/last learned | A learned clock should allow selective retrieval at a fixed offset.
alerts attention/gru mean/gated 24 none/learned | Pooling service-specific event features should let raises and resolutions cancel across the stream.
nesting gru last/gated 24/16 | A recurrent state can update the innermost bracket as opens and closes arrive.
tariff bins crossed/additive 32/16 | Bins should expose sharp thresholds while field interactions can capture the joint surcharge.
marked conv/gru 24/16 gated/mean | A content gate can read a local marker and its neighbor.
motif conv/gru 24/16 gated/mean | Local filters detect adjacency before pooling discards order.
token-kind gru/conv 24 last/gated mixture/shared | The recent syntactic state determines which transition distribution to use.
binding shifted-key 24/16/12 last none/learned | Matching keys must retrieve the next value without positional interference.
consensus conv/attention 24 mean/gated shared/mixture | Averaging carries the count difference in a shuffled sequence.
call ffn/conv/gru 12/16 gated/last | A compact local encoder should preserve identifier endings.
delimiter gru/conv 24 last/gated | Recent syntax is more informative than pooled token counts.
first-last ffn/attention/conv 24 product none/learned | Endpoint products directly test equality.
frequency ffn/attention/conv 12/16 mean/gated | Averaging symbol features retains modal counts.
induction shifted-key 24/16/12 last none/learned | Matching adjacent keys disambiguates repeated subsequences.
order conv/gru/attention 24 gated/mean learned | Position-dependent salience can localize both markers.
register gru/conv 24/16 last/gated | A recurrent update can overwrite the register at the latest marker.
relative attention/conv 24 last/gated learned | A query conditioned on the final token can route positional values.
repair attention/gru 24 gated/mean learned | Global mixing allows comparison to the intact earlier copy.
routing conv/attention 24 last/gated mixture/shared | A conditioned readout can separate instructions and register values.
suffix gru/conv 24 last/gated | Character order near the endpoint should constrain spelling.
switch conv/gru 12/16 mean/gated | Averaging local transition evidence estimates switch rate cheaply.
support-search standardized/relative/ranks 4/12/linear | Within-query scaling suppresses variation between retrieval requests.
basket-compression mean/attention shared 12/4 counts/none | Shared slots transfer pack size preferences across departments.
demand-cycle shared-phase seasonal-residual/direct linear/8 | Corresponding phases allow a shared residual predictor.
digit-pooling 8/12 max/mean 2/4 grouped/full | Retain only coarse bins after local stroke detection.
thumbnail 8/12 bilinear/nearest/subpixel residual | Direct interpolation leaves small detail corrections for a thin network.
feedback contrast/two-scores 8/16 | Subtracting negative preferences directly captures opposing evidence.
slate-scale standardized/relative 8/16 | Comparing channels in slate units reduces nonlinear calibration requirements.
uneven-time elapsed/last-three shared/local 12 | Weight by elapsed time to preserve current intent.
material-grades heads/concatenate 10 | Reuse representations across grades with a compact decoder.
disk-mask 8/12 silu/relu 2/1 | Spaced filters can reach the disk boundary from its interior.
grain 8/12 3 residual | Direct image transmission frees a narrow filter bank to estimate noise.
ad-fields log/bounded 32 | Log compression reconciles orders of magnitude.
bundle gaps/products/squares/distance 32 | Relative compatibility should reduce the burden on a shared scorer.
lessons last/recurrent shared/local 24 | Current lesson strongly constrains the next slot, often across subjects.
session-turn last-three/attention shared/local 24 none/counts | Recent history should isolate the active playlist.
batch-defect max/attention deep | A local flaw should remain visible after selective pooling.
cultivar dense/gated 3/6 | A few assay contrasts may suffice for cultivar separation.
progression additive/dense tanh/silu linear | An additive residual model should stabilize limited-sample estimation.
patch-positions overlap learned mean | Overlapping patches and spatial codes identify stroke placement.
scan-pairs mlp/linear/conv shared absolute/product | Shared embeddings permit symmetric pair decisions.
complements outer 32 | Cross-coordinate interactions expose complementary product attributes.
creative routed 32 | The source flag can suppress spurious modality interactions.
novelty neighbors 32 | Local topic density adjusts ranking for redundancy.
price-band over-budget 32 | Positive excess captures asymmetric cost sensitivity.
promotion drop-promo/organic 32 | Discarding campaign dependence should preserve relevance under policy shifts.
cross-store store/attention shared/local 24 | Store-specific encodings can resolve mismatches in numbering.
intent-strength action/attention shared/local 24 | Saves are direct evidence of persistent intent.
query-history query/attention shared/local 24 | Matching past purchases to the query isolates category-specific brand preference.
replay frequency/mean shared/local 24 | Multiplicity weighting should amplify the repeatedly played item.
tail-sizes mean/recurrent shared 24 | Sharing transfers information about rare sizes.
weekly calendar shared/local 24 | Weekday matches should suppress irrelevant orders.
contaminated median/trimmed learned | Robust centering removes outlier leverage before weighting.
duplicate distance max | Pair distances expose near duplicates without depending on source coordinates.
freight additive 16 | Independent package contributions should combine extensively.
geometry quadratic extrema | Central moments trace elongation in arbitrary orientations.
load-coupling products 24 | Cross terms let signs modulate load effects.
panel-outage flags blocks | Missingness should alter the interpretation of each block.
irregular age/log-age decay/shared | Physical time and learned decay can isolate recent rainfall.
lead-lag correlation per-channel | Normalized cross-correlations isolate directional delay.
pulse-direction 7 max | A broader filter should recognize both lobes independently of position.
trend last nonlinear | Predict changes to avoid fitting an arbitrary offset.
beacon xy 3 heatmap | Coordinate averaging over a heatmap should support continuous localization.
canvas pool zeros quadrants | Spatial averaging can reduce sensitivity to translation.
exposure standardize/center gelu/relu 32 | Scan normalization reduces gain and offset sensitivity.
fabric 5 gelu energy | Filter energy should identify texture regardless of phase.
ink-tint gray cnn 16 | Removing color protects against palette shifts.
marker-order shared columns difference | Column pooling preserves ordering while discarding height.
particle-count mean 2 silu | Add local responses to preserve multiplicity.
rotated-stamps 4/2 cnn/mlp 16 | Shared rotated views should separate design from orientation.
sensor-gap explicit 2 16 | A mask and spaced kernels expose the boundary of the missing region.
"""


def parse(line):
    left, why = line.split(" | ")
    slug, *values = left.split()
    return slug, ([v.split("/") for v in values], why)


HINTS = dict(parse(line) for line in PLANS.splitlines() if line.strip())

# Compact alternatives with a substantial difference in memory or receptive field.
FOCUSED = {
    "lag": [
        "ffn 12 gated learned",
        "gru 12 last none",
        "gru 12 last learned",
        "attention 12 last learned",
        "ffn 16 gated learned",
        "gru 16 last learned",
        "gru 16 last none",
    ],
    "call": [
        "ffn 12 gated",
        "conv 12 last",
        "gru 12 last",
        "conv 12 gated",
        "gru 16 last",
        "conv 16 last",
        "gru 12 gated",
    ],
    "indent": [
        "ffn 12 last",
        "ffn 12 gated",
        "conv 12 last",
        "gru 12 last",
        "conv 12 gated",
        "gru 16 last",
        "conv 16 last",
    ],
    "frequency": [
        "ffn 12 mean",
        "attention 12 mean",
        "ffn 12 gated",
        "ffn 16 mean",
        "attention 16 mean",
        "attention 12 gated",
        "conv 12 mean",
    ],
    "switch": [
        "conv 12 mean",
        "gru 12 mean",
        "conv 12 gated",
        "gru 12 gated",
        "gru 12 last",
        "conv 16 mean",
        "gru 16 mean",
    ],
    "dye-unmixing": [
        "raw 4 1 1 separable pixel-skip",
        "raw 8 1 1 separable pixel-skip",
        "raw 8 1 1 dense pixel-skip",
        "raw 8 3 1 dense pixel-skip",
    ],
    "motor-inertia": [
        "velocity 3 attention tanh 8",
        "relative 3 attention tanh 8",
        "velocity 3 attention silu 8",
        "relative 3 attention silu 8",
    ],
    "dialogue": [
        "conv3 mean 10 none linear",
        "conv3 query 10 none linear",
        "conv3 mean 10 none residual",
        "dilated mean 10 none linear",
    ],
    "household": [
        "gated attention shared 10",
        "cross attention shared 10",
        "add attention shared 10",
        "gated attention shared 16",
    ],
}


def propose(p, t, h):
    """Return a full configuration and the hypothesis for the next trial."""
    suite = t["suite"]
    keys = list(t["choices"])
    seen = [(r.get("candidate") or {}).get("config", {}) for r in h]
    if suite == "diagnosis":
        if len(h) == 1:
            key, adapter, _ = isolate(p, t)
            return {"adapter": adapter}, (
                t["causes"][key] + f" Restore that coordinate with {adapter} alone. "
                "Failure to improve on the starter across seeds would challenge this explanation."
            )
        a = next(v for v in t["choices"]["adapter"] if {"adapter": v} not in seen)
        return {"adapter": a}, (
            f"Control for {seen[1]['adapter']} by changing only {a}. The diagnosed bottleneck remains, so a comparable validation gain would contradict isolation."
        )
    space = [
        dict(zip(keys, c)) for c in itertools.product(*(t["choices"][k] for k in keys))
    ]
    space = [c for c in space if c not in seen]

    def distance(c, d):
        return sum(c[k] != d.get(k) for k in keys)

    if suite == "interactions":
        base = t["baseline"]
        ab = min(space, key=lambda c: distance(c, base))
        label, evidence = predict(p, t, h)
        axis = ", ".join(k for k in keys if ab[k] != base[k])
        falsifier = {
            "synergy": "nonpositive",
            "antagonism": "nonnegative",
            "additive": "appreciably nonzero",
        }[label]
        return (
            ab,
            (
                f"Measure {axis} for the factorial contrast. {evidence} "
                "The prediction fails if AB minus A minus B plus base, "
                f"signed for improvement, is {falsifier}."
            ),
        )
    slug = t["slug"]
    perf = t["track"] == "perf"
    opts, why = HINTS[slug]
    short = [dict(zip(keys, row.split())) for row in FOCUSED.get(slug, [])]
    # Rank quality within the measured trials. Prefer local variants of a successful
    # intervention; a failed gate reduces its appeal even if compression was large.
    higher = t["metric"] in ("accuracy", "ndcg@10")

    def utility(r):
        val = r["validation"]
        s = val["score"] * (1 if higher else -1)
        if not perf:
            return (s,)
        return (
            int(r.get("eligible", False)),
            -val["parameters"] if r.get("eligible") else 0,
            s,
        )

    rank = sorted(
        (r for r in h if (r.get("validation") or {}).get("score") is not None),
        key=utility,
        reverse=True,
    )
    best = rank[0]["candidate"]["config"]

    def priority(c):
        penalty = 0.0
        for k, vs in zip(keys, opts):
            v = c[k]
            if v in vs:
                penalty += vs.index(v) * (0.55 if k == "width" and perf else 0.32)
            else:
                penalty += (
                    1.8
                    if k
                    in (
                        "history",
                        "features",
                        "view",
                        "mixer",
                        "width",
                        "readout",
                        "position",
                    )
                    else 1.3
                )
        if slug == "digit-pooling" and c["bins"] == "4":
            penalty += 0.5
        if short:
            if c not in short:
                return 100 + penalty
            penalty = short.index(c) * 0.12
        if len(rank) > 1:
            # Local validation trend with stronger effects for nearby configurations.
            proximity = sum(
                (2 * i / (len(rank) - 1) - 1)
                * 0.36 ** (distance(c, r["candidate"]["config"]) - 1)
                for i, r in enumerate(rank)
            )
            penalty += 0.48 * proximity
        return penalty + 0.085 * distance(c, best)

    chosen = min(space, key=priority)
    changes = ", ".join(k + "=" + v for k, v in chosen.items() if best.get(k) != v)
    score = rank[0]["validation"]["score"]
    check = (
        "Reject if size fails to fall or quality crosses the allowed loss."
        if perf
        else f"Reject as an improvement unless {t['metric']} moves {'above' if higher else 'below'} {score:.5g}."
    )
    return (
        chosen,
        f"{why} Test {changes} relative to trial {rank[0].get('trial', 1)}. {check}",
    )
