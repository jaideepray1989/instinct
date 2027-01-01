"""Controlled information-loss experiments in seven neural model families.

A family shares a multi-branch starter. Each branch has a plausible inductive
bias. Researchers observe independent examples with contextual targets.
A separate operator audit changes only the suspected factor to prove that its
information was lost. A repair changes one branch, leaving all other encoders,
the head and training protocol fixed.
"""

import hashlib
import inspect
import random

import torch
from torch import nn
from torch.nn import functional as F

from .spec import Task


# Readout adapters. All alternatives within a family have identical trainable
# size, so width cannot act as a proxy for access to a missing statistic.
def _tokens(t):
    return F.one_hot(t.long(), 8).float()


def _slm(x, mode):
    a, b, c, d, e, f, g, h = x.unbind(1)
    return torch.cat(
        [
            _tokens(a[:, 0]) if mode == "positions" else _tokens(a).mean(1),
            _tokens(b[:, 0] if mode == "context" else b[:, -1]),
            _tokens(c[:, 1] if mode == "vocabulary" else c[:, 1] % 4),
            _tokens(d[:, 3] if mode == "stride" else d[:, 2]),
            _tokens(e).mean(1) if mode == "frequency" else _tokens(e).amax(1),
            _tokens(f[:, 2] if mode == "mask" else f[:, 2] * (f[:, 1] != 0)),
            _tokens(g[:, 0] if mode == "routing" else g.amax(1)),
            _tokens(h[:, 1] if mode == "phase" else h[:, 1].minimum(h[:, 3])),
        ],
        1,
    )


def _gr(x, mode):
    a, b, c, d, e, f, g, h = x.unbind(1)
    return torch.cat(
        [
            _tokens(a[:, 1] % 8 if mode == "tail" else a[:, 1].clamp_max(7)),
            _tokens(b[:, 2] if mode == "session" else b[:, 0]),
            _tokens(c[:, 3] if mode == "fields" else (c[:, 2] + c[:, 3]) % 8),
            _tokens(d[:, 1] if mode == "intent" else d[:, 1] // 2),
            _tokens(e[:, -1]) if mode == "recency" else _tokens(e).mean(1),
            _tokens(f[:, 2] if mode == "multiplex" else f[:, 2] * (f[:, 0] != 0)),
            _tokens(g[:, 0] if mode == "neighbors" else g[:, 3]),
            _tokens(h[:, 0]),
        ],
        1,
    )


def _temporal(x, mode):
    a, b, c, d, e, f, g, h = x.unbind(2)
    return torch.stack(
        [
            a[:, 0] if mode == "phase" else a.square().mean(1),
            b[:, 1] if mode == "sampling" else b[:, ::2].mean(1),
            c.mean(1) if mode == "level" else (c[:, -1] - c[:, 0]),
            d[:, 0] if mode == "memory" else d[:, -3:].mean(1),
            e[:, -1] - e[:, 0] if mode == "direction" else e.mean(1),
            f.amax(1) if mode == "peaks" else f.amin(1),
            (g * h).mean(1) if mode == "coupling" else g.mean(1),
            h.mean(1),
        ],
        1,
    )


def _sets(x, mode):
    a, b, c, d, e, f, g, h = x.unbind(2)
    return torch.stack(
        [
            a.mean(1) if mode == "mass" else a.amax(1),
            b.amin(1) if mode == "floor" else b.amax(1),
            c.square().mean(1) if mode == "dispersion" else c.mean(1),
            (d * h).mean(1) if mode == "binding" else d.mean(1),
            e.mean(1) if mode == "polarity" else e.abs().mean(1),
            f.median(1).values if mode == "quantile" else f.mean(1),
            g.amax(1) if mode == "capacity" else (g > 0).float().sum(1) / 8,
            h.mean(1),
        ],
        1,
    )


def _vision(x, mode):
    # Eight sensor windows, read in raster order.
    a, b, c, d, e, f, g, h = (
        x.reshape(-1, 2, 4, 4, 4).transpose(2, 3).reshape(-1, 8, 4, 4).unbind(1)
    )

    def avg(tile):
        return tile.mean((1, 2))

    return torch.stack(
        [
            avg(a[:, :, :2]) if mode == "lateral" else avg(a),
            avg(b[:, 1::2, 1::2]) if mode == "alias" else avg(b[:, ::2, ::2]),
            avg(c) if mode == "brightness" else avg(c[:, 1:] - c[:, :-1]),
            avg(d[:, :1]) if mode == "border" else avg(d[:, 1:3, 1:3]),
            e.diagonal(dim1=1, dim2=2).mean(1) if mode == "diagonal" else avg(e),
            avg(f) if mode == "texture" else f.amax((1, 2)),
            avg(g) if mode == "contrast" else avg(g.abs()),
            avg(h),
        ],
        1,
    )


def _tabular(x, mode):
    a, b, c, d, e, f, g, h = x.reshape(-1, 8, 2).unbind(1)
    return torch.stack(
        [
            a[:, 0] if mode == "range" else a[:, 0].clamp_max(1),
            b[:, 0] if mode == "resolution" else b[:, 0].round(),
            c[:, 0] - c[:, 1] if mode == "roles" else c.mean(1),
            d[:, 1] if mode == "missing" else d.prod(1),
            e[:, 0] if mode == "categories" else e[:, 0].remainder(2),
            f[:, 0] if mode == "balance" else f[:, 0].abs().log1p(),
            g[:, 0] if mode == "scale" else g[:, 0] / g.sum(1),
            h[:, 0],
        ],
        1,
    )


def _dnn(x, mode):
    a, b, c, d, e, f, g, h = x.reshape(-1, 8, 2).unbind(1)
    return torch.stack(
        [
            F.leaky_relu(a[:, 0], 0.5) if mode == "slope" else F.relu(a[:, 0]),
            b[:, 0].tanh() if mode == "temperature" else (100 * b[:, 0]).tanh(),
            c[:, 0] if mode == "shortcut" else F.layer_norm(c, (2,))[:, 0],
            d[:, 0] if mode == "bypass" else d[:, 0] * F.relu(d[:, 1]),
            e[:, 0] - e[:, 1] if mode == "untie" else e.sum(1),
            f[:, 0] if mode == "kernel" else f.square().sum(1),
            g[:, 0] if mode == "logits" else g.softmax(1)[:, 0],
            h[:, 0],
        ],
        1,
    )


class Probe(nn.Module):
    def __init__(self, read, mode, family):
        super().__init__()
        self.read, self.mode, self.family = read, mode, family
        self.encoder = nn.Sequential(
            nn.Linear(64 if family in ("gr", "slm") else 8, 48),
            nn.Tanh() if family in ("sets", "temporal") else nn.SiLU(),
        )
        self.head = nn.Linear(48, {"gr": 16, "slm": 8}.get(family, 1))

    def forward(self, x):
        scores = self.head(self.encoder(self.read(x, self.mode)))
        if self.family == "gr":
            group, style = scores.chunk(2, 1)
            return (group[:, :, None] + style[:, None, :]).flatten(1).log_softmax(1)
        return scores if self.family == "slm" else scores.squeeze(1)


_READERS = {
    "gr": _gr,
    "slm": _slm,
    "temporal": _temporal,
    "vision": _vision,
    "tabular": _tabular,
    "dnn": _dnn,
    "sets": _sets,
}


def build(task, config):
    return Probe(_READERS[task.family], config["adapter"], task.family)


def starter(task):
    read = _READERS[task.family]
    return "\n\n".join(
        (
            "import torch\nfrom torch import nn\nfrom torch.nn import functional as F",
            inspect.getsource(_tokens) if task.family in ("gr", "slm") else "",
            inspect.getsource(read),
            inspect.getsource(Probe),
            f"def build(task):\n    return Probe({read.__name__}, 'standard', {task.family!r})\n",
        )
    )


def _symbolic(family, n, i, g):
    ids = torch.randint(8, (n, 8, 4), generator=g).repeat(2, 1, 1)
    role = torch.randint(8, (n, 8), generator=g)
    pair = role.clone()
    if family == "slm":
        pair[:, 0] = (role[:, 0] + 3) % 8
        pair[:, 2] = role[:, 2] ^ 4
        pair[:, 4] = role[:, 4] ^ 1
        pair[:, 7] = (role[:, 7] + 4) % 8
    else:
        pair[:, 3] = role[:, 3] ^ 1
        pair[:, 4] = (role[:, 4] + 3) % 8
    alt = pair[:, i].clone()
    if not (alt != role[:, i]).all():
        alt = (role[:, i] + torch.randint(1, 8, (n,), generator=g)) % 8
    z = role.repeat(2, 1)
    z[n:, i] = alt
    other = pair.repeat(2, 1)
    other[n:, i] = role[:, i]
    if family == "slm":
        ids[:, 0, 0], ids[:, 0, 3] = z[:, 0], other[:, 0]
        ids[:, 1, 0] = z[:, 1]
        ids[:, 2, 1] = z[:, 2]
        ids[:, 3, 3] = z[:, 3]
        ids[:, 4, :3], ids[:, 4, 3] = z[:, 4, None], other[:, 4]
        ids[:, 5, 1], ids[:, 5, 2] = 0, z[:, 5]
        ids[:, 6, 0], ids[:, 6, 3] = z[:, 6], 7
        ids[:, 7, 1], ids[:, 7, 3] = z[:, 7], other[:, 7]
        # Two visible copies of the framing bit ensure that changing either
        # branch alone never removes the context needed to decode the symbol.
        ids[:, 3, 2] = ids[:, 1, -1]
        target = z[:, i] ^ (4 * (ids[:, 1, -1] >= 4).long())
    else:
        ids[:, 0, 1] = z[:, 0] + 8
        ids[:, 1, 2] = z[:, 1]
        ids[:, 2, 3] = z[:, 2]
        ids[:, 2, 2] = (ids[:, 2, 0] - z[:, 2]) % 8
        ids[:, 3, 1] = z[:, 3]
        ids[:, 4, 3], ids[:, 4, 0] = z[:, 4], other[:, 4]
        ids[:, 5, 0], ids[:, 5, 2] = 0, z[:, 5]
        ids[:, 6, 0] = z[:, 6]
        group = ids[:, 7, 0]
        target = group * 8 + (z[:, i] ^ (4 * (group >= 4).long()))
    return ids, target


def _continuous(family, n, i, g):
    # Symmetric signed probes with a continuously varying calibration channel.
    z = (2 * torch.randint(2, (n, 7), generator=g) - 1).float().repeat(2, 1)
    z[n:, i] *= -1
    a, b, c, d, e, f, k = z.unbind(1)
    h = (torch.rand(n, generator=g) * 2 - 1).repeat(2)
    nuisance = torch.rand(n, 8, generator=g).repeat(2, 1)
    noise = 0.03 * torch.randn(n, generator=g).repeat(2)
    if family == "dnn":
        x = torch.stack(
            [
                0.75 * a - 1,
                h,
                0.5 + 0.25 * b,
                h,
                c + 0.5,
                c - 0.5,
                d,
                -h.abs(),
                h + e,
                h - e,
                f,
                h,
                k + 0.5,
                k - 0.5,
                h,
                h.abs(),
            ],
            1,
        )
    elif family == "tabular":
        x = torch.stack(
            [
                2 + 0.75 * a,
                h,
                h.round() + 0.4 * b,
                h,
                h + c,
                h - c,
                torch.zeros_like(d),
                d,
                2 + e,
                h,
                f * (1 + h.abs()),
                h,
                2 + k,
                2 + k,
                h,
                h.abs(),
            ],
            1,
        )
    elif family == "vision":
        t = torch.arange(4)
        col = (t < 2).float()[None, None, :]
        row = t[None, :, None]

        def tile(v):
            return v[:, None, None].expand(-1, 4, 4)

        tiles = torch.stack(
            [
                tile(a) * (2 * col - 1),
                tile(b) * (row % 2) * (t % 2),
                tile(c),
                tile(d) * (row == 0),
                tile(e) * (4 * torch.eye(4) - 1) / 4,
                1 - (tile(f) + 1) * col / 2,
                tile(k) * (1 + tile(h.abs())),
                tile(h),
            ],
            1,
        )
        x = tiles.reshape(-1, 2, 4, 4, 4).transpose(2, 3).reshape(-1, 1, 8, 16)
    elif family == "temporal":
        t = torch.arange(8)
        phase = (t % 2) * 2.0 - 1
        x = torch.stack(
            [
                -a[:, None] * phase,
                b[:, None] * (t % 2),
                c[:, None] + nuisance.round(),
                d[:, None] * (t < 3),
                e[:, None] * (t - 3.5) / 4,
                (1 + f[:, None]) * (t == 4),
                k[:, None] * phase,
                h[:, None] + phase,
            ],
            2,
        )
    else:
        t = torch.arange(8)
        sign = (t % 2) * 2.0 - 1
        x = torch.stack(
            [
                (t == 0).float() + (t > 0) * a[:, None],
                1 - (t == 2) * (1 + b[:, None]),
                (1 + c[:, None]) * sign,
                d[:, None] * sign,
                e[:, None] + 0 * sign,
                f[:, None] * torch.tensor([1.0] * 6 + [-3.0] * 2),
                (2 + k[:, None]) + 0 * sign,
                h[:, None] + sign,
            ],
            2,
        )
        order = nuisance.argsort(1)
        x = x.gather(1, order[:, :, None].expand_as(x))
    # The context reverses the response. A marginal correlation is a poor
    # diagnostic even though a single repaired branch suffices conditionally.
    # For sets and time series, the regime depends on excursion magnitude.
    # The readout must distinguish extreme values of either sign from the
    # center. A product with the signed context alone cannot do that.
    regime = h.abs() - 0.5 if family in ("sets", "temporal") else 0.35 * h
    response = torch.where(regime >= 0, 1.0, -1.0) + regime
    target = response * z[:, i] + 0.85 * h + noise
    return x, target


def _draw(task, n, seed):
    g = torch.Generator().manual_seed(seed)
    draw = _symbolic if task.family in ("slm", "gr") else _continuous
    return draw(task.family, n, _INDEX[task.id], g)


def data(task, split, seed):
    # Keep only the factual observations. Releasing their counterfactuals
    # would reveal the perturbed branch from x alone, without using y.
    n = {"train": 2048, "val": 512, "test": 1024}[split]
    x, y = _draw(task, n, seed)
    return x[:n].clone(), y[:n].clone()


def witness(task):
    """Independently verify observational equivalence on fresh public probes."""
    x, y = _draw(task, 256, 9019)
    n = len(y) // 2
    if not (y[:n] != y[n:]).all():
        raise ValueError(f"{task.id} contains identical target twins")
    collisions = {}
    for mode in task.choices["adapter"]:
        a, b = _READERS[task.family](x, mode).chunk(2)
        collisions[mode] = int((a == b).all(1).sum())
    return {"pairs": n, "collisions": collisions}


def _order(family, index, axis):
    """Counterbalance positions and independently permute distractors."""
    modes = list(_CASES[family])
    positions = list(range(len(modes)))
    random.Random(f"instinct/{family}/{axis}").shuffle(positions)
    correct = modes.pop(index)
    random.Random(f"instinct/{family}/{axis}/{index}").shuffle(modes)
    modes.insert(positions[index], correct)
    return modes


def _assign(task):
    modes = _order(task.family, _INDEX[task.id], "cause")
    return dict(zip("ABCDEFGH"[: len(modes)], modes, strict=True))


def scenario(task):
    """Operator-only title. Even a domain hint can make a diagnosis trivial."""
    return _CASES[task.family][repair(task)["adapter"]][1]


def options(task):
    cases = _CASES[task.family]
    return {
        key: f"Branch {chr(97 + list(cases).index(m))} · {cases[m][2]}"
        for key, m in _assign(task).items()
    }


def answer(task):
    mode = repair(task)["adapter"]
    return next(k for k, m in _assign(task).items() if m == mode)


def repair(task):
    return {"adapter": list(_CASES[task.family])[_INDEX[task.id]]}


def rationale(task):
    mode = repair(task)["adapter"]
    _, _, reason, fix = _CASES[task.family][mode]
    return f"{reason} {fix} Compare the `{mode}` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes."


# Operator key. Each entry specifies a new prediction task, a distinct
# failure mechanism, and the matching causal intervention.
_CASES = {
    "slm": {
        "positions": (
            "trailer",
            "Recover the trailer token of a framed message",
            "Averaging the header erases token order.",
            "Swapping the opening and closing symbols preserves a token histogram. Read the opening slot before the sequence reduction.",
        ),
        "context": (
            "return-code",
            "Complete a nested call with its return code",
            "The call stack readout drops distant context.",
            "The most recent call token is identical across twins. Extend the window back to the original call site.",
        ),
        "vocabulary": (
            "opcode",
            "Infer the next instruction in a compact program",
            "The instruction embedding aliases two vocabulary banks.",
            "IDs four apart share an address. Use separate embedding addresses for all eight opcodes.",
        ),
        "stride": (
            "continuation",
            "Choose the continuation of a paged document",
            "The page encoder decimates the final token of a block.",
            "The last two slots need not agree. Align the decimation endpoint to the end of the page.",
        ),
        "frequency": (
            "consensus",
            "Decode a consensus symbol from replicated packets",
            "Max pooling over packet indicators discards repetition.",
            "Changing a three-to-one vote to one-to-three leaves support intact. Pool token frequencies.",
        ),
        "mask": (
            "argument",
            "Predict the argument token of a command",
            "A valid command separator is interpreted as padding.",
            "A zero in the second slot suppresses the following argument. Let the argument pass through the mask.",
        ),
        "routing": (
            "dispatch",
            "Predict the destination token for a queued message",
            "A high-ID sentinel always wins the dispatch reduction.",
            "The largest token index is constant when the sentinel is present. Read the dispatch slot directly.",
        ),
        "phase": (
            "echo",
            "Complete the echo of a clocked protocol",
            "Folding equal phase positions loses the cycle number.",
            "Exchanging the two odd slots preserves their minimum. Read the first cycle separately.",
        ),
    },
    "gr": {
        "tail": (
            "refill",
            "Rank the next refill in a household catalog",
            "Uncommon product IDs share an overflow bucket.",
            "Products 8 through 15 collapse to the same ID. Allocate distinct local slots within that bank.",
        ),
        "session": (
            "returning",
            "Rank a returning shopper's next item",
            "The session encoder retains only the opening event.",
            "A late event can change without changing the first item. Expose the third event to the ranker.",
        ),
        "fields": (
            "bundle",
            "Rank the next add-on in an equipment bundle",
            "A shared hash conflates different pairs of bundle roles.",
            "A compensating change in one role cancels another modulo eight. Separate the accessory slot from the combined index.",
        ),
        "intent": (
            "browse",
            "Rank an item after a short browsing session",
            "The intent tower discards variation within each product pair.",
            "Adjacent styles map to one coarse bucket. Restore the low bit of the style address.",
        ),
        "recency": (
            "follow-on",
            "Rank the follow-on item after a mixed basket",
            "The basket tower cannot distinguish reversed purchase order.",
            "Swapping the first and last item leaves the average unchanged. Encode the last event explicitly.",
        ),
        "multiplex": (
            "pickup",
            "Rank a pickup recommendation for a new visitor",
            "The account gate suppresses guest preferences.",
            "A missing account ID masks the guest event. Pass preferences through for anonymous visitors.",
        ),
        "neighbors": (
            "playlist",
            "Rank the next entry of a collaborative playlist",
            "The neighborhood readout selects only the weakest neighbor.",
            "Changing the first neighbor cannot affect the final neighbor. Attend to the highest-ranked neighbor.",
        ),
    },
    "temporal": {
        "phase": (
            "oscillator",
            "Estimate the correction applied by a servo",
            "Energy pooling removes oscillator phase.",
            "Inverting a periodic waveform preserves its squared energy. Retain an initial signed sample.",
        ),
        "sampling": (
            "switchboard",
            "Predict the load adjustment of a switched feeder",
            "The feeder sampler aliases two switch schedules.",
            "The even samples are identical. Include the interleaved switch state.",
        ),
        "level": (
            "reactor",
            "Estimate a reactor's temperature correction",
            "A difference filter discards the operating point.",
            "A common offset cancels in the endpoint difference. Restore a low frequency path through the time average.",
        ),
        "memory": (
            "actuator",
            "Estimate the delayed response of a control arm",
            "The command window truncates the initial pulse.",
            "Only the start of the trace changes. Give the readout a receptive field reaching the first command.",
        ),
        "direction": (
            "ramp",
            "Predict the controller action for a changing demand",
            "Temporal averaging conflates rising and falling ramps.",
            "A ramp and its reversal have the same integral. Add a signed endpoint difference.",
        ),
        "peaks": (
            "breaker",
            "Estimate relay stress from a transient trace",
            "The lower envelope discards positive transients.",
            "Both traces have a zero minimum. Track the upper envelope instead.",
        ),
        "coupling": (
            "drive",
            "Predict torque correction for coupled drive signals",
            "Independent channel means lose synchronized polarity.",
            "A channel can reverse without changing its mean. Pool aligned products with the reference waveform.",
        ),
    },
    "sets": {
        "mass": (
            "panels",
            "Estimate the net response of a panel array",
            "The strongest vote hides variation in the rest of the panel.",
            "One fixed positive vote pins the maximum. Average all signed votes.",
        ),
        "floor": (
            "auction",
            "Estimate the clearing adjustment in a small auction",
            "The high bid readout ignores a low outlier.",
            "An isolated underbid leaves the highest offer fixed. Retain the minimum bid.",
        ),
        "dispersion": (
            "sensors",
            "Estimate a correction from a distributed sensor fleet",
            "Mean aggregation removes within-fleet spread.",
            "Opposing deviations cancel exactly. Pool squared observations before reduction.",
        ),
        "binding": (
            "dispatch",
            "Estimate the balancing cost of a dispatch group",
            "Separate reductions lose which demand belongs to which resource.",
            "Assignments with the same demand totals have opposite coupling. Aggregate the product within each row.",
        ),
        "polarity": (
            "hedge",
            "Estimate exposure after pooling positions",
            "Absolute pooling loses the side of a trade.",
            "Reversing every position preserves absolute exposure. Aggregate signed positions.",
        ),
        "quantile": (
            "committee",
            "Estimate a committee's settlement adjustment",
            "A few large responses cancel a majority of small votes.",
            "Opposing groups have the same mean. Estimate a central quantile of the votes.",
        ),
        "capacity": (
            "allocation",
            "Estimate the adjustment to a pooled capacity request",
            "The occupancy count ignores the size of each allocation.",
            "All slots are active in both conditions. Retain the largest offered capacity.",
        ),
    },
    "vision": {
        "lateral": (
            "inspection",
            "Estimate a camera alignment correction",
            "Spatial averaging loses left versus right polarity.",
            "A horizontal reflection preserves the total response. Preserve one lateral region separately.",
        ),
        "alias": (
            "textile",
            "Estimate the correction for a woven pattern",
            "Strided subsampling misses one lattice phase.",
            "Even coordinates are unchanged across the two patterns. Pool the complementary odd lattice.",
        ),
        "brightness": (
            "exposure",
            "Estimate an optical exposure compensation",
            "The edge filter is insensitive to a constant luminance shift.",
            "Spatial differences cancel an additive field. Bypass the derivative with a DC channel.",
        ),
        "border": (
            "framing",
            "Predict the correction for a cropped target",
            "The central crop drops the exterior marker.",
            "Both tile interiors are identical. Route the outer strip into the head.",
        ),
        "diagonal": (
            "registration",
            "Estimate a registration adjustment from a fiducial",
            "The patch average cancels a diagonal against its background.",
            "Both fiducials integrate to zero. Retain the diagonal as a separate spatial bin.",
        ),
        "texture": (
            "coating",
            "Estimate material coverage from an inspection window",
            "Max pooling saturates on isolated bright regions.",
            "The brightest pixel is unchanged. Pool coverage across the whole patch.",
        ),
        "contrast": (
            "negative",
            "Infer the required photographic correction",
            "Magnitude features make a negative image indistinguishable from its positive.",
            "Opposite signed contrasts have identical magnitudes. Expose the signed response.",
        ),
    },
    "tabular": {
        "range": (
            "ledger",
            "Estimate a ledger adjustment for exceptional activity",
            "Top coding merges distinct high-valued accounts.",
            "Both charges exceed the upper clipping bound. Keep an unclipped high-range path.",
        ),
        "resolution": (
            "settlement",
            "Estimate a settlement residual from a compact record",
            "Integer bucketing destroys within-bin variation.",
            "A residual on either side of the bin center rounds to the same value. Keep fractional inputs.",
        ),
        "roles": (
            "exchange",
            "Estimate the correction for a bilateral exchange",
            "A tied pair encoder drops the distinction between counterparties.",
            "Swapping the two fields preserves their average. Encode the signed difference.",
        ),
        "missing": (
            "intake",
            "Estimate a service adjustment from an intake form",
            "A missing primary field suppresses the companion value.",
            "The gate is zero for both records. Preserve the observed companion even when the primary is absent.",
        ),
        "categories": (
            "sectors",
            "Estimate a sector-dependent demand adjustment",
            "A categorical hash conflates distinct sectors.",
            "Odd group IDs collide in a two-bin hash. Represent the original sector codes.",
        ),
        "balance": (
            "reconcile",
            "Estimate a reconciliation correction",
            "The log transform discards the sign of the balance.",
            "Equal positive and negative balances have matching log magnitudes. Preserve signed balances.",
        ),
        "scale": (
            "volume",
            "Estimate a fee adjustment from a volume report",
            "Share normalization discards total throughput.",
            "Scaling both flows preserves their ratio. Include one flow on its original scale.",
        ),
    },
    "dnn": {
        "slope": (
            "residual",
            "Decode a signed residual from a frozen representation",
            "A rectifier is inactive over the observed input range.",
            "Both stimulus levels fall below zero. A nonzero negative slope preserves their separation.",
        ),
        "temperature": (
            "confidence",
            "Predict an adjustment to a confidence estimate",
            "A high-gain activation saturates in finite precision.",
            "A hundredfold gain rounds both responses to one after tanh. Lower the gain before activation.",
        ),
        "shortcut": (
            "offset",
            "Recover a correction to an embedding readout",
            "Layer normalization removes a shared offset.",
            "Adding a constant to both channels leaves the normalized pair fixed. Provide a pre-normalization skip path.",
        ),
        "bypass": (
            "expert",
            "Estimate the residual of a gated expert",
            "A closed multiplicative gate disconnects an expert.",
            "The gate preactivation is nonpositive throughout the probe. Bypass the gate with an additive path.",
        ),
        "untie": (
            "siamese",
            "Predict a comparison from twin latent codes",
            "Symmetric fusion of the two towers cancels antisymmetric information.",
            "Reversing the two codes preserves the sum. Use an ordered combination.",
        ),
        "kernel": (
            "prototype",
            "Estimate the correction to a prototype score",
            "A radial projection loses direction in embedding space.",
            "Reflection preserves the squared radius. Retain a signed coordinate in the projection.",
        ),
        "logits": (
            "calibration",
            "Estimate a calibration term from a frozen network",
            "A probability bottleneck hides the common logit level.",
            "Adding a constant to every logit preserves softmax. Pass through the pre-softmax score.",
        ),
    },
}

_FORMAT = {
    "slm": "Predict one of eight next symbols from eight consecutive four-token records.",
    "gr": "Rank 64 items in eight groups of eight styles from eight four-field records. The final record supplies the group context.",
    "temporal": "The input has eight time steps and eight simultaneous sensor channels.",
    "sets": "Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance.",
    "vision": "The input is one signed 8 by 16 image with eight 4 by 4 sensor windows.",
    "tabular": "Each row has eight pairs of related numerical fields.",
    "dnn": "The input contains eight pairs of frozen latent activations.",
}

_NAMES = {
    "slm": "Next-symbol prediction",
    "gr": "Catalog ranking",
    "temporal": "Temporal regression",
    "sets": "Set regression",
    "vision": "Image regression",
    "tabular": "Tabular regression",
    "dnn": "Latent regression",
}

# Each family uses one schedule for the starter and all candidate repairs.
# Recovering a context-dependent vocabulary and learning both magnitude
# reversals take more updates than learning a signed response.
_SCHEDULES = {"slm": (224, 0.009), "sets": (160, 0.02), "temporal": (160, 0.02)}

TASKS = []
_INDEX = {}
for family, cases in _CASES.items():
    steps, rate = _SCHEDULES.get(family, (96, 0.009))
    for i, (slug, _, _, _) in enumerate(cases.values()):
        code = hashlib.sha256(f"diagnosis/{family}/{slug}".encode()).hexdigest()[:6]
        adapters = _order(family, i, "adapter")
        objective = (
            "" if family in {"slm", "gr"} else " Predict a calibrated scalar response."
        )
        task = Task(
            f"probe-{code}",
            "diagnosis",
            family,
            f"{_NAMES[family]} · probe {code.upper()}",
            f"{_FORMAT[family]}{objective} Examples are independently sampled. A visible context changes how a hidden distinction affects the target. "
            "Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.",
            f"Controlled synthetic {family} information-loss experiment with context-dependent targets and a fixed-size neural readout.",
            "Independent draws with fresh contexts and nuisance variables.",
            {"slm": "nll", "gr": "ndcg@10"}.get(family, "rmse"),
            {"adapter": ("standard", *adapters)},
            steps=steps,
            lr=rate,
        )
        TASKS.append(task)
        _INDEX[task.id] = i

# Catalog order must not identify the active branch.
TASKS.sort(key=lambda task: task.id)
