"""Controlled architecture environments. Only x enters an encoder.

Each environment returns three pairs of input paths for a neural readout.
Six response components describe a population, independent of the candidate being trained.
"""

import torch
from torch.nn import functional as F


def _rms(x):
    return x.square().mean(-1, keepdim=True).add(1e-5).sqrt()


def _sd(x):
    return x.std(-1, keepdim=True, correction=0).clamp_min(0.05)


def _pool(x):
    return x.mean(-1)


def _slate(z):
    raw = z[:, 0, :6] * (0.4 + z[:, 1, :1].abs()) + 1.2 * z[:, 2, :1]
    delta = raw - raw.mean(-1, keepdim=True)
    s = _sd(raw)
    target = (
        raw[:, 0],
        delta[:, 0] / s[:, 0],
        s[:, 0],
        (delta[:, 1] * delta[:, 4]).tanh(),
        raw.mean(1),
        raw[:, 0].tanh() * raw[:, 1].tanh(),
    )
    return target, (
        (raw.tanh(), delta.tanh()),
        (raw.amax(1, keepdim=True), (raw / s).tanh()),
        (s, (delta[:, :3] * delta[:, 3:]).tanh()),
    )


def _match(z):
    q, k = z[:, 0, :5], z[:, 1, :5]
    k = k + z[:, 2, :1] * q * 0.6
    gap = q - k
    target = (
        _pool(q * k),
        gap[:, 1],
        _pool(gap.abs()),
        _pool(q * k) / (_rms(q) * _rms(k))[:, 0],
        (q + k)[:, 0],
        _rms(q)[:, 0],
    )
    return target, (
        (gap.abs(), gap),
        ((q + k), q * k),
        (torch.cat((_rms(q), _rms(k)), 1), (q * k) / (_rms(q) * _rms(k))),
    )


def _coverage(z):
    x = z[:, 0, :8]
    mask = z[:, 1, :8] > z[:, 2, :1] * 0.8
    x = x * mask
    count = mask.float().mean(1, keepdim=True).clamp_min(0.125)
    imputed = x - 1.2 * (~mask)
    target = (
        _pool(x),
        _pool(x / count),
        count[:, 0],
        x[:, 0] - x[:, 3],
        x.amax(1),
        imputed.mean(1),
    )
    return target, (
        (x, x / count),
        (imputed.mean(1, keepdim=True), mask.float()),
        (x.amax(1, keepdim=True), x[:, :4] - x[:, 4:]),
    )


def _tails(z):
    x = z[:, 0, :6] * (1 + z[:, 1, :6].abs()).square()
    logs = x.sign() * x.abs().log1p()
    target = (
        x[:, 1],
        logs[:, 2],
        (x[:, 0] > 1).float(),
        _pool(logs * logs.roll(1, 1)),
        logs.amax(1),
        x.abs().mean(1),
    )
    return target, (
        (x.clamp(-18, 18) / 4, logs),
        (x.abs().mean(1, keepdim=True) / 4, (x > 1).float()),
        (logs.max(1, keepdim=True).values, logs * logs.roll(1, 1)),
    )


def _count(z):
    n = (3 + torch.sigmoid(1.8 * z[:, 2, :1]) * 13).long()
    mask = (torch.arange(16) < n).float()
    x = (z[:, :2, :16] + z[:, 3:5, :1] * 0.45) * mask[:, None]
    total = x.sum(-1)
    avg = total / n
    peak = (x - 100 * (1 - mask[:, None])).amax(-1)
    rms = (x.square().sum(-1) / n).sqrt()
    target = (
        total[:, 0],
        avg[:, 1],
        n[:, 0].float(),
        peak[:, 0],
        rms[:, 1],
        avg.prod(1),
    )
    return target, (
        (avg, total / 8),
        (peak, rms),
        (avg.prod(1, keepdim=True), n.float() / 8),
    )


def _cloud(z):
    cloud = z[:, :2, :12] * (0.35 + z[:, 2:4, :1].abs()) + z[:, 4:6, :1]
    center = cloud.mean(-1)
    u = cloud - center[:, :, None]
    span = u.amax(-1) - u.amin(-1)
    cov = (u[:, 0] * u[:, 1]).mean(1, keepdim=True)
    energy = _rms(u).squeeze(-1)
    target = (
        center[:, 1],
        cov[:, 0],
        span[:, 0],
        (cloud[:, 0] * cloud[:, 1]).mean(1),
        energy[:, 0],
        cloud[:, 1].amax(1),
    )
    return target, (
        (center, energy),
        ((cloud[:, 0] * cloud[:, 1]).mean(1, keepdim=True), cov),
        (cloud.amax(-1), span),
    )


def _increments(z):
    x = z[:, 0, :16].cumsum(1) / 2 + z[:, 1, :1] * 2
    dx = x.diff(dim=1)
    level = x[:, -1:]
    trend = (x[:, -1:] - x[:, :1]) / 4
    target = (
        level[:, 0],
        dx[:, -1],
        trend[:, 0],
        dx[:, ::2].mean(1),
        x[:, 4],
        dx.abs().mean(1),
    )
    return target, (
        (x[:, 1:] / 3, dx),
        (trend, level / 3),
        (dx.abs().mean(1, keepdim=True), dx[:, ::2].mean(1, keepdim=True)),
    )


def _period(z):
    x = (
        z[:, :3, :8]
        + z[:, 3:4, :8]
        + z[:, 4, :1, None] * torch.arange(3)[None, :, None] * 0.6
    )
    mean = x.mean(1)
    drift = x[:, 2] - x[:, 0]
    peak = x.amax(1)
    target = (
        mean[:, 0],
        x[:, 2, 0],
        drift[:, 1],
        peak[:, 2],
        x[:, 1].mean(1),
        x[:, :, 2].amin(1),
    )
    return target, ((x[:, 2], mean), (x.mean(2), drift), (x.amin(1), peak))


def _edge(z):
    low = z[:, :4, :4].repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = low + z[:, 4:12, :8] * 0.75 + z[:, 12, :1, None] * 0.4
    blur = F.avg_pool2d(img[:, None], 2)[:, 0]
    fine = img[:, 1::2, 1::2] - blur
    gx = (img[:, :, 1:] - img[:, :, :-1]).abs().mean((1, 2))
    target = (
        blur[:, 1, 1],
        fine[:, 1, 1],
        gx,
        blur.mean((1, 2)),
        img.mean(2)[:, 2],
        img.amax((1, 2)),
    )
    return target, (
        (blur.flatten(1), fine.flatten(1)),
        (img.mean(2), img[:, 1::2, 1::2].flatten(1)),
        (img.amax((1, 2))[:, None], gx[:, None]),
    )


def _shape(z):
    img = z[:, :8, :8] + z[:, 8, :1, None]
    img[:, 2:6, 2:6] += z[:, 9, :1, None]
    quad = F.avg_pool2d(img[:, None], 4).flatten(1)
    high = F.max_pool2d(img[:, None], 4).flatten(1)
    core = img[:, 2:6, 2:6].mean((1, 2))
    contrast = img.std((1, 2))
    target = (
        quad[:, 1],
        high[:, 1],
        core - quad.mean(1),
        contrast,
        img.mean(1)[:, 3],
        core,
    )
    return target, (
        (quad, high),
        (img.mean(1), F.avg_pool2d(img[:, None], 4, 4, 2).flatten(1)),
        (core[:, None], contrast[:, None]),
    )


def _tokens(z):
    # iid categorical identities, using a separate noise channel for each feature.
    return (torch.special.ndtr(z) * 16).long().clamp(0, 15)


def _hist(x, weight):
    values = F.one_hot(x, 16).float()
    return (values * weight.unsqueeze(2)).sum(1) / weight.sum(
        1, keepdim=True
    ).clamp_min(0.1)


def _index(tokens, i):
    return tokens.gather(1, i[:, None]).squeeze(1)


def _event(z):
    seq = _tokens(z[:, 0, :12])
    cue = z[:, 1, :12]
    recent = cue[:, -4:]
    target = (
        seq[:, -1],
        _index(seq, cue.argmax(1)),
        _index(seq[:, -4:], recent.argmax(1)),
        seq[:, 0],
        seq[:, 5],
        seq[:, -3],
    )
    return target, (
        (_hist(seq, torch.ones_like(cue)), _hist(seq, cue.softmax(1) * 12)),
        (
            _hist(seq[:, :4], torch.ones_like(recent)),
            _hist(seq[:, -4:], torch.ones_like(recent)),
        ),
        (F.one_hot(seq[:, -1], 16).float(), _hist(seq[:, -4:], recent.softmax(1) * 4)),
    )


def _routes(z):
    seq = _tokens(z[:, 0, :12])
    category = (seq // 4 == seq[:, -1:] // 4).float()
    quality = z[:, 1, :12]
    index = quality.argmax(1)
    target = (
        _index(seq, index),
        _index(seq, (quality + category * 6).argmax(1)),
        seq[:, -2],
        seq[:, 0],
        seq[:, -1],
        seq[:, -3],
    )
    return target, (
        (_hist(seq, quality.softmax(1)), _hist(seq, quality.softmax(1) * category)),
        (F.one_hot(seq[:, 0], 16).float(), F.one_hot(seq[:, -2], 16).float()),
        (
            _hist(seq, category),
            _hist(seq, torch.linspace(0.1, 1, 12).expand_as(quality)),
        ),
    )


def _lookup(z):
    key = z[:, 0, :8].argsort(1)
    symbols = _tokens(z[:, 1, :8])
    query = _tokens(z[:, 2, 0]) % 8
    hit = (key == query[:, None]).float()
    target = (
        _index(symbols, hit.argmax(1)),
        _index(symbols, (hit.argmax(1) + 1) % 8),
        symbols[:, -1],
        symbols[:, 0],
        query,
        symbols[:, 3],
    )
    return target, (
        (_hist(symbols, hit), _hist(symbols.roll(-1, 1), hit)),
        (F.one_hot(symbols[:, 0], 16).float(), F.one_hot(symbols[:, -1], 16).float()),
        (_hist(symbols, torch.ones_like(hit)), F.one_hot(query, 16).float()),
    )


def _scope(z):
    seq = _tokens(z[:, 0, :12])
    pos = (_tokens(z[:, 1, 0]) % 8) + 1
    inside = torch.arange(12)[None, :] >= pos[:, None]
    prev = F.one_hot(seq[:, -2], 16).float()
    target = (
        _index(seq, pos),
        _index(seq, pos - 1),
        seq[:, -2],
        seq[:, -1],
        seq[:, 0],
        seq[:, -3],
    )
    return target, (
        (_hist(seq, inside.float()), F.one_hot(_index(seq, pos), 16).float()),
        (F.one_hot(_index(seq, pos - 1), 16).float(), prev),
        (_hist(seq, (~inside).float()), F.one_hot(seq[:, -1], 16).float()),
    )


ENCODERS = {
    "slate": _slate,
    "match": _match,
    "coverage": _coverage,
    "tails": _tails,
    "count": _count,
    "cloud": _cloud,
    "increments": _increments,
    "period": _period,
    "edge": _edge,
    "shape": _shape,
    "event": _event,
    "routes": _routes,
    "lookup": _lookup,
    "scope": _scope,
}
