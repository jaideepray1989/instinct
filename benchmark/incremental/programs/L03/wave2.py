import torch


def score(trial, domain, family, f):
    inst = domain == 'instruments'
    neural, pop = f['neural'], f['pop']
    fw, recent, reverse = f['forward'], f['recent'], f['reverse']
    graph, day = f['graph'], f['same_day']
    pairs = torch.log1p(0.55 * torch.expm1(fw) + 0.30 * torch.expm1(recent)
                        + 0.30 * torch.expm1(reverse) + 0.23 * torch.expm1(day))
    title = 0.40 * f['title'] + 0.35 * f['title_c'] + 0.25 * f['decay']
    text = 4.3 * title + 1.55 * f['desc_c']
    metadata = (1.15 if inst else 0.65) * f['brand'] + 0.55 * f['category']
    if trial == 4:
        # Increase the learned contribution and temper explicit popularity.
        return (1.0 * neural + 0.31 * pop + 1.28 * pairs
                + 1.45 * graph + text + metadata)
    if trial == 5:
        # Check if pair normalizers penalize frequently reviewed items too much.
        return (0.30 * neural + 0.92 * pop + 1.28 * pairs
                + 1.45 * graph + text + metadata)
    # Emphasize recent directed transitions and the latest product titles.
    local = 0.6 * f['decay'] + 0.2 * f['title_c'] + 0.2 * f['title']
    return (0.48 * neural + 0.40 * pop + 0.88 * pairs + 0.65 * fw
            + 0.53 * recent + 1.05 * graph + 4.35 * local
            + 1.20 * f['desc_c'] + metadata)
