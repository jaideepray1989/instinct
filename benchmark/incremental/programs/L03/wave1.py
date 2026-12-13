import torch


def score(trial, domain, family, f):
    inst = domain == 'instruments'
    neural, pop = f['neural'], f['pop']
    fw, recent, reverse = f['forward'], f['recent'], f['reverse']
    graph, day = f['graph'], f['same_day']
    # Combine evidence on the count scale so a single edge isn't
    # automatically multiplied by its presence in overlapping windows.
    pairs = torch.log1p(0.55 * torch.expm1(fw) + 0.30 * torch.expm1(recent)
                        + 0.30 * torch.expm1(reverse) + 0.23 * torch.expm1(day))
    title = 0.40 * f['title'] + 0.35 * f['title_c'] + 0.25 * f['decay']
    text = 4.3 * title + 1.55 * f['desc_c']
    metadata = (1.15 if inst else 0.65) * f['brand'] + 0.55 * f['category']
    if trial == 1:
        return (0.50 * neural + 0.46 * pop + 1.28 * pairs
                + 1.45 * graph + text + metadata)
    if trial == 2:
        # Test the all-history graph as the dominant neighbor signal.
        return (0.15 * neural + 0.63 * pop + 0.60 * pairs + 2.90 * graph
                + 0.28 * fw + 0.42 * (text + metadata))
    # Larger weight for semantic and explicit product matches.
    return (0.35 * neural + 0.32 * pop + 0.85 * pairs + 0.85 * graph
            + 1.65 * text + 1.65 * metadata)
