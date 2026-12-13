import torch


def score(trial, domain, family, f):
    fw = torch.expm1(f['forward'])
    rev = torch.expm1(f['reverse'])
    recent = torch.expm1(f['recent'])
    tied = torch.expm1(f['same_day'])
    shared = torch.expm1(f['graph'])
    pair = 0.70*fw + 0.3*recent + 0.42*rev + 0.28*tied + 7.5*shared
    music = domain == 'music'
    if trial == 4:
        # Recheck domain-specific description evidence on the best mixture.
        return (1.85*torch.log1p(pair) + 0.48*f['neural'] + 0.75*f['pop']
                + 3.3*f['title'] + 1.7*f['title_c']
                + (4.6 if music else 0.0)*f['desc_c'])
    if music:
        gr = family == 'gr'
        if trial == 5:
            # Trust directional pairs, with a smaller weight on item frequency.
            edges = 0.85*fw + 0.4*recent + 0.22*rev + 0.10*tied + 3.2*shared
            return (2.45*torch.log1p(edges) + (0.95 if gr else 0.20)*f['neural']
                    + (0.28 if gr else 0.43)*f['pop'] + 3.7*f['title']
                    + 1.45*f['title_c'] + 3.65*f['desc_c'])
        # Use longer-range neighborhoods, reducing contributions from
        # individual high-degree reviewers. Increase the weight of rare ties.
        edges = 0.50*fw + 0.22*recent + 0.45*rev + 0.40*tied + 23.0*shared
        return (2.2*torch.log1p(edges) + (0.65 if gr else 0.10)*f['neural']
                + 0.37*f['pop'] + 2.4*f['title'] + 2.1*f['title_c']
                + 4.3*f['desc_c'] + 0.45*f['category'])
    if trial == 5:
        # Probe stronger item frequency and less lexical similarity.
        return (1.65*torch.log1p(pair) + 0.25*f['neural'] + 1.35*f['pop']
                + 1.9*f['title'] + 1.45*f['title_c'] + 0.6*f['brand'])
    # Model complementary products that share reviewers but not words.
    edges = 0.55*fw + 0.34*recent + 0.52*rev + 0.32*tied + 20.0*shared
    return (2.05*torch.log1p(edges) + 0.45*f['neural'] + 1.03*f['pop']
            + 1.2*f['decay'] + 0.95*f['title_c'] + 0.6*f['category'])
