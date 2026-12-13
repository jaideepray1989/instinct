import torch


def score(trial, domain, family, f):
    n = f['neural']
    n = ((n - n.mean(1, keepdim=True)) / n.std(1, keepdim=True).clamp_min(.05)).clamp(-3, 3)
    p = f['pop']
    forward, recent, reverse = f['forward'], f['recent'], f['reverse']
    graph, together = f['graph'], f['same_day']
    title = .48*f['title_c'] + .24*f['title'] + .18*f['decay'] + .10*f['desc_c']
    category, brand = f['category'], f['brand']
    if domain == 'music':
        if trial == 4:
            sequence = .85*forward + .72*recent
            return (.10*n + p + sequence + .18*reverse + .83*graph +
                    .055*together + .97*title + .2*category + .42*brand)
        if trial == 5:
            pair = .44*forward + .44*recent + .45*reverse + 2.35*graph + .23*together
            return .08*n + .85*p + pair + .60*title + .20*category + .40*brand
        # Discount weak links by mixing a null transition mass into each signal.
        pair = torch.log1p(.26*forward.expm1() + .22*recent.expm1() +
                           .10*reverse.expm1() + .04*together.expm1())
        return (.12*n + 1.12*p + 1.87*pair + 1.48*graph +
                1.65*title + .15*category + .55*brand)

    if trial == 4:
        pair = .23*forward + .17*recent + .18*reverse + .12*together + .82*graph
        return .14*n + 1.22*p + pair + 3.48*title + 1.05*category + 1.2*brand
    if trial == 5:
        pair = .22*forward + .23*recent + .31*reverse + 1.22*graph + .08*together
        return .10*n + .94*p + pair + 1.24*title + 1.85*category + 1.65*brand
    seq = .5*forward + .5*recent
    pair = .49*seq + .16*reverse + 1.04*graph + .17*together
    fit = 1.6*f['title_c'] + 1.15*f['decay'] + .58*f['desc_c']
    return (.48 if family == 'slm' else .28)*n + .79*p + pair + fit + .83*category + .75*brand
