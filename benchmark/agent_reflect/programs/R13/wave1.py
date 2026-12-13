import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    neural = f['neural']
    forward = f['forward']
    graph = f['graph']
    recent = f['recent']
    reverse = f['reverse']
    day = f['same_day']
    title = f['title']
    tc = f['title_c']
    dc = f['desc_c']
    category = f['category']
    brand = f['brand']
    pop = f['pop']
    if trial == 1:
        # Discount overlap between the graph and directed pairs.
        return (neural + .85 * forward + .17 * recent + .42 * reverse
                + 1.35 * graph + .13 * day + 5 * title + .30 * pop)
    # A low-degree reviewer provides stronger evidence for a pair.
    shared = .42 * forward + .26 * reverse + .10 * recent + 1.20 * graph + .09 * day
    if trial == 2:
        content = ((1.4 * title + 1.5 * tc + 2.5 * dc + 1.2 * category + 1.8 * brand)
                   if music else
                   (.9 * title + .9 * tc + .7 * dc + .45 * category + .8 * brand))
        return .48 * neural + .72 * pop + shared + content
    content = ((3.0 * title + 3.2 * tc + 4.2 * dc + 2.0 * category + 2.4 * brand)
               if music else
               (2.8 * title + 2.1 * tc + 1.8 * dc + .95 * category + 1.4 * brand))
    return .75 * neural + .64 * pop + .59 * shared + content
