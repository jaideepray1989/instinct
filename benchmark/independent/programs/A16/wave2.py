import torch


def score(trial, domain, family, f):
    music = domain == 'music'
    p, g, a = f['pop'], f['graph'], f['forward']
    r, b, s = f['recent'], f['reverse'], f['same_day']
    t, c, d = f['title'], f['title_c'], f['desc_c']
    tag, brand = f['category'], f['brand']
    z = f['neural'] - f['neural'].mean(1, keepdim=True)
    z = (z / (z.square().mean(1, keepdim=True) + 1.e-6).sqrt()).clamp(-4, 4)
    w = ({'gr': .24, 'slm': .12, 'dnn': .09} if music else
         {'gr': .13, 'slm': .26, 'dnn': .10})[family]
    if trial == 4:
        # Reward evidence from several types of co-review links.
        links = (1.67 if music else 1.26) * g + .49*a + .24*r + .35*b + .32*s
        text = (1.42 if music else 1.55) * t + 1.02*c + .55*d
        return (links + text + (.76 if music else .94)*p + w*z
                + (1.25 if music else .57)*brand + (.58 if music else .72)*tag)

    if trial == 5:
        # Emphasize directed links that survived the short window.
        links = (1.14 if music else .86)*g + .81*a + .50*r + .17*b + .14*s
        text = (.85 if music else 1.30)*t + .78*f['decay'] + 1.17*c + .64*d
        return (links + text + (.74 if music else .96)*p + w*z
                + (1.30 if music else .65)*brand + (.61 if music else .93)*tag)

    # Strong individual matches can matter even if they are diluted by
    # other products in a mixed history. Discount weak semantic matches.
    n = f['length'].clamp(1, 5).sqrt()
    high_title = (c*n - .45).relu()
    high_desc = (d*n - .50).relu()
    text = (.98 if music else 1.22)*t + .80*c + .36*d
    text = text + (1.75 if music else .83)*high_title + .74*high_desc
    meta = ((1.10 if music else .52)*brand.sqrt()
            + (.58 if music else .78)*tag.sqrt())
    # Compress redundant temporal links but preserve complementary evidence.
    links = ((1.48 if music else 1.09)*g + .51*a + .20*r + .29*b + .22*s
             + .18*torch.minimum(a, b))
    return links + text + meta + (.69 if music else .85)*p + .70*w*z
