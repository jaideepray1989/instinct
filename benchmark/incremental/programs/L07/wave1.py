import torch


def score(trial, domain, family, f):
    music = domain == "music"
    z = f["neural"]
    z = (z - z.mean(dim=1, keepdim=True)) / z.std(dim=1, keepdim=True).clamp_min(0.05)
    p = f["pop"]
    directed = 0.69 * f["forward"] + 0.31 * f["recent"]
    undirected = 0.57 * f["reverse"] + 0.43 * f["same_day"]
    g = f["graph"]
    title = 0.48 * f["title_c"] + 0.37 * f["title"] + 0.15 * f["decay"]
    detail = f["desc_c"]
    links = (0.65 if music else 1.25) * f["brand"] + (1.1 if music else 0.65) * f["category"]
    text = (3.7 if music else 2.65) * title + (1.75 if music else 1.0) * detail + links
    model = (0.42 if family == "gr" else 0.3) * z
    if trial == 1:
        return model + 0.61*p + 0.78*directed + 0.40*undirected + 0.89*g + text
    if trial == 2:
        return 0.5*model + 0.91*p + 0.57*directed + 0.65*undirected + 1.85*g + 0.40*text
    return 1.1*model + 0.5*p + 0.52*directed + 0.22*undirected + 0.61*g + 1.92*text
