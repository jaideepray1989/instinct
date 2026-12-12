"""Generate a compact comparison of validation progress and paired test differences."""
import csv
from html import escape
import math
from pathlib import Path

from analyze import ARMS, OUT


def read(file):
    with (OUT/file).open() as fp:
        return list(csv.DictReader(fp))


def main():
    navy, grey, grid = "#172d48", "#526679", "#dfe7ed"
    colors = ["#203c63", "#aa520a", "#8052af", "#007768"]
    labels = ["No KB", "Raw files", "Graph", "Graph + outcomes"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1230" height="486" viewBox="0 0 1230 486">',
           '<title>Native coding agents on recommendation tasks</title>',
           '<rect width="1230" height="486" fill="white"/>',
           '<g font-family="Arial, Liberation Sans, sans-serif">']

    def txt(x, y, text, size=14, fill=navy, bold=False, align="start"):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(text)}</text>')

    def line(x1, y1, x2, y2, color=grid, width=1, attr=""):
        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                   f'stroke="{color}" stroke-width="{width}" {attr}/>')

    def dot(x, y, color, radius):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')

    txt(28, 36, "Search progress", 22, bold=True)
    txt(28, 62, "Best validation NDCG@10 by trial, averaged over 45 task runs per condition", 15, grey)
    txt(643, 36, "Held-out ranking quality", 22, bold=True)
    txt(643, 62, "Test NDCG@10 change versus no-KB agents after 20 trials", 15, grey)
    line(617, 27, 617, 450)
    curves = read("curves.csv")
    values = [[float(r["mean_best"]) for r in curves if r["arm"] == a] for a in ARMS]
    low = math.floor(100 * min(min(v[1:]) for v in values))/100
    high = math.ceil(100 * max(max(v) for v in values))/100
    xx = lambda i: 85 + 27*(i-2)
    yy = lambda val: 375 - 237*(val-low)/(high-low)
    tick = .01 if high-low < .071 else .02
    for i in range(round((high-low)/tick)+1):
        v = low + tick*i
        line(85, yy(v), xx(20), yy(v))
        txt(73, yy(v)+5, f"{v:.2f}", 13, grey, align="end")
    for i in (2, 5, 10, 15, 20):
        txt(xx(i), 399, str(i), 14, grey, align="middle")
    for j, (c, v) in enumerate(zip(colors, values)):
        k = [35, 196, 319, 428][j]
        line(k, 98, k+19, 98, c, 3)
        txt(k+25, 103, labels[j], 14, c, True)
        points = " ".join(f"{xx(i):.2f},{yy(v[i-1]):.2f}" for i in range(2, 21))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="2.8" '
                   'stroke-linejoin="round"/>')
        for i in (5, 10, 15, 20):
            dot(xx(i), yy(v[i-1]), c, 3.8)
    txt(320, 429, "Trial number", 15, navy, True, "middle")
    txt(320, 455, f"Trial 1 used the same starter for all arms, with mean {values[0][0]:.5f}.",
        13, grey, align="middle")
    effects = read("run_effects.csv")
    pairs = read("paired.csv")
    records = []
    for j in (1, 2, 3):
        tag = ARMS[j]+"-control"
        row = next(r for r in effects if r["contrast"] == tag and r["metric"] == "ndcg")
        points = [float(row[f"run{r+1}"]) for r in range(5)]
        agg = next(r for r in pairs if r["contrast"] == tag and r["metric"] == "ndcg"
                   and r["model"] == r["domain"] == "all")
        records.append((points, [float(agg[k]) for k in ("absolute", "lo", "hi")]))
    mn = min(-.001, min(min(x+y) for x, y in records))
    mx = max(.001, max(max(x+y) for x, y in records))
    tick = .002 if mx - mn < .012 else .005
    left, right = math.floor(mn/tick), math.ceil(mx/tick)
    xval = lambda t: 795 + 319*(t/tick-left)/(right-left)
    for x in range(left, right+1):
        v = xval(x*tick)
        line(v, 126, v, 375, grey if x == 0 else grid, 1.4 if x == 0 else 1)
        txt(v, 399, f"{x*tick:+.3f}" if x else "0", 12, grey, align="middle")
    for j, (points, (central, lo, hi)) in enumerate(records, 1):
        c, y = colors[j], 167+(j-1)*82
        txt(648, y+4, labels[j], 15, c, True)
        line(xval(lo), y, xval(hi), y, c, 2.5)
        for v in [lo, hi]:
            line(xval(v), y-5, xval(v), y+5, c, 2)
        dot(xval(central), y, c, 6)
        for i, v in enumerate(points):
            dot(xval(v), y-11-i*5.5, grey, 3)
        txt(1212, y+4, f"{central:+.5f}", 14, c, True, "end")
    txt((xval(0)+795)/2, 102, "Lower", 14, grey, align="middle")
    txt((xval(0)+1114)/2, 102, "Higher", 14, grey, align="middle")
    txt(926, 429, "Five paired runs per condition", 15, navy, True, "middle")
    txt(926, 455, "Small dots show runs. Bars show paired 95% bootstrap intervals.", 13, grey, align="middle")
    (OUT/"comparison.svg").write_text("\n".join(svg+["</g>", "</svg>"])+"\n")


if __name__ == "__main__":
    main()
