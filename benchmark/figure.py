"""Draw the two primary comparisons as a small dependency-free SVG."""
from html import escape
from statistics import mean

from analyze import OUT, read


def main():
    ink, muted, grid = "#122b43", "#475d71", "#dce6ec"
    teal, blue, grey = "#007769", "#3458b1", "#8795a6"
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 432" width="1140" height="432">',
                '<title>Matched recommendation search and held-out ranking quality</title>',
                '<rect width="1140" height="432" fill="white"/>',
                '<g font-family="Arial, Liberation Sans, sans-serif" fill="#122b43">']

    def text(x, y, label, size=14, fill=ink, bold=False, align="start"):
        elements.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
                        f'font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(label)}</text>')

    def line(x1, y1, x2, y2, stroke=grid, width=1, dash=""):
        elements.append(f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1}" y2="{y2}" '
                        f'stroke="{stroke}" stroke-width="{width}" {dash}/>')

    def dot(x, y, fill, r=5):
        elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}"/>')

    text(28, 37, "How fast did search improve?", 21, bold=True)
    text(28, 62, "Best validation NDCG@10 so far, averaged over nine tasks", 14, muted)
    text(597, 37, "Did the selected models rank better?", 21, bold=True)
    text(597, 62, "Test NDCG@10 difference after eight trials, KB minus no KB", 14, muted)
    line(564, 24, 564, 396)
    curves = read("search_curve.csv")

    def x(i):
        return 86 + (i - 1) * 29

    def y(score):
        return round(342 - (score - .034)*13100, 2)

    for v in [.034, .038, .042, .046, .050]:
        line(x(1), y(v), x(16), y(v))
        text(75, y(v)+5, f"{v:.3f}", 13, muted, align="end")
    for i in [1, 4, 8, 12, 16]:
        text(x(i), 366, str(i), 13, ink if i == 8 else muted, i == 8, "middle")
    line(x(8), 106, x(8), 344, muted, 1, 'stroke-dasharray="3 4"')
    for a, color, label, pos in [("random", grey, "Random", 346), ("no_kb", blue, "No KB", 97),
                                  ("kb", teal, "KB", 236)]:
        line(pos, 90, pos+24, 90, color, 3)
        text(pos+32, 95, label, 14, color, True)
        seq = [mean(float(r["best_val"]) for r in curves if r["arm"] == a and int(r["trial"]) == i)
               for i in range(1, 17)]
        points = " ".join(f"{x(i)},{y(v)}" for i, v in enumerate(seq, 1))
        dash = 'stroke-dasharray="5 4"' if a == "random" else ""
        elements.append(f'<polyline points="{points}" stroke="{color}" fill="none" '
                        f'stroke-linejoin="round" stroke-width="2.7" {dash}/>')
        if a != "random":
            dot(x(8), y(seq[7]), color, 4)
    text(303, 396, "Recipes evaluated", 14, muted, align="middle")
    paired = read("paired.csv")

    def xpos(v):
        return 944 + v * 67000

    for j in [-3, -2, -1, 0, 1]:
        xx = xpos(j/1000)
        line(xx, 118, xx, 341, muted if j == 0 else grid, 1.4 if j == 0 else 1)
        text(xx, 366, f"{j/1000:+.3f}" if j else "0", 13, muted, align="middle")
    text(734, 96, "Favors no KB", 13, blue, True)
    text(963, 96, "Favors KB", 13, teal, True)
    for j, (m, label) in enumerate([("gr", "GR"), ("slm", "SLM"), ("dnn", "DNN"), ("all", "Overall")]):
        r = next(row for row in paired if row["domain"] == "all" and row["contrast"] == "kb-no_kb"
                 and row["metric"] == "ndcg" and row["model"] == m)
        mid, lo, hi = [float(r[k]) for k in ("delta", "lo", "hi")]
        yy, color = 145 + 56*j, ink if m == "all" else blue if hi < 0 else muted
        text(599, yy+5, label, 16, ink, m == "all")
        line(xpos(lo), yy, xpos(hi), yy, color, 2.5)
        for lim in [lo, hi]:
            line(xpos(lim), yy-5, xpos(lim), yy+5, color, 2)
        dot(xpos(mid), yy, color, 6)
        text(1111, yy+5, f"{mid:+.5f}", 15, color, m == "all", "end")
    text(850, 396, "Paired 95% intervals for these tasks", 14, muted, align="middle")
    (OUT / "comparison.svg").write_text("\n".join(elements + ["</g>", "</svg>"]) + "\n")


if __name__ == "__main__":
    main()
