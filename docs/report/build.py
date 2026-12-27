"""Typeset the v0.6.0 report using ReportLab 4.4.9. Run from the repository root."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

PAPER = Path(__file__).resolve().parents[1] / "instinct-report.pdf"
NAVY, INK, GREEN, MUTED, HAIR, PALE = map(
    colors.HexColor, ["#122E45", "#182A35", "#00695F", "#486071", "#B4C9CC", "#EAF4F2"]
)
SANS, BOLD, ROMAN = "Sans-Regular", "Sans-Bold", "Serif-Regular"


def fonts():
    directory = Path("/usr/share/fonts/truetype/liberation")
    for family in ["Serif", "Sans", "Mono"]:
        for face in ["Regular", "Bold", "Italic", "BoldItalic"]:
            name = f"{family}-{face}"
            pdfmetrics.registerFont(TTFont(name, directory / f"Liberation{name}.ttf"))
        pdfmetrics.registerFontFamily(
            f"{family}-Regular",
            normal=f"{family}-Regular",
            bold=f"{family}-Bold",
            italic=f"{family}-Italic",
            boldItalic=f"{family}-BoldItalic",
        )


L, R, W, COL = 48, 317, 516, 247
BASE = "https://github.com/jaideepray1989/instinct/blob/v0.6.0/"


def text(x, y, label, size=9, font=SANS, ink=INK, right=False):
    pdf.setFillColor(ink)
    pdf.setFont(font, size)
    put = pdf.drawRightString if right else pdf.drawString
    put(x, 792 - y, label)


def line(x, y, x2, y2, color=HAIR, width=0.65):
    pdf.setStrokeColor(color)
    pdf.setLineWidth(width)
    pdf.line(x, 792 - y, x2, 792 - y2)


def block(x, y, w, h, ink=PALE):
    pdf.setFillColor(ink)
    pdf.rect(x, 792 - y - h, w, h, stroke=0, fill=1)


def para(x, y, body, w=COL, size=11.0, leading=14.2, font=ROMAN, ink=INK):
    p = Paragraph(
        body,
        ParagraphStyle(
            "plain", fontName=font, fontSize=size, leading=leading, textColor=ink
        ),
    )
    _, height = p.wrap(w, 770)
    p.drawOn(pdf, x, 792 - y - height)
    return y + height


def section(x, y, name):
    text(x, y + 12, name, 13.1, BOLD, NAVY)
    return y + 20


def column(x, y, entries):
    for entry in entries:
        if entry.startswith("#"):
            y = section(x, y + 3, entry[1:])
        else:
            y = para(x, y, entry) + 7
    return y - 7


def check(bottom, limit=740):
    if bottom > limit:
        raise ValueError(f"Text exceeds page boundary by {bottom - limit:.1f} points")


def running(number, title):
    pdf.bookmarkPage(str(number))
    pdf.addOutlineEntry(title, str(number))
    text(L, 33, "INSTINCT    /    TECHNICAL REPORT", 8.2, BOLD, GREEN)
    text(564, 33, title.upper(), 8.2, BOLD, MUTED, True)
    line(L, 42, 564, 42)
    line(L, 748, 564, 748)
    text(
        L,
        764,
        "Instinct contributors     /     v0.6.0     /     27 December 2026",
        8.3,
        SANS,
        MUTED,
    )
    text(564, 764, f"{number}   /   3", 8.3, BOLD, GREEN, True)


def table(y, cols, data, highlight, step=19):
    for row, values in enumerate(data):
        if row in (0, highlight):
            block(L, y, W, step, NAVY if not row else PALE)
        else:
            line(L, y + step, 564, y + step)
        for j, (x, label) in enumerate(zip(cols, values, strict=True)):
            text(
                x,
                y + step / 2 + 3,
                label,
                9.1,
                BOLD if row in (0, highlight) else SANS,
                colors.white if not row else GREEN if row == highlight else INK,
                j > 0,
            )
        y += step
    return y


def introduction():
    running(1, "Benchmark design")
    text(L, 84, "Instinct: A benchmark for ML architecture", 25, "Serif-Bold", NAVY)
    text(L, 112, "research agents", 25, "Serif-Bold", NAVY)
    text(L, 135, "Instinct contributors", 10.8, BOLD, GREEN)
    text(
        564, 135, "Systems and evaluation   /   Software report", 9.2, SANS, MUTED, True
    )
    line(L, 148, 564, 148)
    y = para(
        L,
        160,
        "<b>Abstract.</b> A research agent has a limited number of chances to improve an architecture. "
        "How often does a suggestion drawn from past experiments justify spending one of those chances? "
        "Instinct separates model selection on public validation data from paired evaluation on held-out workloads. "
        "We study six selection policies on 50 tasks and 175 retained research plans. A conservative memory policy "
        "beat the draft it replaced in 65 of 115 matched decisions. None of its 134 replacements earned a practical "
        "gain over the current validation leader. The policies disagreed on confirmation for just one task. "
        "We describe how to distinguish a better draft from a better model and how to reproduce the distinction.",
        W,
        11.1,
        14,
    )
    top = y + 14
    line(L, top, 564, top)
    a = column(
        L,
        top + 12,
        [
            "#1   What is an experiment worth?",
            "A useful architecture edit must improve on a model that already works. A policy that retrieves prior successes can look effective if its alternative beats a weak draft. The opportunity cost is larger when another edit in the same session has already established a strong incumbent.",
            "Instinct evaluates two decisions separately. In AutoResearch, an agent changes a model, trains it under a budget and commits to a final choice. In Research Proposals, it ranks ideas against a historical record. Only the first evaluation measures a trained model.",
            "#2   Benchmark tasks",
            "The six training suites contain 240 tasks [1]. They combine controlled synthetic problems with tasks based on existing datasets and search features. Small CPU models make paired refits practical.",
        ],
    )
    b = column(
        R,
        top + 12,
        [
            "#3   Hard Discovery protocol",
            "The evaluator supplies a starter and a stronger incumbent. The agent spends six edits in three pairs. It sees two validation fits per edit. An invalid or duplicate attempt uses a slot. The evaluator locks the best eligible choice before opening the test workloads. Retaining the incumbent earns zero points.",
            "<b>Confirmation.</b> Validation and each of two held-out workloads must independently clear the practical margin. It is a 3% relative reduction in negative log likelihood or root mean squared error (RMSE), or a 0.005 absolute gain in NDCG@10. Each workload also requires wins on at least two of three matched training seeds. A severe regression on any refit disqualifies the edit [1].",
            "<b>Support.</b> The stricter flag requires the lower bound of a paired 95% Student interval to reach the margin on each workload. With three seeds, this criterion is sensitive to training variation.",
            "<b>Magnitude.</b> For incumbent and selected errors <i>a</i> and <i>b</i>, a workload scores 100 × (<i>a</i> − <i>b</i>) / max(<i>a</i>, <i>b</i>, 10<super>−9</super>). Retrieval uses 1 − NDCG as error. The weaker workload determines the score. A severe regression earns −100.",
            "<b>Proposals.</b> The historical collection contains 178 cases. We report the 175 also evaluated in the original study. A hit means at least one idea matched a documented winner. A new idea can miss even if it would work in practice.",
        ],
    )
    text(L, a + 19, "Table 1. Training suites in the full checkout", 9.3, BOLD, GREEN)
    for i, (suite, count, goal) in enumerate(
        [
            ("Architecture Search", "20", "Edit a starter"),
            ("Transfer", "50", "Generalize to a shift"),
            ("Plateau", "30", "Resume a stalled search"),
            ("Diagnosis", "50", "Test a predicted cause"),
            ("Hard Discovery", "50", "Beat an incumbent"),
            ("Interactions", "40", "Predict a joint effect"),
        ]
    ):
        v = a + 28 + 18 * i
        line(L, v, L + COL, v)
        text(L, v + 12, suite, 8.65, BOLD, NAVY)
        text(L + 104, v + 12, count, 8.65, SANS, GREEN, True)
        text(L + 115, v + 12, goal, 8.65)
    check(max(a + 137, b))
    pdf.showPage()


def results():
    running(2, "Memory policies")
    text(L, 76, "4   Can memory improve the next experiment?", 18, "Serif-Bold", NAVY)
    y = para(
        L,
        89,
        "We held the GPT-6.3 Astra Max proposal scripts fixed and changed how each policy chose the next edit. "
        "The scripts adapt to validation feedback. Identical programs share measurements. The study evaluates selection "
        "with a shared set of generators. The scripts ran without per-edit model calls [2].",
        W,
    )
    text(
        L,
        y + 21,
        "Table 2. Unified selection across five orders of the same 50 tasks and 175 plans",
        10,
        BOLD,
        GREEN,
    )
    y = table(
        y + 31,
        [L + 8, 257, 335, 403, 473, 554],
        [
            ["Policy", "Confirmed", "Supported", "Points", "Five ideas", "Up to six"],
            ["Plain Astra Max", "30.0", "10.0", "11.564", "119.0", "119.0"],
            ["Evidence gate", "29.8", "10.0", "11.375", "119.8", "120.8"],
            ["Contextual utility", "29.8", "10.0", "11.375", "120.0", "121.0"],
            ["Unified selection", "29.0", "10.0", "11.426", "120.0", "120.0"],
            ["Unified with uncertainty", "29.2", "10.0", "11.471", "120.0", "120.0"],
            ["Unified with exploration", "29.0", "10.0", "11.381", "119.8", "120.0"],
        ],
        1,
    )
    y = para(
        L,
        y + 8,
        "Cells show means over orders. Confirmed and supported counts are per 50 tasks. Points average over all tasks. "
        "The final columns count plans with a winner after replacing the fifth idea or appending an optional sixth.",
        W,
        9.1,
        11.6,
        SANS,
        MUTED,
    )
    a = column(
        L,
        y + 13,
        [
            "#4.1   Decision rules",
            "After a pair stalls, the second slot in the next pair can go to an alternative. Evidence gating requires a compatible source and checks for contradictory evidence. Contextual utility also uses the outcomes of earlier edits in related tasks.",
            "Unified selection scores both the draft and its challenger using evidence strength plus 0.25 times estimated utility. The uncertainty variant requires a larger advantage when it has few related observations. Exploration gives a near-tied alternative a seeded 20% chance. The scores express preferences, without a probability interpretation.",
            "#4.2   Shared computation",
            "Six policies and five task orders produced 1,500 sessions. The 9,000 edit slots contained 419 distinct task and edit pairs. After selection, the evaluator refit 118 distinct task and program pairs, including incumbents, for 708 held-out measurements.",
            "Every order began with an empty ledger. Repeating tasks measures sensitivity to order. It does not increase the number of distinct tasks.",
        ],
    )
    b = column(
        R,
        y + 13,
        [
            "#4.3   One task separates the policies",
            "On outlier rejection, median rank pooling cut RMSE by 3.15% on validation and 4.73% and 6.19% on the two test workloads. Soft rank pooling cleared both test margins but reached only 2.48% on validation. Plain Max kept median pooling in all five orders. Uncertainty kept it once.",
            "All six policies agreed on confirmation for the other 49 tasks in every order. A difference concentrated in one problem gives little evidence of a general advantage.",
            "#4.4   Why coverage barely moved",
            "The first five ideas covered 119 plans. Only two of the remaining 56 had a documented winner in the reserve pool. Even a perfect selector could recover at most those two misses. Contextual utility recovered both when it could append a sixth idea.",
            "Replacing the fifth idea cost contextual utility an existing winner on one plan. Retaining all original ideas protected that win, at a cost of 119.8 additional ideas per 175 plans on average. The two budgets answer different questions.",
        ],
    )
    check(max(a, b))
    pdf.showPage()


def example():
    running(3, "Architecture example and interpretation")
    text(
        L,
        76,
        "5   A model that learned to scale demand by capacity",
        18,
        "Serif-Bold",
        NAVY,
    )
    y = para(
        L,
        89,
        "In a separate Astra High calibration, a tabular task asked the researcher to predict normalized load under a 20% increase in input scale. "
        "The synthetic signal divides demand by one plus capacity. The incumbent learned weights across four panels. "
        "Proposal F used only the demand and capacity panels and learned a multiplicative interaction [3].",
        W,
    )
    y += 13
    block(L, y, W, 83)
    for i, (name, operation) in enumerate(
        [("Demand", "5 summaries"), ("Capacity", "20 reciprocal features")]
    ):
        t = y + 21 + 27 * i
        text(L + 12, t, name, 9.4, BOLD, NAVY)
        text(L + 71, t, operation, 9.3)
        line(223, t - 3, 244, t - 3, GREEN, 1)
        text(252, t, "48 learned features", 9.3, BOLD, GREEN)
        line(345, t - 3, 356, y + 31, GREEN, 1)
    text(363, y + 38, "×", 19, BOLD, GREEN)
    line(381, y + 31, 400, y + 31, GREEN, 1)
    text(409, y + 27, "48 products", 9.4, BOLD, NAVY)
    text(409, y + 41, "+ 24 additive features", 9.3)
    text(
        L + 12,
        y + 69,
        "A linear layer maps the resulting 72 features to one prediction. The model has 1,633 parameters and four fixed offsets.",
        8.9,
        SANS,
        MUTED,
    )
    text(
        L,
        y + 102,
        "Figure 1. The two projections let capacity modulate the demand signal.",
        9.6,
        BOLD,
        GREEN,
    )
    text(
        L,
        y + 128,
        "Table 3. Mean RMSE on normalized load. Lower values are better.",
        9.6,
        BOLD,
        GREEN,
    )
    y = table(
        y + 137,
        [L + 8, 316, 403, 478, 554],
        [
            ["Model", "Validation", "Workload 1", "Workload 2", "Seed wins"],
            [
                "Incumbent, learned panel weights",
                "0.066034",
                "0.086880",
                "0.080982",
                "—",
            ],
            [
                "B, learned division across panels",
                "0.066610",
                "0.083350",
                "0.088772",
                "—",
            ],
            [
                "F, learned demand × capacity features",
                "0.048646",
                "0.055956",
                "0.057729",
                "6 of 6",
            ],
        ],
        3,
    )
    y = para(
        L,
        y + 7,
        "Validation used two seeds. Each held-out workload used three matched refits. The highlighted edit reduced RMSE by 35.59% and 28.71%, passed both interval tests and scored +28.71 points. Seed wins compare F with the incumbent.",
        W,
        9,
        11.5,
        SANS,
        MUTED,
    )
    a = column(
        L,
        y + 12,
        [
            "#6   What the comparisons show",
            "F came from a two-proposal shortlist. The original researcher saw the starter. The evaluator later scored those selections against a stronger incumbent. This selected success changed input selection, feature interactions and parameter count together. It cannot isolate the effect of any one component.",
            "A separate four-policy study found 27 confirmations for complementary generation and 25 for plain Max. The paired 95% interval for the difference ran from 0 to 10 percentage points [4]. Another study found 27.6 for each utility variant, including the shuffled control [5].",
            "Different test workloads and generators make cross-study rankings misleading. Compare policies within each study, and report inference costs as well as the edit budget.",
        ],
    )
    b = column(
        R,
        y + 12,
        [
            "#7   Reproduction and limits",
            "A better alternative should clear the current leader. The uncertainty policy beat the displaced draft by any amount in 65 of 115 matched comparisons. None of the 134 replacements improved on both seeds and reached the practical margin against the leader entering the pair.",
            "Run the commands below from the extracted kit. The first checks recorded tables. The next two require the CPU environment. They retrain the public example and replay its held-out measurements, respectively. Private workloads are withheld.",
        ],
    )
    block(R, b + 9, COL, 52)
    for i, opt in enumerate(
        [
            "scripts.leaderboard --check",
            "examples.architecture_example --train",
            "examples.architecture_example",
        ]
    ):
        text(R + 7, b + 23 + i * 14, "python -m " + opt, 8.25, "Mono-Regular", NAVY)
    check(max(a, b + 61), 683)
    line(L, 690, 564, 690)
    text(L, 704, "Evidence and implementation", 9.3, BOLD, GREEN)
    for x, yy, label, path in [
        (L, 720, "[1] Task protocol and scoring", "benchmark/autoresearch/SCORING.md"),
        (212, 720, "[2] Unified selection", "results/unified/README.md"),
        (378, 720, "[3] Model and paired refits", "docs/architecture-example.md"),
        (L, 735, "[4] Complementary generation", "results/complementary/README.md"),
        (212, 735, "[5] Utility ranking", "results/utility/README.md"),
        (378, 735, "Software citation and version", "CITATION.cff"),
    ]:
        text(x, yy, label, 8.9, SANS, GREEN)
        pdf.linkURL(BASE + path, (x, 792 - yy - 2, x + 155, 792 - yy + 9), relative=0)
    pdf.showPage()


if __name__ == "__main__":
    fonts()
    pdf = Canvas(str(PAPER), pagesize=(612, 792), invariant=1)
    pdf.setTitle("Instinct: A benchmark for ML architecture research agents")
    pdf.setAuthor("Instinct contributors")
    pdf.setSubject("Experiment selection, architecture edits and paired evaluation")
    introduction()
    results()
    example()
    pdf.save()
