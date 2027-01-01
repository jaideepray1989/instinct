"""Four held-out populations and eight sources for each architecture question."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = tuple(f"{i:03b}" for i in range(8))
HORIZONS = (0, 2, 4, 8)
DRAWS = 3
REFITS = 24
HISTORY_FITS = 6


@dataclass(frozen=True)
class Stream:
    family: str
    title: str
    task: str
    axes: tuple[str, str, str]
    hypothesis: str
    risk: str

    @property
    def metric(self):
        return {"gr": "ndcg", "slm": "nll"}.get(self.family, "rmse")


STREAMS = {
    "slate": Stream(
        "dnn",
        "Calibrate six competing scores",
        "Predict the relevance of the first candidate from six scores with a shared offset and request-specific scale.",
        (
            "Center before tanh instead of using bounded raw scores",
            "Replace the peak with scale-normalized bounded scores",
            "Replace the scale channel with three bounded pair products",
        ),
        "Centering preserves relative preference when a large offset saturates the scorer.",
        "If the offset predicts absolute relevance, centering can discard useful evidence.",
    ),
    "match": Stream(
        "dnn",
        "Match a query to a candidate",
        "Predict compatibility from two correlated five-dimensional embeddings with varying magnitudes.",
        (
            "Signed instead of absolute differences",
            "Coordinate products instead of sums",
            "Normalized products instead of the two vector magnitudes",
        ),
        "A product path makes coordinate agreement explicit.",
        "Magnitude and the direction of a mismatch can matter even for highly aligned embeddings.",
    ),
    "event": Stream(
        "gr",
        "Retrieve from a changing session",
        "Rank 16 possible next items from twelve plays and a noisy relevance cue per play.",
        (
            "Softmax cue weighting instead of a full uniform histogram",
            "Average the last four instead of the first four items",
            "Cue-weighted last four instead of the last item",
        ),
        "Suppressing low-cue events can isolate the listener’s current intent.",
        "The next item may repeat an early play or the endpoint regardless of the cue.",
    ),
    "routes": Stream(
        "gr",
        "Route retrieval through a category",
        "Rank 16 next items in four categories from twelve interactions with unequal quality.",
        (
            "Restrict quality-weighted votes to the last category",
            "Use the penultimate instead of the first item",
            "Replace category votes with a recency ramp",
        ),
        "Category filtering can focus retrieval when a user returns to the same topic.",
        "Filtering may discard a high-quality item outside the latest category.",
    ),
    "lookup": Stream(
        "slm",
        "Read the value at a queried address",
        "Predict one of 16 symbols from eight distinct keys, their symbols and a query. Records form a ring.",
        (
            "Read the successor instead of the matching symbol",
            "Last instead of first symbol skip",
            "Query identity instead of a bag of symbols",
        ),
        "A shifted readout can align the attended key with its payload.",
        "Moving the address can destroy direct copy behavior when the key already points at its value.",
    ),
    "scope": Stream(
        "slm",
        "Continue a delimited token block",
        "Predict a 16-way continuation from twelve symbols with an observed scope boundary.",
        (
            "Boundary token instead of a suffix average",
            "Penultimate token instead of the token before the boundary",
            "Final token instead of a prefix average",
        ),
        "Reading the boundary exactly can retain a binding lost by averaging.",
        "A wider scope can matter more than one delimiter or a recent token.",
    ),
    "coverage": Stream(
        "tabular",
        "Encode partially observed measurements",
        "Estimate a continuous response from eight signed readings and a binary observation mask.",
        (
            "Rescale zero-filled readings by observed fraction",
            "Use the mask vector instead of a mean with a fixed missing sentinel",
            "Opposite-half differences instead of the maximum",
        ),
        "A mask branch can distinguish missing readings from measurements near zero.",
        "Dividing by coverage can amplify sparse observations and erase the meaning of a total.",
    ),
    "tails": Stream(
        "tabular",
        "Predict a response with extreme readings",
        "Regress a continuous response from six heavy-tailed channels with independent instrument gains.",
        (
            "Signed logarithms instead of hard clipping",
            "Threshold flags instead of mean absolute magnitude",
            "Cyclic neighboring products instead of a peak log channel",
        ),
        "Compression can stabilize a learner that needs local thresholds.",
        "Magnitude in the tail and rare extremes may carry the target.",
    ),
    "count": Stream(
        "sets",
        "Aggregate a variable-size bag",
        "Predict a bag-level quantity from three to fifteen unordered two-channel readings.",
        (
            "Scaled sums instead of channel means",
            "RMS instead of maxima",
            "Expose size instead of the product of the two means",
        ),
        "A sum readout preserves scale when a bag represents accumulated load.",
        "The count may be a nuisance for concentration or dispersion targets.",
    ),
    "cloud": Stream(
        "sets",
        "Summarize a translated point cloud",
        "Estimate a scalar property of twelve unordered 2D coordinates with translation and anisotropic scale.",
        (
            "Channel spread instead of centroid",
            "Centered covariance instead of raw cross moment",
            "Coordinate spans instead of maxima",
        ),
        "Removing translation can recover intrinsic geometry.",
        "The centroid or an absolute extremum may locate the object of interest.",
    ),
    "increments": Stream(
        "temporal",
        "Forecast from a wandering sensor",
        "Forecast a scalar response from sixteen observed sensor levels with a drifting offset.",
        (
            "Successive differences instead of the final fifteen levels",
            "Endpoint instead of total trend",
            "Even-index change average instead of mean absolute change",
        ),
        "An endpoint path can restore level information lost in differencing.",
        "A change target can depend on earlier drift or volatility rather than the endpoint.",
    ),
    "period": Stream(
        "temporal",
        "Pool three noisy cycles",
        "Forecast a scalar from three aligned cycles of eight readings, with drift across cycles.",
        (
            "Mean cycle instead of the latest cycle",
            "Last-minus-first phase vector instead of three cycle means",
            "Phase maxima instead of minima",
        ),
        "Phase averaging can remove independent observation noise.",
        "A shift in the most recent cycle or a one-sided excursion can be predictive.",
    ),
    "edge": Stream(
        "vision",
        "Recover local detail from a noisy tile",
        "Regress a patch response from a single 8 by 8 tile with coarse two-pixel blocks, fine detail and brightness shifts.",
        (
            "Subpixel residuals instead of average pooling",
            "Subsampled pixels instead of row averages",
            "Mean horizontal edge strength instead of maximum intensity",
        ),
        "Fine residuals can isolate local detail from illumination.",
        "Residuals remove coarse intensity and may transmit noise.",
    ),
    "shape": Stream(
        "vision",
        "Read a low-resolution foreground",
        "Estimate foreground response from an 8 by 8 field with a centrally shifted patch and global exposure variation.",
        (
            "Quadrant max instead of average pooling",
            "Padded spatial pooling instead of column means",
            "Global contrast instead of center intensity",
        ),
        "Peak pooling can preserve a sparse foreground response.",
        "A bright background outlier can dominate the maximum and obscure a broad patch.",
    ),
}


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def spec():
    return json.loads((ROOT / "cohorts.json").read_text())


def target_id(stream, domain):
    return f"{STREAMS[stream].family}.{stream}.{digest([stream, domain])[:8]}"


def tasks():
    return {
        target_id(s, i): (s, i) for s, item in spec().items() for i in item["targets"]
    }
