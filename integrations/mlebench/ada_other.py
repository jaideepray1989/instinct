"""CPU models for Ada's text normalization, document and audio experiments."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.io import wavfile
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _compare(choices, reason, search, assess, predict):
    starter = {key: values[-1] for key, values in choices.items()}
    best = search(choices, reason, assess)
    return predict(best), predict(starter)


def _language(public, seed, search, language):
    train = pd.read_csv(
        public / f"{language}_train.csv.zip",
        nrows=100_000,
        dtype=str,
        keep_default_na=False,
    )
    # Keep every token of a sentence on the same side of the validation split.
    _, held = train_test_split(
        train.sentence_id.unique(), test_size=0.2, random_state=seed
    )
    mask = train.sentence_id.isin(held)
    fit, valid = train[~mask], train[mask]

    def normalize(frame, query, config):
        def lookup(key, wanted):
            counts = frame.groupby([key.rename("key"), "after"], sort=False).size()
            winners = counts[counts >= int(config["support"])].reset_index(name="n")
            table = winners.sort_values(
                "n", ascending=False, kind="stable"
            ).drop_duplicates("key")
            return wanted.map(table.set_index("key").after)

        result = lookup(frame.before, query.before)
        if config["context"] != "token":

            def adjacent(rows):
                offset = 1 if config["context"] == "left" else -1
                other = rows.groupby("sentence_id", sort=False).before.shift(
                    offset, fill_value=""
                )
                return rows.before + "\x1f" + other

            result = lookup(adjacent(frame), adjacent(query)).fillna(result)
        if config["fallback"] == "casefold":
            key = query.before.str.casefold()
            folded = lookup(frame.before.str.casefold(), key)
            result = result.fillna(folded.where(folded.str.casefold() != key))
        return result.fillna(query.before)

    def assess(config):
        return float((normalize(fit, valid, config) != valid.after).mean())

    def predict(config):
        test = pd.read_csv(
            public / f"{language}_test_2.csv.zip", dtype=str, keep_default_na=False
        )
        return pd.DataFrame(
            {
                "id": test.sentence_id + "_" + test.token_id,
                "after": normalize(train, test, config),
            }
        )

    choices = {
        "support": ["1", "2", "4"],
        "context": ["left", "right", "token"],
        "fallback": ["casefold", "literal"],
    }
    return _compare(
        choices,
        "Use neighboring tokens to resolve ambiguous pronunciations while copying unknown words.",
        search,
        assess,
        predict,
    )


def _page(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255


def _pixels(path):
    image = _page(path)
    # Morphological closing fills dark glyphs to estimate the local paper shade.
    paper = ndimage.grey_closing(image, size=(13, 13))
    features = (
        image,
        ndimage.uniform_filter(image, 3),
        ndimage.minimum_filter(image, 3),
        ndimage.maximum_filter(image, 3),
        paper,
        paper - image,
        ndimage.uniform_filter(image, 13),
    )
    return np.stack([f.ravel() for f in features], axis=1)


def _documents(public, seed, search):
    pages = sorted((public / "train").glob("*.png"))
    fit, valid = train_test_split(
        np.arange(len(pages)), test_size=0.2, random_state=seed
    )
    rng = np.random.default_rng(seed)
    samples = []
    for path in pages:
        target = _page(public / "train_cleaned" / path.name).ravel()
        indices = rng.choice(len(target), min(1024, len(target)), replace=False)
        samples.append(np.column_stack((_pixels(path)[indices], target[indices])))

    def train(config, indices):
        data = np.concatenate([samples[i] for i in indices])
        columns = {
            "both": slice(None, 7),
            "paper": [0, 4, 5, 6],
            "edges": [0, 1, 2, 3],
        }[config["features"]]
        residual = config["target"] == "residual"
        model = HistGradientBoostingRegressor(
            max_iter=40,
            max_leaf_nodes=int(config["leaves"]),
            random_state=seed,
            early_stopping=False,
        )
        model.fit(data[:, columns], data[:, -1] - residual * data[:, 0])

        def restore(x):
            return np.clip(model.predict(x[:, columns]) + residual * x[:, 0], 0, 1)

        return restore

    held = np.concatenate([samples[i] for i in valid])

    def assess(config):
        prediction = train(config, fit)(held)
        return float(np.sqrt(np.mean((prediction - held[:, -1]) ** 2)))

    def predict(config):
        restore = train(config, range(len(pages)))
        # The released sample uses lexicographic page order and row-major pixels.
        values = [restore(_pixels(p)) for p in sorted((public / "test").glob("*.png"))]
        output = pd.read_csv(public / "sampleSubmission.csv", usecols=["id"])
        output["value"] = np.concatenate(values)
        return output

    choices = {
        "features": ["both", "paper", "edges"],
        "target": ["clean", "residual"],
        "leaves": ["31", "15"],
    }
    return _compare(
        choices,
        "Separate ink edges from uneven illumination using a local estimate of the paper background.",
        search,
        assess,
        predict,
    )


def _spectrum(samples, width):
    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    frames = np.lib.stride_tricks.sliding_window_view(signal, width)[:: width // 2]
    power = np.abs(np.fft.rfft(frames * np.hanning(width), axis=1))[:, 1:]
    log = np.log(power + 1e-6 * max(power.mean(), 1))
    profile = np.concatenate([log.mean(0), log.std(0), log.max(0)])
    return profile, log - log.mean(0)


def _whale_features(samples):
    profile, centered = _spectrum(samples, 128)
    # Very short clips can contain fewer frames than the eight time windows.
    # Pad with the clip's mean (zero after centering) to avoid empty windows.
    band = centered[:, :20]
    if len(band) < 8:
        band = np.pad(band, ((0, 8 - len(band)), (0, 0)))
    blocks = np.array_split(band, 8)
    return np.concatenate([profile, *(chunk.mean(0) for chunk in blocks)])


def _whales(public):
    import aifc

    def read(archive, name):
        with aifc.open(io.BytesIO(archive.read(name)), "rb") as clip:
            if clip.getsampwidth() != 2:
                raise ValueError("Expected 16-bit AIFF audio")
            samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype=">i2")
            return _whale_features(samples.reshape(-1, clip.getnchannels()))

    with zipfile.ZipFile(public / "train2.zip") as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".aif"))
        train = np.stack([read(archive, name) for name in names])
        labels = np.array([int(Path(name).stem[-1]) for name in names])
        days = np.array([Path(name).name.split("_")[0] for name in names])
    sample = pd.read_csv(public / "sampleSubmission.csv")
    with zipfile.ZipFile(public / "test2.zip") as archive:
        test = np.stack([read(archive, "test2/" + name) for name in sample["clip"]])
    return train, labels, test, sample, 3 * 64, days


def _birds(public):
    folder = public / "essential_data"
    names = pd.read_csv(folder / "rec_id2filename.txt").set_index("rec_id").filename
    labels = pd.read_csv(folder / "CVfolds_2.txt").query("fold == 0").rec_id.to_numpy()
    targets = np.zeros((len(labels), 19))
    rows = {key: i for i, key in enumerate(labels)}
    for line in (folder / "rec_labels_test_hidden.txt").read_text().splitlines()[1:]:
        key, *species = line.split(",")
        if int(key) in rows:
            for species_id in species:
                if species_id.strip():
                    targets[rows[int(key)], int(species_id)] = 1
    hist = pd.read_csv(
        public / "supplemental_data" / "histogram_of_segments.txt",
        skiprows=1,
        header=None,
        index_col=0,
    ).fillna(0)

    def features(keys):
        vectors = []
        for key in keys:
            _, waveform = wavfile.read(folder / "src_wavs" / f"{names.loc[key]}.wav")
            profile, _ = _spectrum(waveform, 512)
            vectors.append(profile)
        return np.column_stack((vectors, hist.reindex(keys, fill_value=0).to_numpy()))

    sample = pd.read_csv(public / "sample_submission.csv")
    test_ids = (sample.Id // 100).unique()
    assert np.array_equal(sample.Id, (test_ids[:, None] * 100 + np.arange(19)).ravel())
    return features(labels), targets, features(test_ids), sample, 3 * 256, None


def _audio(public, seed, search, birds):
    x, y, test, sample, cut, days = _birds(public) if birds else _whales(public)
    if birds:
        fit, valid = train_test_split(
            np.arange(len(y)), test_size=0.2, random_state=seed
        )
    else:
        # The official whale task also transfers to later recording days.
        fit = np.flatnonzero(days != max(days))
        valid = np.flatnonzero(days == max(days))

    def predict(config, indices, query):
        cols = {
            "combined": slice(None),
            "detail": slice(cut, None),
            "spectrum": slice(None, cut),
        }[config["features"]]
        strong = config["regularization"] == "strong"
        if config["model"] == "trees":
            model = ExtraTreesRegressor(
                n_estimators=64,
                min_samples_leaf=6 if strong else 2,
                max_features="sqrt",
                random_state=seed,
            )
        else:
            model = make_pipeline(
                StandardScaler(), Ridge(alpha=1000 if strong else 100)
            )
        model.fit(x[indices, cols], y[indices])
        return np.clip(model.predict(query[:, cols]), 0, 1).ravel()

    def assess(config):
        return 1 - float(
            roc_auc_score(y[valid].ravel(), predict(config, fit, x[valid]))
        )

    def submit(config):
        result = sample.copy()
        result["Probability" if birds else "probability"] = predict(
            config, np.arange(len(y)), test
        )
        return result

    choices = {
        "features": ["combined", "detail", "spectrum"],
        "model": ["trees", "ridge"],
        "regularization": ["mild", "strong"],
    }
    detail = (
        "bird segment histograms"
        if birds
        else "time-localized low-frequency whale calls"
    )
    return _compare(
        choices,
        f"Combine {detail} with the long-term spectrum to distinguish calls from noise.",
        search,
        assess,
        submit,
    )


def run(task, public, seed, search):
    if task in (
        "text-normalization-challenge-english-language",
        "text-normalization-challenge-russian-language",
    ):
        return _language(public, seed, search, "en" if "english" in task else "ru")
    if task == "denoising-dirty-documents":
        return _documents(public, seed, search)
    if task in ("mlsp-2013-birds", "the-icml-2013-whale-challenge-right-whale-redux"):
        return _audio(public, seed, search, task == "mlsp-2013-birds")
    raise ValueError(f"Unknown task {task}")
