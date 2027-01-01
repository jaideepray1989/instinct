"""Small CPU vision models for Ada's MLE-bench Lite search."""

from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CACTUS = "aerial-cactus-identification"
RETINA = "aptos2019-blindness-detection"
BREED = "dog-breed-identification"
PETS = "dogs-vs-cats-redux-kernels-edition"
TISSUE = "histopathologic-cancer-detection"
PLANT = "plant-pathology-2020-fgvc7"
XRAY = "ranzcr-clip-catheter-line-classification"
TASKS = {CACTUS, RETINA, BREED, PETS, TISSUE, PLANT, XRAY}


def images(public, folder, stack):
    """Index actual input files. Two competitions distribute zipped images."""
    directory = public / folder
    if directory.is_dir():
        return {p.name: p for p in directory.iterdir() if p.is_file()}, Image.open
    archive = stack.enter_context(ZipFile(directory.with_suffix(".zip")))
    files = {Path(f).name: f for f in archive.namelist() if not f.endswith("/")}
    return files, lambda name: Image.open(archive.open(name))


def features(handle):
    with handle as image:
        image.draft("RGB", (64, 64))
        small = image.resize((32, 32), Image.Resampling.BILINEAR, reducing_gap=2)
        rgb = np.asarray(small.convert("RGB"), dtype=np.float32)
    # Local means preserve coarse layout. Channel histograms and pooled
    # absolute gradients are less sensitive to translations within a patch.
    pixels = rgb.reshape(4, 8, 4, 8, 3).mean(axis=(1, 3))
    grey = rgb.mean(axis=2)
    edges = np.abs(np.diff(grey, axis=0, prepend=grey[:1]))
    edges += np.abs(np.diff(grey, axis=1, prepend=grey[:, :1]))
    texture = edges.reshape(4, 8, 4, 8).mean(axis=(1, 3))
    bins = rgb.astype(np.int32) // 16 + np.array([0, 16, 32])
    hist = np.bincount(bins.ravel(), minlength=48)
    return np.concatenate((pixels.ravel(), texture.ravel(), hist)).astype(np.float32)


def inputs(task, public, sample, seed, stack):
    train_dir, test_dir = "train", "test"
    if task == PLANT:
        train_dir = test_dir = "images"
    if task == RETINA:
        train_dir, test_dir = "train_images", "test_images"
    files, read = images(public, train_dir, stack)
    tests, read_test = images(public, test_dir, stack)
    suffix = {CACTUS: "", TISSUE: ".tif", RETINA: ".png"}.get(task, ".jpg")
    key = sample.columns[0]
    if task == PETS:
        ids = sorted(f for f in files if f.startswith(("cat.", "dog.")))
        train = pd.DataFrame(
            {key: ids, "label": [int(i.startswith("dog.")) for i in ids]}
        )
    else:
        filename = {BREED: "labels.csv", TISSUE: "train_labels.csv"}.get(
            task, "train.csv"
        )
        train = pd.read_csv(public / filename, dtype={key: str})
        train = train[(train[key] + suffix).isin(files)]
    if len(train) < 10:
        raise ValueError(f"Insufficient training images for {task}")
    train = train.sample(n=min(len(train), 5000), random_state=seed)
    names = train[key] if task == PETS else train[key] + suffix
    x = np.stack([features(read(files[name])) for name in names])

    def load_test():
        return np.stack(
            [features(read_test(tests[str(i) + suffix])) for i in sample[key]]
        )

    return train, x, load_test


def predict(task, x, y, test, config, seed):
    view = {"both": slice(None), "texture": slice(48, None), "pixels": slice(48)}
    cols = view[config["view"]]
    x, test = x[:, cols], test[:, cols]
    smooth = config["regularization"] == "strong"
    if config["model"] == "ridge":
        scaler = StandardScaler().fit(x)
        model = Ridge(alpha=300 if smooth else 30)
        pred = model.fit(scaler.transform(x), y).predict(scaler.transform(test))
    else:
        options = {
            "n_estimators": 48,
            "random_state": seed,
            "min_samples_leaf": 8 if smooth else 2,
            "max_features": "sqrt",
        }
        if task == BREED:
            model = ExtraTreesClassifier(**options).fit(x, y.argmax(axis=1))
            pred = np.zeros((len(test), y.shape[1]))
            pred[:, model.classes_] = model.predict_proba(test)
        else:
            target = y.ravel() if y.shape[1] == 1 else y
            model = ExtraTreesRegressor(**options).fit(x, target)
            pred = model.predict(test)
    pred = pred.reshape(len(test), -1)
    if task == RETINA:
        return np.rint(pred).clip(0, 4).astype(int)
    if task == BREED:
        # Keep a little probability on rare breeds absent from a training fold.
        pred = pred.clip(min=0) + 0.2 / y.shape[1]
        return pred / pred.sum(axis=1, keepdims=True)
    return pred.clip(0.001, 0.999)


def run(task, public, seed, search):
    """Extract features once, select on training data and refit both configurations."""
    sample = pd.read_csv(public / "sample_submission.csv")
    targets = sample.columns[1:]
    choices = {
        "view": ["both", "texture", "pixels"],
        "model": ["trees", "ridge"],
        "regularization": ["strong", "light"],
    }
    reason = "Color distributions and edge density can survive shifts that change aligned pixels."
    starter = {name: values[-1] for name, values in choices.items()}

    with ExitStack() as stack, threadpool_limits(limits=1):
        train, x, load_test = inputs(task, public, sample, seed, stack)
        if task == BREED:
            y = (
                pd.get_dummies(train.breed)
                .reindex(columns=targets, fill_value=0)
                .to_numpy(dtype=float)
            )
        else:
            y = train[targets].to_numpy(dtype=float)
        if task == XRAY and "PatientID" in train:
            groups = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            fit, valid = next(groups.split(x, groups=train.PatientID))
        else:
            fit, valid = train_test_split(
                np.arange(len(x)), test_size=0.2, random_state=seed
            )

        def assess(config):
            pred = predict(task, x[fit], y[fit], x[valid], config, seed)
            truth = y[valid]
            if task == RETINA:
                return 1 - cohen_kappa_score(
                    truth.ravel(), pred.ravel(), weights="quadratic"
                )
            if task == BREED:
                return log_loss(
                    truth.argmax(axis=1), pred, labels=np.arange(len(targets))
                )
            if task == PETS:
                return log_loss(truth.ravel(), pred.ravel(), labels=[0, 1])
            # A rare target may have no positives in a small validation fold.
            active = np.ptp(truth, axis=0) > 0
            if not active.any():
                raise ValueError("Validation fold has no scorable AUC targets")
            return 1 - roc_auc_score(truth[:, active], pred[:, active])

        best = search(choices, reason, assess)
        test = load_test()

        def refit(config):
            pred = predict(task, x, y, test, config, seed)
            result = pd.DataFrame(pred, columns=targets)
            result.insert(0, sample.columns[0], sample.iloc[:, 0])
            return result

        return refit(best), refit(starter)
