"""Text classification menus for the optional Ada transfer experiment."""

import json

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

SPOOKY = "spooky-author-identification"
JIGSAW = "jigsaw-toxic-comment-classification-challenge"
INSULT = "detecting-insults-in-social-commentary"
PIZZA = "random-acts-of-pizza"
TASKS = {SPOOKY, JIGSAW, INSULT, PIZZA}


def load(task, public):
    if task == PIZZA:

        def read(name):
            table = pd.DataFrame(json.loads((public / name).read_text()))
            table["text"] = table.request_title + " " + table.request_text_edit_aware
            return table

        train, test = read("train.json"), read("test.json")
        target = "requester_received_pizza"
        return (
            train.text,
            test.text,
            train[target].astype(int),
            test[["request_id"]].copy(),
            [target],
        )
    train = pd.read_csv(public / "train.csv", nrows=40_000, keep_default_na=False)
    test = pd.read_csv(public / "test.csv", keep_default_na=False)
    if task == SPOOKY:
        return (
            train.text,
            test.text,
            train.author,
            test[["id"]].copy(),
            sorted(train.author.unique()),
        )
    if task == INSULT:
        return train.Comment, test.Comment, train.Insult, test.copy(), ["Insult"]
    # Bound vectorization for the large multilabel corpus.
    train.comment_text = train.comment_text.str.slice(stop=600)
    test.comment_text = test.comment_text.str.slice(stop=600)
    labels = list(train.columns[2:])
    return (
        train.comment_text,
        test.comment_text,
        train[labels],
        test[["id"]].copy(),
        labels,
    )


def run(task, public, seed, search):
    text, query, y, sample, targets = load(task, public)
    fit, held = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        random_state=seed,
        stratify=None if task == JIGSAW else y,
    )
    choices = {
        "features": ["both", "char", "word"],
        "C": ["4", "1", "16"],
        "scaling": ["log", "linear"],
    }

    def matrices(train, test, config):
        left, right = [], []
        for unit in ("word", "char"):
            if config["features"] not in ("both", unit):
                continue
            vectorizer = TfidfVectorizer(
                analyzer=unit,
                ngram_range=(1, 2) if unit == "word" else (3, 4),
                min_df=3,
                max_features=30000,
                sublinear_tf=config["scaling"] == "log",
                dtype=np.float32,
            )
            left.append(vectorizer.fit_transform(train))
            right.append(vectorizer.transform(test))
        return hstack(left, format="csr"), hstack(right, format="csr")

    def predict(a, b, labels, config):
        model = LogisticRegression(C=float(config["C"]), max_iter=300)
        if task == JIGSAW:
            # Train six sparse linear heads with the same regularization grid.
            model = OneVsRestClassifier(
                SGDClassifier(
                    loss="log_loss",
                    alpha=1.0 / (float(config["C"]) * a.shape[0]),
                    max_iter=15,
                    tol=1e-4,
                    random_state=seed,
                    average=True,
                )
            )
        prob = model.fit(a, labels).predict_proba(b)
        return prob[:, 1] if len(targets) == 1 else prob

    # Reuse train-only representations across regularization trials.
    representations = {}

    def assess(config):
        key = (config["features"], config["scaling"])
        if key not in representations:
            representations[key] = matrices(text.iloc[fit], text.iloc[held], config)
        pred = predict(*representations[key], y.iloc[fit], config)
        if task == SPOOKY:
            return log_loss(y.iloc[held], pred)
        return 1 - roc_auc_score(y.iloc[held], pred)

    chosen = search(
        choices,
        "Character patterns can retain author style or spelling variants that word counts miss.",
        assess,
    )
    representations.clear()

    def refit(config):
        pred = predict(*matrices(text, query, config), y, config)
        result = pd.concat([sample, pd.DataFrame(pred, columns=targets)], axis=1)
        return result[["Insult", "Date", "Comment"]] if task == INSULT else result

    return refit(chosen), refit({k: v[-1] for k, v in choices.items()})
