"""Public-table search menus for Ada. Only the competition evaluator reads answers."""

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

LEAF = "leaf-classification"
CELL = "nomad2018-predict-transparent-conductors"
TAXI = "new-york-city-taxi-fare-prediction"
COVER = "tabular-playground-series-dec-2021"
STRING = "tabular-playground-series-may-2022"
SKIN = "siim-isic-melanoma-classification"

# Identifier, supervised columns and the hypothesis behind the preferred view.
TASKS = {
    LEAF: (
        "id",
        ["species"],
        "Square roots reduce the dominance of large histogram bins.",
    ),
    CELL: (
        "id",
        ["formation_energy_ev_natom", "bandgap_energy_ev"],
        "Volume per atom should reveal packing differences across cell sizes.",
    ),
    TAXI: (
        "key",
        ["fare_amount"],
        "Travel distance should explain fares across neighborhoods.",
    ),
    COVER: ("Id", ["Cover_Type"], "Height above water should distinguish habitats."),
    STRING: (
        "id",
        ["target"],
        "Individual character positions may carry independent signals.",
    ),
    SKIN: (
        "image_name",
        ["target"],
        "Patient image counts may capture sampling intensity.",
    ),
}


def features(task, table, enriched):
    """Build the same representation independently on each side of a split."""
    x = table.drop(columns=TASKS[task][0])
    if task == LEAF:
        return np.sqrt(x.clip(lower=0)) if enriched else x
    if task == CELL and enriched:
        lengths = x.filter(like="lattice_vector")
        cos = np.cos(np.deg2rad(x.filter(like="lattice_angle")))
        volume = lengths.prod(axis=1) * np.sqrt(
            (1 + 2 * cos.prod(axis=1) - (cos**2).sum(axis=1)).clip(lower=0)
        )
        x["volume_per_atom"] = volume / x["number_of_total_atoms"]
    if task == TAXI:
        time = pd.to_datetime(x.pop("pickup_datetime"), errors="coerce", utc=True)
        x["year"], x["hour"], x["weekday"] = time.dt.year, time.dt.hour, time.dt.weekday
        if enriched:
            east = 84 * (x.dropoff_longitude - x.pickup_longitude)
            north = 111 * (x.dropoff_latitude - x.pickup_latitude)
            x["distance"] = np.hypot(east, north)
            x["city_blocks"] = east.abs() + north.abs()
    if task == COVER and enriched:
        x["water_height"] = x.Elevation - x.Vertical_Distance_To_Hydrology
        x["water_distance"] = np.hypot(
            x.Horizontal_Distance_To_Hydrology, x.Vertical_Distance_To_Hydrology
        )
    if task == STRING:
        codes = x.pop("f_27")
        x["distinct"] = codes.map(lambda s: len(set(s)))
        if enriched:
            for i in range(10):
                x[f"letter_{i}"] = codes.str[i].map(ord)
    if task == SKIN:
        patient = x.pop("patient_id")
        if enriched:
            x["images"] = patient.map(patient.value_counts())
        x = pd.get_dummies(
            x, columns=["sex", "anatom_site_general_challenge"], dummy_na=True
        )
    return x


def predict(task, train, y, test, config, seed):
    enriched = config["view"] == "enriched"
    a = features(task, train, enriched)
    b = features(task, test, enriched).reindex(columns=a.columns, fill_value=0)
    if task == LEAF:
        scaler = StandardScaler().fit(a)
        model = LogisticRegression(C=float(config["C"]), max_iter=500)
        model.fit(scaler.transform(a), y)
        logits = model.decision_function(scaler.transform(b))
        return softmax(logits / float(config["temperature"]), axis=1)

    params = {
        "max_iter": int(config["rounds"]),
        "max_leaf_nodes": int(config["leaves"]),
        "random_state": seed,
        "l2_regularization": 1.0,
        "early_stopping": False,
    }
    if task == CELL:
        model = MultiOutputRegressor(HistGradientBoostingRegressor(**params))
        model.fit(a, np.log1p(y))
        return np.expm1(model.predict(b)).clip(min=0)
    if task == TAXI:
        model = HistGradientBoostingRegressor(**params)
        return model.fit(a, y.clip(0, 250)).predict(b)
    model = HistGradientBoostingClassifier(**params).fit(a, y)
    return model.predict(b) if task == COVER else model.predict_proba(b)[:, 1]


def run(task, public, seed, search):
    """Choose edits on a fixed validation split, then refit both designs."""
    key, targets, reason = TASKS[task]
    filename = "labels.csv" if task == TAXI else "train.csv"
    train = pd.read_csv(public / filename, nrows=50_000)
    test = pd.read_csv(public / "test.csv")
    # Restrict training features to those available for prediction. This excludes
    # clinical diagnoses and benign/malignant annotations from the skin task.
    x = train[test.columns]
    y = train[targets].to_numpy()
    if task != CELL:
        y = y.ravel()
    rows = np.arange(len(x))
    if task == SKIN:
        groups = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        fit, valid = next(groups.split(x, groups=x.patient_id))
    else:
        stratify = y if task in (LEAF, STRING) else None
        fit, valid = train_test_split(
            rows, test_size=0.2, random_state=seed, stratify=stratify
        )

    choices = {"view": ["enriched", "basic"]}
    if task == LEAF:
        choices.update(C=["100", "10", "1"], temperature=["0.5", "1"])
    else:
        choices.update(rounds=["100", "55"], leaves=["15", "31", "7"])

    def assess(config):
        pred = predict(task, x.iloc[fit], y[fit], x.iloc[valid], config, seed)
        truth = y[valid]
        if task == LEAF:
            return log_loss(truth, pred, labels=np.unique(y))
        if task == CELL:
            return root_mean_squared_error(np.log1p(truth), np.log1p(pred))
        if task == TAXI:
            return root_mean_squared_error(truth, pred)
        if task == COVER:
            return float(np.mean(truth != pred))
        return 1.0 - roc_auc_score(truth, pred)

    def refit(config):
        pred = predict(task, x, y, test, config, seed)
        result = pd.DataFrame(pred, columns=np.unique(y) if task == LEAF else targets)
        result.insert(0, key, test[key])
        return result

    starter = {key: values[-1] for key, values in choices.items()}
    with threadpool_limits(limits=1):
        best = search(choices, reason, assess)
        return refit(best), refit(starter)
