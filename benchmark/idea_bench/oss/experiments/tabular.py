"""Paired tabular experiments on scikit-learn datasets and controlled simulations."""

from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn import datasets, metrics
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectFromModel, SelectKBest
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import (
    BayesianRidge,
    GammaRegressor,
    HuberRegressor,
    Lasso,
    LinearRegression,
    LogisticRegression,
    MultiTaskLasso,
    PoissonRegressor,
    QuantileRegressor,
    RANSACRegressor,
    Ridge,
    TweedieRegressor,
)
from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    MinMaxScaler,
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

ASSETS = tuple(
    Path(datasets.__file__).parent / "data" / filename
    for filename in (
        "wine_data.csv",
        "iris.csv",
        "breast_cancer.csv",
        "diabetes_data_raw.csv.gz",
        "diabetes_target.csv.gz",
    )
)
SEEDS = (17, 41, 73, 101, 137)
ACCURACY = ("accuracy", True, metrics.accuracy_score)
BRIER = ("Brier score", False, metrics.brier_score_loss)
RMSE = ("RMSE", False, metrics.root_mean_squared_error)


def experiment(
    slug,
    domain,
    situation,
    objective,
    constraints,
    metric,
    data,
    protocol,
    baseline,
    variants,
    miss,
    notes,
):
    """Make each split once. Predictors get training labels and test inputs only."""
    name, higher, score = metric
    arms = [baseline, *variants]
    scores = [[] for _ in arms]
    for seed in SEEDS:
        x, test, y, truth = data(seed)
        for arm, values in zip(arms, scores):
            prediction = arm[-1](x, y, test, seed)
            values.append(float(score(truth, prediction)))
    return {
        "slug": slug,
        "domain": domain,
        "situation": situation,
        "objective": objective,
        "constraints": constraints,
        "metric": name,
        "higher": higher,
        "protocol": f"{protocol} Paired split seeds {', '.join(map(str, SEEDS))}.",
        "baseline": (baseline[0], scores[0]),
        "variants": [(*arm[:-1], result) for arm, result in zip(variants, scores[1:])],
        "miss": miss,
        "notes": notes,
    }


def split(loader, seed, regression=False):
    x, y = loader(return_X_y=True)
    return train_test_split(x, y, test_size=0.30, random_state=seed, stratify=None if regression else y)


def predict(estimator, method="predict"):
    def run(x, y, test, seed):
        model = clone(estimator)
        model.set_params(**{k: seed for k in model.get_params() if k.endswith("random_state")})
        return getattr(model.fit(x, y), method)(test)

    return run


def wine_cases():
    wine = partial(split, datasets.load_wine)
    protocol = "scikit-learn Wine, stratified 70/30 split."
    knn = KNeighborsClassifier(n_neighbors=7)
    yield experiment(
        "assay-distance",
        "Distance geometry for chemical assays",
        "A classifier assigns a cultivar from thirteen chemical assays by a majority vote "
        "of the seven closest training rows. Raw Euclidean distances combine concentrations "
        "on scales ranging from fractions to thousands. Several measurements co-vary.",
        "Minimize the multiclass Brier score of held-out cultivar vote fractions.",
        [
            "Keep all thirteen input columns and seven uniform votes.",
            "Fit any distance transform on training inputs alone.",
        ],
        BRIER,
        wine,
        protocol,
        ("Raw Euclidean 7-NN", predict(knn, "predict_proba")),
        [
            (
                "Range scaling",
                "Map each column's training range to [0, 1] before lookup.",
                "Scaling by variance or sample norm.",
                "Use train minima and maxima to put each assay on the unit interval.",
                predict(make_pipeline(MinMaxScaler(), knn), "predict_proba"),
            ),
            (
                "Z scores",
                "Center each feature and divide by its training standard deviation.",
                "Whitening the joint covariance.",
                "Search in units of standard deviations from the mean of each assay.",
                predict(make_pipeline(StandardScaler(), knn), "predict_proba"),
            ),
            (
                "Full whitening",
                "Whiten all thirteen coordinates with the training covariance.",
                "Discarding small components.",
                "Rotate to principal axes and give every axis unit variance before finding neighbors.",
                predict(make_pipeline(PCA(whiten=True), knn), "predict_proba"),
            ),
        ],
        "Scale each column by its interquartile range after median centering.",
        "The range estimates depend on the extremes in a small training set.",
    )

    yield experiment(
        "assay-ensemble",
        "Ensembling unstable cultivar trees",
        "A single unpruned CART tree on thirteen chemical measurements gives different "
        "cultivar boundaries after small changes to the training sample. We can now afford "
        "multiple trees but want to preserve axis-aligned splits.",
        "Minimize the multiclass Brier score on held-out wine samples.",
        [
            "Use no more than 64 trees with no depth cap.",
            "Do not add features or change the Gini criterion.",
        ],
        BRIER,
        wine,
        protocol,
        ("One CART tree", predict(DecisionTreeClassifier(), "predict_proba")),
        [
            (
                "Bagging",
                "Bootstrap 64 CART trees, considering all features at each node.",
                "Random subsets of columns per split.",
                "Average trees trained on 64 resamples of the rows, keeping every assay eligible.",
                predict(BaggingClassifier(n_estimators=64), "predict_proba"),
            ),
            (
                "Random forest",
                "Bootstrap trees and subsample about the square root of the features per split.",
                "Choosing random thresholds.",
                "Train 64 bootstrapped trees with three random candidate assays at each node.",
                predict(RandomForestClassifier(n_estimators=64), "predict_proba"),
            ),
            (
                "Extra trees",
                "Use full rows and random thresholds on random feature subsets.",
                "Optimizing every possible threshold.",
                "Average 64 extremely randomized trees on the full training set.",
                predict(ExtraTreesClassifier(n_estimators=64), "predict_proba"),
            ),
        ],
        "Fit a sequence of shallow trees to the changing residuals of a boosted classifier.",
        "The ensembles differ in both sampling and split search. This compares complete recipes.",
    )

    def acquire(policy):
        def run(x, y, test, seed):
            initial, pool = train_test_split(
                np.arange(len(y)), train_size=15, stratify=y, random_state=seed
            )
            scaled = StandardScaler().fit(x)
            z = scaled.transform(x)
            p = LogisticRegression().fit(z[initial], y[initial]).predict_proba(z[pool])
            priorities = {
                "random": np.random.default_rng(seed).random(len(pool)),
                "entropy": -(p * np.log(p)).sum(1),
                "margin": -np.diff(np.sort(p)[:, -2:]).ravel(),
                "cover": metrics.pairwise_distances(z[pool], z[initial]).min(1),
            }
            selected = np.r_[initial, pool[np.argsort(priorities[policy])[-10:]]]
            return (
                LogisticRegression().fit(z[selected], y[selected]).predict_proba(scaled.transform(test))
            )

        return run

    yield experiment(
        "lab-budget",
        "Batch acquisition of cultivar labels",
        "Of the wine samples in a development pool, fifteen have cultivar labels spanning "
        "all three classes. The current model is multinomial logistic regression on standardized "
        "assays. We normally send the ten samples of highest predictive entropy to a lab and refit.",
        "Minimize multiclass Brier score outside the development pool.",
        [
            "Acquire exactly ten labels together in a single batch.",
            "Use the same feature scaling and classifier before and after acquisition.",
        ],
        BRIER,
        wine,
        protocol + " Stratified starter labels. Scaling uses all development inputs. "
        "Only selected labels enter refitting.",
        ("Predictive entropy batch", acquire("entropy")),
        [
            (
                "Random batch",
                "Sample ten remaining rows uniformly without replacement.",
                "Weighting by uncertainty.",
                "Draw a simple random sample of ten distinct unlabeled rows for laboratory analysis.",
                acquire("random"),
            ),
            (
                "Smallest margin",
                "Take the smallest gaps between the top two predicted probabilities.",
                "Distance to a feature centroid.",
                "Acquire the ten samples whose two most likely cultivars are closest in probability.",
                acquire("margin"),
            ),
            (
                "Coverage",
                "Select the ten largest distances to the closest initially labeled row.",
                "Updating the selected set greedily.",
                "Send the ten samples farthest from existing labels in standardized Euclidean space.",
                acquire("cover"),
            ),
        ],
        "Cluster the unlabeled rows into ten groups and label each group's medoid.",
        "The initial stratification assumes a curated starter set. No acquisition policy leads on every split.",
    )

    def bottleneck(reducer):
        return predict(make_pipeline(StandardScaler(), reducer, LogisticRegression()), "predict_proba")

    yield experiment(
        "two-sensors",
        "Supervised compression of assay features",
        "An instrument can calculate all thirteen wine assays, but its interface can send "
        "only two real numbers per sample to a downstream cultivar classifier. Currently "
        "it sends the top two principal component scores from standardized measurements.",
        "Minimize held-out multiclass log loss.",
        [
            "Transmit only two linear combinations or two selected measurements.",
            "Keep the downstream multinomial logistic regression and standardize the original columns.",
        ],
        ("log loss", False, metrics.log_loss),
        wine,
        protocol,
        ("First two principal components", bottleneck(PCA(2))),
        [
            (
                "Discriminant axes",
                "Project onto the two linear discriminant coordinates using training labels.",
                "Selecting two individual features.",
                "Use Fisher discriminants to transmit a pair of class-separating linear projections.",
                bottleneck(LinearDiscriminantAnalysis(n_components=2)),
            ),
            (
                "Marginal tests",
                "Select the two columns with the highest univariate ANOVA F scores.",
                "Selecting coefficients from a fitted classifier.",
                "Send the two standardized assays that individually have the strongest F statistics across cultivars.",
                bottleneck(SelectKBest(k=2)),
            ),
        ],
        "Send the first two partial least squares scores fitted against one-hot cultivar indicators.",
        "The transmitted feature scales also affect the effective penalty in the logistic classifier.",
    )


def iris_cases():
    iris = partial(split, datasets.load_iris)
    protocol = "scikit-learn Iris, stratified 70/30 split."
    yield experiment(
        "species-density",
        "Covariance modeling for flower species",
        "A specimen identification tool fits one Gaussian per species, assuming that "
        "sepal length, sepal width, petal length and petal width vary independently "
        "within each species. It needs trustworthy three-way probabilities on a small dataset.",
        "Minimize held-out multiclass log loss.",
        [
            "Retain a Gaussian likelihood for each species and empirical priors.",
            "Use all four measurements without adding interaction features.",
        ],
        ("log loss", False, metrics.log_loss),
        iris,
        protocol,
        ("Independent Gaussian features", predict(GaussianNB(), "predict_proba")),
        [
            (
                "Pooled covariance",
                "Estimate a single full within-class covariance shared by all species.",
                "A different matrix for each species.",
                "Apply linear discriminant analysis with the same covariance for all three classes.",
                predict(LinearDiscriminantAnalysis(), "predict_proba"),
            ),
            (
                "Class-specific covariance",
                "Fit a separate unregularized full covariance to each species.",
                "Shared or diagonal matrices.",
                "Switch to quadratic discriminant analysis with an unconstrained covariance per flower class.",
                predict(QuadraticDiscriminantAnalysis(), "predict_proba"),
            ),
        ],
        "Pool the feature variances across species but keep the covariance diagonal.",
        "A handful of confidently wrong predictions can dominate this loss on Iris.",
    )

    def sparse_labels(seed):
        x, test, y, truth = iris(seed)
        _, hide = train_test_split(np.arange(len(y)), train_size=9, stratify=y, random_state=seed)
        y[hide] = -1
        return x, test, y, truth

    def semi(strategy):
        def run(x, y, test, seed):
            scale = StandardScaler().fit(x)
            x, test = scale.transform(x), scale.transform(test)
            if strategy == "labeled":
                return LogisticRegression().fit(x[y >= 0], y[y >= 0]).predict(test)
            model = {
                "graph": LabelSpreading(kernel="rbf", gamma=1),
                "self": SelfTrainingClassifier(LogisticRegression(), criterion="k_best", k_best=5),
            }[strategy]
            return model.fit(x, y).predict(test)

        return run

    yield experiment(
        "species-labels",
        "Learning from unannotated specimens",
        "A collection holds four measurements per flower and only three expert-labeled "
        "examples for each of three species. The system standardizes measurements across "
        "the development collection and fits logistic regression on the nine labeled rows.",
        "Maximize species accuracy on newly arriving flowers.",
        [
            "No more labels can be purchased.",
            "Only development rows may participate in semi-supervised fitting.",
        ],
        ACCURACY,
        sparse_labels,
        protocol + " Hide all but three training labels per class.",
        ("Labeled-only logistic regression", semi("labeled")),
        [
            (
                "Graph label spreading",
                "Diffuse labels over an RBF similarity graph (gamma one) of development rows.",
                "Training a nearest-neighbor classifier on the nine labels alone.",
                "Propagate the annotations through a Gaussian similarity graph with gamma set to one using soft clamping.",
                semi("graph"),
            ),
            (
                "Confidence self-training",
                "Refit logistic regression with five more high-confidence pseudo-labels per step for ten steps.",
                "Selecting all examples above a fixed confidence threshold.",
                "Add the five most confident predictions to the logistic training set each round for ten rounds.",
                semi("self"),
            ),
        ],
        "Fit a separate Gaussian mixture with labeled component assignments fixed during expectation maximization.",
        "The labeled set is balanced by construction. Unlabeled flowers come from the same source as the evaluation set.",
    )


def diagnostic_cases():
    diagnostic = partial(split, datasets.load_breast_cancer)
    protocol = "scikit-learn Wisconsin diagnostic breast cancer, stratified 70/30 split."

    def noisy(seed):
        x, test, y, truth = diagnostic(seed)
        rng = np.random.default_rng(seed)

        def append_noise(a):
            return np.column_stack([a, rng.normal(size=(len(a), 300))])

        return append_noise(x), append_noise(test), y, truth

    def screen(transform):
        return predict(
            make_pipeline(StandardScaler(), transform, LogisticRegression()), "decision_function"
        )

    yield experiment(
        "noisy-panel",
        "Screening redundant diagnostic features",
        "A ridge-penalized logistic model ranks cell specimens from standardized morphology measurements. "
        "A research panel expanded the input from thirty columns to 330, many likely irrelevant. "
        "There are only about four hundred training rows.",
        "Maximize ROC AUC on held-out diagnoses.",
        [
            "Retain logistic regression as the final estimator.",
            "Any feature reduction must use only training data and emit at most thirty columns.",
        ],
        ("ROC AUC", True, metrics.roc_auc_score),
        noisy,
        protocol
        + " Append 300 independent standard Gaussian noise columns. Benign is the positive class.",
        ("All 330 standardized columns", screen("passthrough")),
        [
            (
                "ANOVA screen",
                "Keep the thirty features with largest one-way F statistics.",
                "Testing joint predictive importance.",
                "Rank columns separately by their F tests against the class and retain the top thirty.",
                screen(SelectKBest(k=30)),
            ),
            (
                "Sparse screen",
                "Keep up to thirty nonzero coefficients of an L1 logistic selector.",
                "Using the selector as the final model.",
                "Refit after restricting input to the strongest thirty nonzero weights of a lasso logistic pilot.",
                screen(
                    SelectFromModel(
                        LogisticRegression(C=0.1, l1_ratio=1.0, solver="liblinear"), max_features=30
                    )
                ),
            ),
            (
                "Principal subspace",
                "Use thirty leading principal components of standardized training rows.",
                "Using supervised projection.",
                "Map the large panel onto its first thirty principal axes before fitting the logistic model.",
                screen(PCA(30)),
            ),
        ],
        "Use permutation importance from a forest on an internal validation split to choose thirty columns.",
        "The nuisance measurements are simulated independent noise, unlike potentially correlated real assays.",
    )

    def calibrate(method):
        def run(x, y, test, seed):
            model = make_pipeline(StandardScaler(), LinearSVC(dual=False, random_state=seed))
            if method is None:
                return expit(model.fit(x, y).decision_function(test))
            fitted = CalibratedClassifierCV(model, cv=5, method=method, ensemble=False).fit(x, y)
            return fitted.predict_proba(test)[:, 1]

        return run

    yield experiment(
        "margin-calibration",
        "Probability estimates from discriminative margins",
        "An offline diagnostic benchmark uses a linear support vector classifier on standardized "
        "measurements. Its interface turns the signed margin into a probability with the logistic "
        "function and no fitted scale or intercept.",
        "Minimize Brier score for the probability of a benign specimen.",
        [
            "Keep one full-training linear SVM at inference.",
            "Fit calibration maps using five-fold cross-validation within training.",
        ],
        BRIER,
        diagnostic,
        protocol
        + " The calibration data consist of one out-of-fold margin per training row from stratified five-fold splits.",
        ("Unit sigmoid of raw margin", calibrate(None)),
        [
            (
                "Platt scaling",
                "Fit a two-parameter sigmoid on out-of-fold margins.",
                "A fixed sigmoid or temperature only.",
                "Estimate both the slope and intercept of a logistic calibrator from cross-fitted SVM outputs.",
                calibrate("sigmoid"),
            ),
            (
                "Isotonic calibration",
                "Fit a nondecreasing piecewise calibration map by isotonic regression.",
                "A sigmoid with positive slope.",
                "Pool adjacent violations on validation margins to learn the probability curve.",
                calibrate("isotonic"),
            ),
        ],
        "Fit a single temperature on the cross-fitted margins while forcing the intercept to zero.",
        "This assesses calibration and resolution jointly. It does not validate a clinical decision threshold.",
    )

    def rare(seed):
        x, test, y, truth = diagnostic(seed)
        rng = np.random.default_rng(seed)
        train = np.r_[np.flatnonzero(y), rng.choice(np.flatnonzero(y == 0), 12, replace=False)]
        return x[train], test, y[train], truth

    def rebalance(policy):
        def run(x, y, test, seed):
            scaler = StandardScaler().fit(x)
            rng = np.random.default_rng(seed)
            majority, minority = np.flatnonzero(y), np.flatnonzero(y == 0)
            rows = np.arange(len(y))
            if policy == "down":
                rows = np.r_[rng.choice(majority, len(minority), replace=False), minority]
            elif policy == "up":
                rows = np.r_[rows, rng.choice(minority, len(majority) - len(minority))]
            weights = "balanced" if policy == "cost" else None
            fitted = LogisticRegression(class_weight=weights).fit(scaler.transform(x[rows]), y[rows])
            return fitted.predict(scaler.transform(test))

        return run

    yield experiment(
        "rare-diagnoses",
        "Class imbalance in a labeled specimen archive",
        "A training archive contains hundreds of benign specimens but only twelve malignant "
        "specimens. Standardized logistic regression assigns the more probable class. "
        "The validation population contains a larger share of malignant specimens.",
        "Maximize mean recall across the two classes on the held-out population.",
        [
            "Keep the feature standardization fitted to the original archive.",
            "Retain logistic regression and its 0.5 cutoff.",
        ],
        ("balanced accuracy", True, metrics.balanced_accuracy_score),
        rare,
        protocol
        + " Subsample the malignant training class without replacement to twelve rows. Evaluation rows are untouched.",
        ("Unweighted skewed archive", rebalance("none")),
        [
            (
                "Balanced class weights",
                "Weight each class inversely to its training frequency.",
                "Sampling training rows.",
                "Give both classes equal total loss weight while keeping every training row once.",
                rebalance("cost"),
            ),
            (
                "Majority thinning",
                "Randomly retain only twelve benign training rows without replacement.",
                "Discarding the easiest benign rows.",
                "Draw twelve benign cases uniformly and train only on these plus all malignant cases.",
                rebalance("down"),
            ),
            (
                "Minority duplication",
                "Uniformly duplicate minority training rows until both counts agree.",
                "Synthetic interpolation.",
                "Balance the labels by adding random copies of malignant records to the training archive.",
                rebalance("up"),
            ),
        ],
        "Create new minority points by interpolating between nearby malignant measurements until classes balance.",
        "Only the training prevalence is manipulated. Twelve malignant samples give a noisy estimate of a separating boundary.",
    )

    def shifted(seed):
        x, test, y, truth = diagnostic(seed)
        rng = np.random.default_rng(seed)
        # Draw an evaluation population with 90% benign specimens.
        cohort = np.r_[
            rng.choice(np.flatnonzero(truth), 90, replace=False),
            rng.choice(np.flatnonzero(truth == 0), 10, replace=False),
        ]
        return x[:, :4], test[cohort, :4], y, truth[cohort]

    def adapt(policy):
        def run(x, y, test, seed):
            source = y.mean()
            ratio = 9 * (1 - source) / source
            scale = StandardScaler().fit(x)
            weights = np.where(y == 1, 0.9 / source, 0.1 / (1 - source)) if policy == "weight" else None
            model = LogisticRegression().fit(scale.transform(x), y, sample_weight=weights)
            logits = model.decision_function(scale.transform(test))
            return expit(logits + (np.log(ratio) if policy == "shift" else 0))

        return run

    yield experiment(
        "population-prior",
        "Probability transport under label shift",
        "A logistic model trained on four standardized specimen measurements estimates the probability "
        "of a benign finding. In a second population 90% are benign, versus about 63% during development. "
        "The class-conditional feature distributions are assumed unchanged. Currently probabilities are copied unchanged.",
        "Minimize Brier score in the second population.",
        [
            "The population prevalence is supplied independently. No individual target labels are available.",
            "Retain a single linear logit on radius, texture, perimeter and area.",
        ],
        BRIER,
        shifted,
        protocol
        + " Sample the test partition within each class to construct a fixed 90 benign / 10 malignant cohort.",
        ("Unadjusted logistic probabilities", adapt("none")),
        [
            (
                "Prior odds",
                "Shift the fitted intercept by log target odds minus log training odds.",
                "Adding the prevalence difference to probabilities.",
                "Multiply predicted benign odds by the ratio of population to training prior odds.",
                adapt("shift"),
            ),
            (
                "Importance-weighted training",
                "Refit with per-class target-to-source frequency ratios as weights.",
                "Equal class weights.",
                "Reweight the training loss to give benign examples 90% of its mass and fit all coefficients anew.",
                adapt("weight"),
            ),
        ],
        "Return a fixed convex mixture of the original model probability and the new prevalence.",
        "The target mix is imposed by design. No independent transfer dataset or covariate shift is modeled.",
    )


def regression_cases():
    diabetes = partial(split, partial(datasets.load_diabetes, scaled=False), regression=True)
    protocol = "scikit-learn Diabetes, raw features, random 70/30 split."

    def small(seed):
        x, test, y, truth = diabetes(seed)
        return x[:45], test, y[:45], truth

    def standardized(model):
        return predict(make_pipeline(StandardScaler(), model))

    yield experiment(
        "short-cohort",
        "Stabilizing a linear progression score",
        "A pilot has measured disease progression for 45 patients. The least squares "
        "model uses ten standardized baseline measurements. Several serum measurements "
        "are nearly collinear and coefficients move sharply across training samples.",
        "Minimize held-out progression RMSE.",
        [
            "Deploy one affine predictor on the same ten measurements.",
            "Use only the 45 training outcomes and no outside priors on individual coefficients.",
        ],
        RMSE,
        small,
        protocol + " Keep only the first 45 rows from each shuffled training partition.",
        ("Ordinary least squares", standardized(LinearRegression())),
        [
            (
                "Fixed shrinkage",
                "Use ridge regression with a fixed L2 penalty of ten.",
                "Fitting the penalty from the sample.",
                "Penalize the squared slopes with alpha 10 in the standardized regression.",
                standardized(Ridge(alpha=10)),
            ),
            (
                "Bayesian shrinkage",
                "Estimate Gaussian prior precision and noise precision with Bayesian ridge regression.",
                "Cross-validating over an alpha grid.",
                "Learn the common weight precision and noise level by empirical Bayes and predict with posterior mean coefficients.",
                standardized(BayesianRidge()),
            ),
            (
                "Reduced rank",
                "Regress on the first five principal components alone.",
                "Keeping five original variables.",
                "Drop the five lowest-variance principal directions and refit least squares.",
                standardized(make_pipeline(PCA(n_components=5), LinearRegression())),
            ),
        ],
        "Impose an absolute-value penalty on each standardized coefficient with lasso.",
        "The smallest average errors are close and the winning approach varies by split. These results cannot establish the reliability of individual coefficient signs.",
    )

    def censored(seed):
        x, test, y, truth = diabetes(seed)
        scale = StandardScaler().fit(x)
        x, test = scale.transform(x), scale.transform(test)
        rng = np.random.default_rng(seed)
        for data in (x, test):
            block = data[:, [2, 3, 8]]
            missing = rng.random(block.shape) < expit(2 * block - 1)
            block[missing] = np.nan
            data[:, [2, 3, 8]] = block
        return x, test, y, truth

    def impute(model):
        return predict(make_pipeline(model, Ridge(alpha=2)))

    yield experiment(
        "missing-labs",
        "Informative missingness in baseline measurements",
        "A data export omits some body mass, blood pressure and serum readings. "
        "Omission rates rise for high values. A ridge model on standardized features "
        "currently substitutes the observed training median for each missing measurement.",
        "Minimize progression RMSE with the same export behavior at inference.",
        [
            "Keep the ridge penalty at two and the exporter's existing scaling.",
            "Do not recover omitted values from another source or discard incomplete records.",
        ],
        RMSE,
        censored,
        protocol + " Standardize from training data before simulated export. "
        "Mask BMI, BP and s5 independently with probability sigmoid(2z − 1).",
        ("Median fill", impute(SimpleImputer(strategy="median"))),
        [
            (
                "Median plus flags",
                "Append a missingness indicator per affected field alongside median filling.",
                "A single count of missing fields.",
                "Keep median replacements but let the ridge fit learn a separate offset for each omitted test.",
                impute(SimpleImputer(strategy="median", add_indicator=True)),
            ),
            (
                "Neighbor fill",
                "Replace each missing value by the uniform average of five observed neighbors with nan-aware Euclidean distance.",
                "Appending missingness indicators.",
                "Impute from five similar training patients using the jointly observed standardized measurements.",
                impute(KNNImputer(n_neighbors=5)),
            ),
        ],
        "Substitute each missing entry with the training column's 90th percentile.",
        "Missingness is simulated after scaling. In a deployment without pre-export scaling the information available would differ.",
    )

    def contaminated(seed):
        x, test, y, truth = diabetes(seed)
        rng = np.random.default_rng(seed)
        y[rng.choice(len(y), size=31, replace=False)] += 500
        return x, test, y, truth

    yield experiment(
        "registry-errors",
        "Robust fitting with corrupted targets",
        "A registry contains ten baseline measurements and an annual progression score. "
        "An import error inflated roughly a tenth of training scores by a large amount. "
        "Affected row identifiers were lost. The current linear least squares model is evaluated on clean records.",
        "Minimize RMSE on held-out uncorrupted outcomes.",
        [
            "Retain a single affine model on standardized inputs.",
            "Do not use clean outcomes to identify corrupted training records.",
        ],
        RMSE,
        contaminated,
        protocol + " Add 500 units to 31 randomly chosen training outcomes only.",
        ("Least squares on imported targets", standardized(LinearRegression())),
        [
            (
                "Huber loss",
                "Use Huber regression with a fitted scale and linear penalty on large residuals.",
                "Discarding all large residuals.",
                "Reduce extreme residual influence with a Huber fit and a 1.35 scale breakpoint.",
                standardized(HuberRegressor()),
            ),
            (
                "Consensus fit",
                "Use RANSAC to identify inliers and fit least squares on them.",
                "Filtering solely by the empirical target quantiles.",
                "Fit lines on random subsets and refit on the largest residual consensus set.",
                standardized(RANSACRegressor()),
            ),
            (
                "Median fit",
                "Fit an unpenalized conditional median by absolute error minimization.",
                "Replacing each training label with a neighborhood median.",
                "Use least absolute deviations instead of squared residuals.",
                standardized(QuantileRegressor(alpha=0)),
            ),
        ],
        "Winsorize the top ten percent of training targets at the 90th percentile before least squares.",
        "The corruption mechanism is synthetic, additive and one-sided. Ordinary heavy-tailed noise can behave differently.",
    )

    yield experiment(
        "upper-tail",
        "Forecasting an upper quantile of progression",
        "An analysis needs the conditional 90th percentile of annual progression given "
        "ten baseline measurements. A plain ridge regression currently returns its point "
        "estimate for every requested percentile.",
        "Minimize held-out pinball loss at the 90th percentile.",
        [
            "Use the same ten predictors without more labels.",
            "Fit directly on observed progression units.",
        ],
        ("90th percentile pinball loss", False, partial(metrics.mean_pinball_loss, alpha=0.9)),
        diabetes,
        protocol,
        ("Ridge conditional mean proxy", standardized(Ridge())),
        [
            (
                "Linear quantile",
                "Minimize 0.9 quantile loss for an unpenalized affine predictor.",
                "Adding a common residual offset to a mean fit.",
                "Fit the conditional ninetieth percentile as a linear function using asymmetric absolute errors.",
                standardized(QuantileRegressor(quantile=0.9, alpha=0)),
            ),
            (
                "Boosted quantile",
                "Fit gradient boosted regression trees with 0.9 quantile loss.",
                "Estimating a percentile over the predictions of ordinary bagged trees.",
                "Boost shallow decision trees against the pinball objective for the upper decile.",
                predict(GradientBoostingRegressor(loss="quantile", alpha=0.9, max_depth=2)),
            ),
        ],
        "Add the training residuals' 90th percentile to each ridge prediction.",
        "Lower pinball loss does not imply that every demographic subgroup attains 90% coverage.",
    )


def simulate(size, generator):
    """Each paired split starts with a fresh simulated population."""

    def data(seed):
        x, y = generator(np.random.default_rng(seed), size)
        return train_test_split(x, y, test_size=0.3, random_state=seed)

    return data


def binary_cases():
    def merchants(rng, n):
        merchants = rng.integers(0, 200, size=n)
        effect = rng.normal(0, 1.4, size=200)
        return merchants[:, None], rng.binomial(1, expit(effect[merchants]))

    def encode(transformer):
        return predict(make_pipeline(transformer, LogisticRegression()), "decision_function")

    yield experiment(
        "merchant-encoding",
        "High-cardinality categorical representation",
        "A conversion model receives only a merchant's arbitrary integer ID. It fits "
        "a logistic regression treating this number as continuous. There are about "
        "two hundred merchants, several with only a few observed outcomes.",
        "Maximize ROC AUC for held-out binary conversions.",
        [
            "Retain logistic regression on the encoded input.",
            "Use only training outcomes and no external merchant metadata.",
        ],
        ("ROC AUC", True, metrics.roc_auc_score),
        simulate(1800, merchants),
        "Simulate 1,800 visits to 200 equally likely merchants with independent normal log odds "
        "(SD 1.4) and Bernoulli outcomes. Random 70/30 split by visit.",
        ("Ordinal merchant ID", predict(LogisticRegression(), "decision_function")),
        [
            (
                "One-hot effects",
                "Assign a binary indicator to each merchant, ignoring unseen categories.",
                "Grouping adjacent numeric codes into bins.",
                "Replace the ID slope with a separate penalized coefficient per merchant.",
                encode(OneHotEncoder(handle_unknown="ignore")),
            ),
            (
                "Cross-fitted target encoding",
                "Use a smoothed out-of-fold conversion mean for each training ID and a training-only map for inference.",
                "Using each visit's own label in its input.",
                "Feed the logistic model merchant rates built with five-way cross-fitting and empirical shrinkage.",
                encode(TargetEncoder(target_type="binary")),
            ),
        ],
        "Encode the ID by its visit frequency in the training sample.",
        "The split estimates performance on new visits to mostly familiar merchants, not cold-start merchant transfer.",
    )

    def interactions(rng, n):
        x = rng.normal(size=(n, 5))
        y = rng.binomial(1, expit(3 * x[:, 0] * x[:, 1] - 2 * x[:, 2] * x[:, 3]))
        return x, y

    yield experiment(
        "joint-tolerances",
        "Interacting quality control signals",
        "A binary inspection model sees five standardized process signals. Engineers suspect "
        "that increasing a signal can either help or hurt depending on the values of other "
        "signals. An additive logistic model currently predicts acceptance.",
        "Maximize held-out ROC AUC for acceptance.",
        [
            "Use only the five continuous signals.",
            "Train a single prediction pipeline on the same observations.",
        ],
        ("ROC AUC", True, metrics.roc_auc_score),
        simulate(1000, interactions),
        "Simulate 1,000 independent five-dimensional standard normal inputs. Acceptance log odds "
        "are 3 x1 x2 − 2 x3 x4. Random 70/30 split.",
        ("Additive logistic regression", predict(LogisticRegression(), "decision_function")),
        [
            (
                "Cross-products",
                "Add all pairwise products of distinct inputs to logistic regression.",
                "Only squares or marginal transformations.",
                "Add a product term for every distinct pair of signals before the logit.",
                predict(
                    make_pipeline(
                        PolynomialFeatures(2, interaction_only=True, include_bias=False),
                        LogisticRegression(),
                    ),
                    "decision_function",
                ),
            ),
            (
                "Radial kernel",
                "Fit a Gaussian RBF support vector classifier and rank by the margin.",
                "A polynomial kernel or a linear support vector model.",
                "Use a kernel SVM with Gaussian similarity across all five measurements as the ranking model.",
                predict(SVC(), "decision_function"),
            ),
        ],
        "Replace each feature independently with its decile indicators and keep the additive logit.",
        "The simulated interactions lie exactly in a second-order feature space. This is a controlled model specification test.",
    )

    def events(rng, n):
        x = rng.standard_normal((n, 4))
        y = rng.binomial(1, expit(-4.5 + 1.8 * x[:, 0] - x[:, 1]))
        return x, y

    def fixed(threshold):
        def run(x, y, test, seed):
            probabilities = LogisticRegression().fit(x, y).predict_proba(test)[:, 1]
            return probabilities >= (y.mean() if threshold is None else threshold)

        return run

    yield experiment(
        "alarm-cutoff",
        "Rare-event alert thresholds",
        "A four-feature logistic classifier issues a failure alert if its probability exceeds "
        "one half. Failures account for only a few percent of examples. The operations "
        "score combines precision and recall with equal weight.",
        "Maximize positive-class F1 on held-out alerts.",
        [
            "Retain the unweighted logistic model fitted on all development rows.",
            "Choose one global cutoff without using test labels.",
        ],
        ("F1", True, metrics.f1_score),
        simulate(2400, events),
        "Simulate 2,400 standard normal feature rows and binary events with log odds "
        "−4.5 + 1.8 x1 − x2. Random 70/30 split. Threshold tuning is confined to training.",
        ("Probability cutoff of 0.5", fixed(0.5)),
        [
            (
                "Training prevalence",
                "Use the training event fraction as the probability threshold.",
                "Upsampling failures or changing the training objective.",
                "Alert when the fitted probability exceeds the sample's observed failure rate.",
                fixed(None),
            ),
            (
                "Cross-validated F1",
                "Choose the threshold maximizing F1 with five-fold internal validation.",
                "Optimizing training-set F1 on in-sample scores.",
                "Select the global alert boundary by five-fold F1 on the development data before refitting.",
                predict(TunedThresholdClassifierCV(LogisticRegression(), scoring="f1", cv=5)),
            ),
        ],
        "Take half the default probability cutoff so that every score of at least 0.25 triggers an alert.",
        "The operating prevalence is stationary in this simulation. Alert volumes are unconstrained.",
    )

    def unavailable(seed):
        rng = np.random.default_rng(seed)
        latent = rng.standard_normal(1300)
        primary = latent + 0.1 * rng.standard_normal(1300)
        backup = latent + 0.5 * rng.standard_normal(1300)
        x = np.column_stack([primary, backup])
        y = rng.binomial(1, expit(3 * latent))
        train, test, labels, truth = train_test_split(x, y, test_size=0.3, random_state=seed)
        test[rng.random(len(test)) < 0.6, 0] = 0
        return train, test, labels, truth

    def outage(policy):
        def run(x, y, test, seed):
            if policy == "mask":
                x = x.copy()
                x[np.random.default_rng(seed + 1).random(len(x)) < 0.6, 0] = 0
            p = LogisticRegression().fit(x, y).predict_proba(test)[:, 1]
            if policy == "fallback":
                absent = test[:, 0] == 0
                p[absent] = LogisticRegression().fit(x[:, 1:], y).predict_proba(test[absent, 1:])[:, 1]
            return p

        return run

    yield experiment(
        "sensor-outage",
        "Resilience to a missing primary sensor",
        "Two centered instruments measure the same quantity. A logistic model trained with "
        "both streams intact heavily relies on the more precise primary instrument. "
        "After deployment, about 60% of readings from that instrument are replaced by a reserved zero.",
        "Minimize Brier score across all deployment records.",
        [
            "Do not change the zero convention or request new labels.",
            "Use at most two logistic fits and the two existing readings.",
        ],
        BRIER,
        unavailable,
        "Simulate 1,300 independent standard normal signals with measurement noise SD 0.1 and 0.5 "
        "and outcome log odds three times the signal. Random 70/30 split. Mask 60% in expectation at test only.",
        ("Complete-data logistic regression", outage("none")),
        [
            (
                "Training corruption",
                "Randomly zero the primary measurement in 60% of training records before fitting.",
                "Discarding the primary channel for every record.",
                "Teach one logistic model the outage pattern by independently masking each training primary with probability 0.6.",
                outage("mask"),
            ),
            (
                "Fallback model",
                "Route records with a zero primary reading to a separate backup-only logistic model.",
                "Averaging both predictions on every record.",
                "Keep the normal model when possible and switch to a logit fitted solely on secondary readings during outages.",
                outage("fallback"),
            ),
        ],
        "Fill a missing primary reading using a regression of that sensor on the backup before scoring.",
        "Outages are independent of the process in this simulation and the sentinel is distinguishable from a real measurement.",
    )


def response_cases():
    def claims(rng, n):
        x = rng.standard_normal((n, 3))
        exposure = np.exp(rng.uniform(np.log(1 / 365), 0, n))
        rate = np.exp(-1 + 0.7 * x[:, 0] - 0.6 * x[:, 1])
        return np.column_stack([x, exposure]), rng.poisson(rate * exposure) / exposure

    def rate(mode):
        def run(x, y, test, seed):
            exposure = x[:, -1]
            weight = {"uniform": None, "duration": exposure, "whole": (exposure > 0.5).astype(float)}[
                mode
            ]
            model = PoissonRegressor(alpha=0.001).fit(x[:, :-1], y, sample_weight=weight)
            return model.predict(test[:, :-1])

        return run

    yield experiment(
        "exposure",
        "Unequal observation durations for event rates",
        "A log-link Poisson model estimates annual claim rate from three risk factors. "
        "Training policies last anywhere from a day to a year. The target is the number "
        "of claims divided by duration in years, and every policy contributes equal loss.",
        "Minimize mean Poisson deviance of annualized rates on held-out policies.",
        [
            "Keep the log link, annualization and three predictors.",
            "Duration may enter training but is unavailable to the scoring model.",
        ],
        ("mean Poisson deviance", False, metrics.mean_poisson_deviance),
        simulate(1500, claims),
        "Simulate 1,500 exposures log-uniform on [1/365, 1] and standard normal covariates. Poisson "
        "means are exposure times exp(−1 + 0.7 x1 − 0.6 x2). Random 70/30 split, unweighted test deviance.",
        ("Unweighted rate fit", rate("uniform")),
        [
            (
                "Duration weights",
                "Weight each observed annualized rate by policy duration.",
                "Using the reciprocal duration.",
                "Make the log-link loss contribution proportional to years of coverage.",
                rate("duration"),
            ),
            (
                "Long contracts only",
                "Include only policies lasting more than half a year in training.",
                "Downweighting short durations without removing them.",
                "Discard records of six months or less before fitting the rate.",
                rate("whole"),
            ),
        ],
        "Use the square root of the policy duration as a training weight.",
        "Short exposures create very noisy annualized labels. Evaluation still weights every policy equally.",
    )

    def orders(rng, n):
        x = rng.normal(size=(n, 4))
        buy = rng.binomial(1, expit(2.5 * x[:, 0] - 1))
        amount = rng.gamma(shape=5, scale=np.exp(0.65 * x[:, 1] + 0.3 * x[:, 2]))
        return x, buy * amount

    def hurdle(x, y, test, seed):
        positive = y > 0
        probability = LogisticRegression().fit(x, positive).predict_proba(test)[:, 1]
        size = GammaRegressor(alpha=0.01).fit(x[positive], y[positive]).predict(test)
        return probability * size

    yield experiment(
        "zero-spend",
        "Conditional spend with many nonbuyers",
        "A linear least squares model forecasts spend from four attributes. Most visits end "
        "without a purchase. The drivers of a purchase may differ from those controlling "
        "how much buyers spend. Positive payments are right-skewed.",
        "Minimize per-visit spend RMSE including nonbuyers.",
        [
            "Use only the four visit attributes.",
            "Predict a single unconditional expected spend per visit.",
        ],
        RMSE,
        simulate(2000, orders),
        "Simulate 2,000 visits with standard normal attributes. Purchase log odds are 2.5 x1 − 1. "
        "Positive spend follows a gamma law with shape 5 and log scale 0.65 x2 + 0.3 x3. Random 70/30 split.",
        ("Ordinary least squares", predict(LinearRegression())),
        [
            (
                "Two-part model",
                "Multiply logistic purchase probability by log-link gamma regression fitted on positive payments.",
                "Using a hard purchase threshold or fitting spend on all visits.",
                "Combine a logit on conversion with conditional Gamma mean among buyers by multiplying the two predictions.",
                hurdle,
            ),
            (
                "Compound score",
                "Fit one log-link Tweedie regressor with power 1.5 on all rows.",
                "Separately fitting incidence and amount.",
                "Model zeros and payments jointly with a Tweedie generalized linear model of variance power 1.5.",
                predict(TweedieRegressor(power=1.5, alpha=0.01)),
            ),
        ],
        "Use a random forest regressor on all spend values, including zero.",
        "The simulated purchase and amount components are conditionally independent. Real selection effects may violate this.",
    )

    def costs(rng, n):
        x = rng.standard_normal((n, 3))
        return x, np.exp(2 + x[:, 0] - 0.6 * x[:, 1] + rng.normal(scale=0.7, size=n))

    yield experiment(
        "positive-costs",
        "Predicting multiplicative repair costs",
        "A shop estimates positive repair costs by least squares on three measurements. "
        "Costs span orders of magnitude, and errors appear proportional to the bill. "
        "Payments will be evaluated by absolute error in currency units.",
        "Minimize held-out mean absolute error.",
        [
            "Retain a linear predictor or a log-linear predictor.",
            "Use the same inputs and all available costs.",
        ],
        ("mean absolute error", False, metrics.mean_absolute_error),
        simulate(900, costs),
        "Simulate 900 standard normal feature rows. Log cost equals 2 + x1 − 0.6 x2 "
        "plus independent Gaussian noise of SD 0.7. Random 70/30 split.",
        ("Least squares on raw cost", predict(LinearRegression())),
        [
            (
                "Geometric prediction",
                "Fit least squares on log costs and exponentiate without mean adjustment.",
                "Multiplying by a residual-based retransformation factor.",
                "Train on natural logarithms of the bill and directly invert each estimate with exp.",
                predict(
                    TransformedTargetRegressor(
                        regressor=LinearRegression(), func=np.log, inverse_func=np.exp
                    )
                ),
            ),
            (
                "Gamma prediction",
                "Fit a gamma generalized linear model with log link on original costs.",
                "Squared errors on transformed costs.",
                "Predict cost with a Gamma regression whose conditional mean has log-linear form.",
                predict(GammaRegressor(alpha=0.001)),
            ),
        ],
        "Fit a median regression directly to the untransformed bills.",
        "Symmetric log noise makes the conditional median and mean diverge. A squared error objective would favor a different estimand.",
    )

    def branches(rng, n):
        branch = rng.integers(0, 140, size=n)
        effect = rng.normal(scale=1.5, size=140)
        x = rng.normal(size=n)
        return np.column_stack([x, branch]), 3 * x + effect[branch] + rng.normal(scale=2.5, size=n)

    def grouped(penalty):
        def run(x, y, test, seed):
            train, held = x[:, :1], test[:, :1]
            if penalty is not None:
                dummy = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                train = np.column_stack([train, dummy.fit_transform(x[:, 1:])])
                held = np.column_stack([held, dummy.transform(test[:, 1:])])
            if penalty:
                # Leave the shared slope and intercept unpenalized.
                x0 = np.column_stack([np.ones(len(x)), train])
                x1 = np.column_stack([np.ones(len(test)), held])
                d = np.diag([0.0, 0.0] + [penalty] * (train.shape[1] - 1))
                return x1 @ np.linalg.solve(x0.T @ x0 + d, x0.T @ y)
            return LinearRegression().fit(train, y).predict(held)

        return run

    yield experiment(
        "branch-effects",
        "Partial pooling across service branches",
        "A service network models a score as a linear function of workload. It currently "
        "pools all branches without accounting for location. Branches report persistent "
        "local offsets, yet most have fewer than ten records.",
        "Minimize score RMSE on new records sampled across branches.",
        [
            "Keep one shared workload slope.",
            "A branch may contribute only a constant offset. Support branches absent during training.",
        ],
        RMSE,
        simulate(1200, branches),
        "Simulate 1,200 workloads drawn from a standard normal. Scores equal three times workload, "
        "plus a Gaussian branch effect (SD 1.5, 140 branches) and noise (SD 2.5). Random 70/30 split.",
        ("Pooled workload regression", grouped(None)),
        [
            (
                "Fixed effects",
                "Fit unpenalized branch indicators with a shared workload term.",
                "Fitting one workload slope per branch.",
                "Allow each observed branch its own intercept without shrinkage.",
                grouped(0),
            ),
            (
                "Penalized effects",
                "Penalize branch offsets with L2 weight three while leaving slope and intercept free.",
                "Applying the same penalty to the workload slope.",
                "Use a shared unregularized workload line and shrink local intercept shifts with ridge penalty three.",
                grouped(3),
            ),
        ],
        "Estimate a separate unpenalized offset only for branches with at least six training records.",
        "Unseen branches receive a zero offset. This evaluates a random record split, not transfer to entirely new branches.",
    )


def structure_cases():
    def angles(rng, n):
        direction = rng.uniform(0, 360, (n, 1))
        theta = np.deg2rad(direction[:, 0])
        return direction, 3 * np.cos(theta) + np.sin(2 * theta) + rng.normal(scale=0.5, size=n)

    def circular(x, y, test, seed):
        def basis(a):
            a = np.deg2rad(a)
            return np.column_stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)])

        return Ridge().fit(basis(x), y).predict(basis(test))

    yield experiment(
        "bearing",
        "Representing circular inputs",
        "An instrument predicts pressure response from a single bearing expressed in degrees "
        "between zero and 360. Output changes smoothly as the instrument rotates and has "
        "an asymmetric profile. The model currently uses the degree value as one ridge feature.",
        "Minimize pressure RMSE on held-out bearings.",
        [
            "Retain ridge regression with unit penalty.",
            "Produce no more than twelve features from the bearing.",
        ],
        RMSE,
        simulate(600, angles),
        "Simulate 600 uniform bearings. The noiseless response is 3 cos(θ) + sin(2θ) "
        "with angles converted to radians. Add Gaussian noise of SD 0.5. Random 70/30 split.",
        ("Raw degrees", predict(Ridge())),
        [
            (
                "Two harmonics",
                "Use sine and cosine at the first and second angular frequencies.",
                "Using only the fundamental.",
                "Represent each angle by both quadratures of one and two cycles per revolution.",
                circular,
            ),
            (
                "Sectors",
                "One-hot encode twelve equal-width angular bins over the training range.",
                "Equal-frequency cuts or an ordinal bin index.",
                "Fit one ridge coefficient for each of twelve uniform direction sectors.",
                predict(
                    make_pipeline(
                        KBinsDiscretizer(n_bins=12, strategy="uniform", encode="onehot-dense"), Ridge()
                    )
                ),
            ),
        ],
        "Use a periodic cubic spline with eight equally spaced knots in place of the angle.",
        "Harmonic features span the simulated signal exactly. Sector size would matter more for discontinuous responses.",
    )

    def monotone(rng, n):
        x = rng.uniform(-3, 3, (n, 1))
        return x, 10 * expit(2.5 * x[:, 0]) + rng.normal(size=n)

    def isotonic(x, y, test, seed):
        return IsotonicRegression(out_of_bounds="clip").fit(x.ravel(), y).predict(test.ravel())

    yield experiment(
        "dose-curve",
        "Nonlinear calibration of a saturating sensor",
        "A sensor's output generally rises with concentration, then flattens near its "
        "measurement limits. A straight line fitted to calibration pairs systematically "
        "misses the ends of the operating range.",
        "Minimize RMSE across unseen calibration pairs.",
        [
            "Use concentration alone and no additional sample metadata.",
            "Use only the original calibration pairs. Strict monotonicity is optional.",
        ],
        RMSE,
        simulate(240, monotone),
        "Simulate 240 uniform concentrations on [−3, 3], responses 10 sigmoid(2.5 x) "
        "and additive standard normal error. Random 70/30 split.",
        ("Straight line", predict(LinearRegression())),
        [
            (
                "Isotonic fit",
                "Fit least squares isotonic regression with clipping outside the training input range.",
                "A constrained parametric sigmoid.",
                "Pool adjacent concentration levels that violate the ordering and clamp at endpoint values.",
                isotonic,
            ),
            (
                "Cubic B-spline",
                "Fit least squares on an unpenalized cubic B-spline basis with five uniform knots.",
                "A single global polynomial.",
                "Place five equally spaced knots across training concentrations and regress on cubic spline features.",
                predict(
                    make_pipeline(SplineTransformer(n_knots=5, include_bias=False), LinearRegression())
                ),
            ),
        ],
        "Fit a four-parameter sigmoid directly by nonlinear least squares.",
        "The unconstrained smoother may reverse direction locally. RMSE alone does not enforce monotonicity.",
    )

    def panels(rng, n):
        x = rng.normal(size=(n, 80))
        weights = rng.normal(size=(6, 5))
        y = x[:, :6] @ weights + rng.normal(scale=1.2, size=(n, 5))
        return x, y

    yield experiment(
        "shared-support",
        "Joint modeling of related outputs",
        "Eighty sensor channels are available for fewer than eighty labeled samples. "
        "Engineers need five continuous quality scores for each sample. They believe the "
        "same small set of sensors drives all five outputs, with different coefficients. "
        "The current estimator is ridge regression for each score.",
        "Minimize the unweighted mean of held-out RMSEs across the five scores.",
        [
            "Keep an affine predictor for every output.",
            "Train on the same matrix of complete labels and sensor readings.",
        ],
        ("mean per-output RMSE", False, metrics.root_mean_squared_error),
        simulate(105, panels),
        "Simulate 105 standard normal vectors of dimension 80. The first six rows of an 80 by 5 "
        "coefficient matrix have independent standard normal entries, the rest are zero. "
        "Add normal noise of SD 1.2 per score. Random 70/30 split.",
        ("Independent ridge objectives", predict(Ridge())),
        [
            (
                "Independent sparsity",
                "Apply elementwise L1 penalties with alpha 0.2 independently per output.",
                "Group penalties tying sensors across outputs.",
                "Fit five ordinary lasso regressions with penalty 0.2 and allow different selected channels.",
                predict(Lasso(alpha=0.2)),
            ),
            (
                "Joint sparsity",
                "Apply a sum of row L2 norms across the coefficient matrix with alpha 0.4.",
                "An elementwise L1 penalty.",
                "Fit a multi-task lasso at 0.4 that selects or suppresses each sensor's coefficients as a group.",
                predict(MultiTaskLasso(alpha=0.4)),
            ),
        ],
        "Fit reduced-rank regression by restricting the output coefficient matrix to rank three.",
        "The common support is built into this simulation. Penalty strengths are fixed, so differences include regularization choices.",
    )

    def extrapolation(seed):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 1, (300, 1))
        test = rng.uniform(1, 1.3, (120, 1))

        def response(a):
            return 1 + 3 * a[:, 0] + 2 * a[:, 0] ** 2 + rng.normal(scale=0.15, size=len(a))

        return x, test, response(x), response(test)

    yield experiment(
        "outside-range",
        "Extrapolation beyond the calibration range",
        "A forest regressor predicts power draw from load. Lab measurements cover loads "
        "from zero to one, with a smooth upward trend that steepens at high loads. "
        "An upcoming experiment requires estimates between one and 1.3.",
        "Minimize power RMSE over the higher-load test range.",
        [
            "No labels above one are available during fitting.",
            "Retain load as the only input and avoid external physical constants.",
        ],
        RMSE,
        extrapolation,
        "Simulate uniform loads, 300 training rows on [0, 1] and 120 evaluation rows on [1, 1.3]. "
        "Power equals 1 + 3x + 2x² plus normal noise of SD 0.15.",
        ("Random forest with 50 trees", predict(RandomForestRegressor(n_estimators=50))),
        [
            (
                "Global curvature",
                "Fit an unregularized quadratic polynomial including linear and squared load.",
                "Only a local polynomial near the boundary.",
                "Regress power on load and its square with one intercept across the whole range.",
                predict(make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression())),
            ),
            (
                "Linear spline continuation",
                "Fit a cubic B-spline with five uniform knots and extend linearly beyond its terminal knot.",
                "Holding the last fitted value constant.",
                "Learn a five-knot cubic spline and continue its endpoint tangent for larger loads.",
                predict(
                    make_pipeline(
                        SplineTransformer(n_knots=5, include_bias=False, extrapolation="linear"),
                        LinearRegression(),
                    )
                ),
            ),
        ],
        "Fit a straight line using only calibration loads in the upper quarter of the training range.",
        "The synthetic curve retains its quadratic form outside the observed interval. Real devices may enter a different regime.",
    )

    def plants(seed):
        rng = np.random.default_rng(seed)

        def plant(n, sign):
            stable, latent, error, noise = rng.normal(size=(4, n))
            response = stable + latent + 0.2 * error
            proxy = sign * (stable + latent) + noise
            return np.column_stack([stable, proxy]), response

        large, yl = plant(900, 1)
        small, ys = plant(100, -1)
        test, truth = plant(400, -0.5)
        return np.vstack([large, small]), test, np.r_[yl, ys], truth

    def transfer(mode):
        def run(x, y, test, seed):
            if mode == "equal":
                weights = np.r_[np.repeat(1 / 900, 900), np.repeat(1 / 100, 100)]
                return LinearRegression().fit(x, y, sample_weight=weights).predict(test)
            if mode == "small":
                return LinearRegression().fit(x[900:], y[900:]).predict(test)
            return LinearRegression().fit(x[:, :1], y).predict(test[:, :1])

        return run

    yield experiment(
        "plant-transfer",
        "Regression under a changed sensor convention",
        "A pooled linear estimator predicts a process reading from one stable measurement "
        "and a second, noisier instrument. Its association with the outcome reverses sign "
        "between a large plant with 900 records and a small plant with 100. A new plant "
        "follows the small plant's convention but the instrument signal is weaker.",
        "Minimize reading RMSE at the new plant.",
        [
            "Use no target examples during fitting.",
            "Deploy a single affine regression on one or both existing measurements.",
        ],
        RMSE,
        plants,
        "Simulate a stable standard normal input plus an independent standard normal latent signal. Outcome is their sum plus independent noise of SD 0.2. "
        "The proxy is independent unit Gaussian noise plus a plant-specific multiple of the noiseless sum (1 and −1 in training, −0.5 in 400 test rows).",
        ("Record-weighted pooled least squares", predict(LinearRegression())),
        [
            (
                "Site balance",
                "Give each source plant half the total loss weight and refit one common regression.",
                "Averaging coefficients of separately fitted regressions.",
                "Weight each record inversely to its plant's sample count in pooled least squares.",
                transfer("equal"),
            ),
            (
                "Matching site",
                "Use only the 100 rows from the plant with matching instrument sign.",
                "Keeping any large-plant rows.",
                "Learn both slopes from the small plant alone.",
                transfer("small"),
            ),
            (
                "Stable input only",
                "Drop the sign-changing instrument and fit on the stable input across both plants.",
                "Flipping measurements from one plant.",
                "Pool all rows but remove the unreliable channel from the regression.",
                transfer("stable"),
            ),
        ],
        "Reverse the large plant's second measurement before fitting both inputs on all rows.",
        "The shifting instrument is a simulated simultaneous noisy reading, available at prediction time. This is a transfer stress test.",
    )


def generate():
    yield from wine_cases()
    yield from iris_cases()
    yield from diagnostic_cases()
    yield from regression_cases()
    yield from binary_cases()
    yield from response_cases()
    yield from structure_cases()
