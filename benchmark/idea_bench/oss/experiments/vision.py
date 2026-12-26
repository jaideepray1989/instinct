"""Paired quality experiments on optical digits and controlled image and cluster simulations."""

from pathlib import Path

import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn import datasets
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.manifold import Isomap, trustworthiness
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    calinski_harabasz_score,
    f1_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import normalize
from sklearn.random_projection import GaussianRandomProjection
from sklearn.semi_supervised import LabelSpreading

ASSETS = (Path(datasets.__file__).parent / "data" / "digits.csv.gz",)
SEEDS = (17, 53, 101)
DIGIT_PROTOCOL = (
    "scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, "
    "random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. "
)
SIM_PROTOCOL = "Independent simulations with NumPy default_rng seeds 17, 53 and 101. "


def _case(
    slug,
    domain,
    situation,
    objective,
    constraints,
    metric,
    higher,
    protocol,
    baseline,
    variants,
    miss,
    notes,
    readings,
):
    scores = np.array(readings, dtype=float)
    if scores.shape != (3, len(variants) + 1) or not np.isfinite(scores).all():
        raise ValueError(f"Missing or invalid paired measurements for {slug}")
    return {
        "slug": slug,
        "domain": domain,
        "situation": situation,
        "objective": objective,
        "constraints": constraints,
        "metric": metric,
        "higher": higher,
        "protocol": protocol,
        "baseline": (baseline, scores[:, 0].tolist()),
        "variants": [(*spec, scores[:, i].tolist()) for i, spec in enumerate(variants, 1)],
        "miss": miss,
        "notes": notes,
    }


def _digit_splits():
    data = datasets.load_digits()
    x, y = data.images / 16.0, data.target
    folds = StratifiedKFold(3, shuffle=True, random_state=1978)
    for seed, (train, test) in zip(SEEDS, folds.split(x, y)):
        yield x[train], y[train], x[test], y[test], seed


def _flat(x):
    return x.reshape(len(x), -1)


def _accuracy(train, labels, test, truth):
    near = cdist(_flat(test), _flat(train), "sqeuclidean").argmin(axis=1)
    return np.mean(labels[near] == truth)


def _shift(image, offset):
    return ndi.shift(image, offset, order=1, mode="constant")


def _center(images, mass):
    result = []
    for image in images:
        if mass:
            center = np.array(ndi.center_of_mass(image))
        else:
            box = np.argwhere(image > 0.25)
            center = (box.min(axis=0) + box.max(axis=0)) / 2
        result.append(_shift(image, 3.5 - center))
    return np.array(result)


def _recognition(train, y, test, truth, seed):
    rng = np.random.default_rng(seed)
    shifted = np.array([_shift(im, rng.integers(-1, 2, 2)) for im in test])
    alignment = [
        _accuracy(train, y, shifted, truth),
        *[_accuracy(_center(train, m), y, _center(shifted, m), truth) for m in (True, False)],
    ]

    def turn(images, angle):
        return ndi.rotate(images, angle, axes=(1, 2), reshape=False, order=1)

    rng = np.random.default_rng(seed)
    rotated = np.array([turn(im[None], rng.uniform(-30, 30))[0] for im in test])
    turns = np.concatenate([train, turn(train, -20), turn(train, 20)])
    slants = [
        ndi.affine_transform(train, [[1, 0, 0], [0, 1, 0], [0, s, 1]], offset=(0, 0, -3.5 * s), order=1)
        for s in (-0.35, 0.35)
    ]
    rotation = [
        _accuracy(train, y, rotated, truth),
        _accuracy(turns, np.tile(y, 3), rotated, truth),
        _accuracy(np.concatenate([train, *slants]), np.tile(y, 3), rotated, truth),
    ]

    rng = np.random.default_rng(seed)
    random, centroids, farthest = [], [], []
    for digit in range(10):
        samples = _flat(train[y == digit])
        random.extend(samples[rng.choice(len(samples), size=6, replace=False)])
        centroids.extend(KMeans(6, n_init=5, random_state=seed).fit(samples).cluster_centers_)
        selected = [samples[np.argmin(np.linalg.norm(samples - samples.mean(axis=0), axis=1))]]
        for _ in range(5):
            selected.append(samples[cdist(samples, selected).min(axis=1).argmax()])
        farthest.extend(selected)
    prototypes = [
        _accuracy(np.array(bank), np.repeat(np.arange(10), 6), test, truth)
        for bank in (random, centroids, farthest)
    ]

    x, z = _flat(train), _flat(test)
    means = np.array([x[y == digit].mean(axis=0) for digit in range(10)])
    covariance = [
        _accuracy(means, np.arange(10), z, truth),
        GaussianNB().fit(x, y).score(z, truth),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x, y).score(z, truth),
    ]

    rng = np.random.default_rng(seed)
    labeled = np.concatenate(
        [rng.choice(np.where(y == digit)[0], 3, replace=False) for digit in range(10)]
    )
    partial = np.full_like(y, -1)
    partial[labeled] = y[labeled]
    sparse = [
        _accuracy(x[labeled], y[labeled], z, truth),
        LabelSpreading(kernel="knn", n_neighbors=16, max_iter=100).fit(x, partial).score(z, truth),
        LabelSpreading(kernel="rbf", gamma=0.5, max_iter=100).fit(x, partial).score(z, truth),
    ]

    normal = x[y != 8]
    lof = LocalOutlierFactor(n_neighbors=15, novelty=True).fit(normal)
    forest = IsolationForest(n_estimators=100, random_state=seed).fit(normal)
    novelty = [
        roc_auc_score(truth == 8, scores)
        for scores in (
            np.linalg.norm(z - normal.mean(axis=0), axis=1),
            -forest.score_samples(z),
            -lof.score_samples(z),
        )
    ]
    return alignment, rotation, prototypes, covariance, sparse, novelty


def _restoration(train, _, test, truth, seed):
    def mse(target, *outputs):
        return [np.mean((target - out.clip(0, 1)) ** 2) for out in outputs]

    def blur(x, amount):
        return ndi.gaussian_filter(x, (0, amount, amount))

    rng = np.random.default_rng(seed)
    impulse = test.copy()
    draw = rng.random(test.shape)
    impulse[draw < 0.08] = 0
    impulse[draw > 0.92] = 1
    median = ndi.median_filter(impulse, (1, 3, 3))
    spikes = mse(test, impulse, median, np.where(abs(impulse - median) > 0.7, median, impulse))

    rng = np.random.default_rng(seed)
    noisy = _flat(test) + rng.normal(0, 0.25, _flat(test).shape)
    x, z = _flat(train), _flat(test)
    neighbors = np.argsort(cdist(noisy, x), axis=1)[:, :5]
    noise = mse(z, noisy, x[neighbors].mean(axis=1), _flat(blur(noisy.reshape(test.shape), 0.6)))

    missing = np.tile(np.arange(8) == 4, 8)
    predicted = Ridge(alpha=1.0).fit(x[:, ~missing], x[:, missing]).predict(z[:, ~missing])
    stripe = mse(
        test[:, :, 4], train[:, :, 4].mean(axis=0), (test[:, :, 3] + test[:, :, 5]) / 2, predicted
    )

    rng = np.random.default_rng(seed)
    # Periodic convolution has the same sampled transfer function in both axes.
    freq = fft.fftfreq(8)
    radius2 = freq[:, None] ** 2 + freq[None, :] ** 2
    transfer = np.exp(-2 * np.pi**2 * 0.9**2 * radius2)
    optical = fft.ifft2(fft.fft2(test) * transfer).real + rng.normal(0, 0.03, test.shape)
    deblur = mse(
        test,
        optical,
        optical + 1.5 * (optical - blur(optical, 1.0)),
        fft.ifft2(fft.fft2(optical) * transfer / (transfer**2 + 0.02)).real,
    )

    def down(images):
        return images.reshape(-1, 4, 2, 4, 2).mean(axis=(2, 4))

    low = down(test)
    upscale = mse(
        test,
        low.repeat(2, axis=1).repeat(2, axis=2),
        ndi.zoom(low, (1, 2, 2), order=3, grid_mode=True, mode="nearest"),
        Ridge(alpha=0.1).fit(_flat(down(train)), x).predict(_flat(low)).reshape(test.shape),
    )

    model = PCA(n_components=10, svd_solver="full").fit(x)
    coeff = fft.dctn(test, axes=(1, 2), norm="ortho")
    idx = np.arange(8)
    triangle = idx[:, None] + idx[None, :] <= 3
    rectangle = (idx[:, None] < 5) & (idx[None, :] < 2)
    transform = mse(
        z,
        *[_flat(fft.idctn(coeff * mask, axes=(1, 2), norm="ortho")) for mask in (rectangle, triangle)],
        model.inverse_transform(model.transform(z)),
    )

    def quantize(levels):
        return levels[np.abs(test[..., None] - levels).argmin(axis=-1)]

    levels = KMeans(n_clusters=4, n_init=5, random_state=seed).fit(x.reshape(-1, 1))
    palette = mse(
        test,
        quantize(np.linspace(0, 1, 4)),
        quantize(np.arange(1, 8, 2) / 8),
        quantize(levels.cluster_centers_.ravel()),
    )

    rng = np.random.default_rng(seed)
    gain = rng.uniform(0.35, 0.9, size=(len(test), 1, 1))
    offset = rng.uniform(0, 0.3, size=gain.shape)
    scan = gain * test + offset + rng.normal(0, 0.03, test.shape)
    threshold = scan.mean(axis=(1, 2), keepdims=True)
    extremes = (scan.max(axis=(1, 2), keepdims=True) + scan.min(axis=(1, 2), keepdims=True)) / 2
    mask = [
        f1_score(z.ravel() >= 0.5, scan.ravel() >= np.broadcast_to(t, test.shape).ravel())
        for t in (0.5, threshold, extremes)
    ]
    return spikes, noise, stripe, deblur, upscale, transform, palette, mask


def _spatial(seed):
    """Report one mean per decision per independently simulated batch of 48 scenes."""
    side = 48
    yy, xx = np.indices((side, side))
    rng = np.random.default_rng(seed)
    counts, edges, angles, points, shifts, bands = [], [], [], [], [], []

    def distance(point):
        y, x = point
        return (yy - y) ** 2 + (xx - x) ** 2

    def peak(image):
        return np.array(np.unravel_index(image.argmax(), image.shape))

    def center_count(field, minimum):
        maxima = field == ndi.maximum_filter(field, size=5)
        return ndi.label(maxima & (field > minimum))[1]

    for _ in range(48):
        n = rng.integers(7, 15)
        spots = sum(np.exp(-distance(center) / 8) for center in rng.uniform(5, 43, (n, 2)))
        spots += rng.normal(0, 0.08, spots.shape)
        mask = spots > 0.45
        counts.append(
            [
                abs(n - value)
                for value in (
                    ndi.label(mask)[1],
                    center_count(ndi.gaussian_filter(spots, 1.0), 0.45),
                    center_count(ndi.distance_transform_edt(mask), 1.5),
                )
            ]
        )

        disk = distance(rng.uniform(16, 32, 2)) < rng.uniform(6, 14) ** 2
        boundary = ndi.binary_dilation(disk) ^ ndi.binary_erosion(disk)
        blurred = ndi.gaussian_filter(disk.astype(float), 1.2)
        image = blurred + rng.normal(0, 0.2, disk.shape)
        edges.append(
            [
                average_precision_score(boundary.ravel(), score.ravel())
                for score in (
                    np.hypot(*np.gradient(image)),
                    np.hypot(ndi.sobel(image, axis=0), ndi.sobel(image, axis=1)),
                    ndi.gaussian_gradient_magnitude(image, 1.5),
                )
            ]
        )

        angle = rng.uniform(0, np.pi)
        phase = 2 * np.pi * (xx * np.cos(angle) + yy * np.sin(angle)) / rng.uniform(5, 10)
        texture = np.cos(phase + rng.uniform(0, 2 * np.pi)) + rng.normal(0, 1.0, disk.shape)

        def axis_angle(field):
            dy, dx = np.gradient(field)
            return np.angle(np.sum((dx + 1j * dy) ** 2)) / 2

        ky, kx = peak(np.abs(fft.fftshift(fft.fft2(texture - texture.mean())))) - side // 2
        angles.append(
            [
                np.rad2deg(abs((theta - angle + np.pi / 2) % np.pi - np.pi / 2))
                for theta in (
                    axis_angle(texture),
                    axis_angle(ndi.gaussian_filter(texture, 1)),
                    np.arctan2(ky, kx),
                )
            ]
        )

        point = rng.uniform(7, 41, size=2)
        illumination = np.sum(rng.uniform(-0.03, 0.03, size=(2, 1, 1)) * [yy, xx], axis=0)
        raw = illumination + np.exp(-distance(point) / 8) + rng.normal(0, 0.30, disk.shape)
        smooth = ndi.gaussian_filter(raw, 1.5)
        points.append(
            [
                np.linalg.norm(point - peak(field))
                for field in (raw, smooth, smooth - ndi.gaussian_filter(raw, 4))
            ]
        )

        delta = rng.integers(-6, 7, 2)
        moved = np.roll(blurred, delta, axis=(0, 1)) + rng.normal(0, 0.12, disk.shape)
        reference = blurred + rng.normal(0, 0.12, disk.shape)
        product = fft.fft2(moved) * fft.fft2(reference).conj()

        def offset(cross):
            return peak(fft.fftshift(fft.ifft2(cross).real)) - side // 2

        center_delta = np.array(ndi.center_of_mass(moved.clip(min=0))) - ndi.center_of_mass(
            reference.clip(min=0)
        )
        shifts.append(
            [
                np.linalg.norm(delta - est)
                for est in (
                    center_delta,
                    offset(product),
                    offset(product / np.maximum(abs(product), 1e-12)),
                )
            ]
        )

        banded = blurred + 0.20 * np.cos(2 * np.pi * yy / 4 + rng.uniform(0, 2 * np.pi))
        spectrum = fft.fft2(banded)
        spectrum[[side // 4, -side // 4], 0] = 0
        bands.append(
            [
                np.mean((field - blurred) ** 2)
                for field in (
                    banded,
                    ndi.uniform_filter1d(banded, 4, axis=0, mode="wrap"),
                    fft.ifft2(spectrum).real,
                )
            ]
        )
    return [np.mean(values, axis=0) for values in (counts, edges, angles, points, shifts, bands)]


def _mixing(seed):
    rng = np.random.default_rng(seed)
    sources = np.stack(
        [rng.laplace(size=4096), rng.uniform(-1, 1, 4096), rng.binomial(1, 0.25, 4096)], axis=1
    )
    mixed = sources @ np.array([[1, 0.8, 0.4], [0.6, -1.2, 0.8], [0.9, 0.5, -1.4]])
    mixed += rng.normal(0, 0.1, mixed.shape)

    def quality(recovered):
        rho = np.abs(np.corrcoef(sources.T, recovered.T)[:3, 3:])
        rows, cols = linear_sum_assignment(-rho)
        return rho[rows, cols].mean()

    return [
        quality(mixed),
        quality(PCA(3, whiten=True, svd_solver="full").fit_transform(mixed)),
        quality(FastICA(3, random_state=seed, max_iter=500).fit_transform(mixed)),
    ]


def _clusters(seed):
    def kmeans(x, k):
        return KMeans(k, n_init=5, random_state=seed).fit_predict(x)

    x, truth = datasets.make_moons(n_samples=400, noise=0.07, random_state=seed)
    moon = [
        adjusted_rand_score(truth, pred)
        for pred in (
            kmeans(x, 2),
            AgglomerativeClustering(2, linkage="average").fit_predict(x),
            SpectralClustering(
                2, affinity="nearest_neighbors", n_neighbors=20, random_state=seed
            ).fit_predict(x),
        )
    ]

    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [
            rng.normal(size=(200, 2)) * [1.8, 0.25] + [0, 0],
            rng.normal(size=(200, 2)) * [0.25, 1.8] + [2, 1.6],
            rng.normal(size=(200, 2)) * [1.0, 1.0] + [-1.0, 3.0],
        ]
    )
    shape = [
        adjusted_rand_score(np.repeat(np.arange(3), 200), labels)
        for labels in (
            kmeans(x, 3),
            *[
                GaussianMixture(3, covariance_type=kind, n_init=5, random_state=seed).fit_predict(x)
                for kind in ("tied", "full")
            ],
        )
    ]

    signatures = rng.uniform(0.1, 1, (5, 10))
    labels = np.repeat(np.arange(5), 100)
    spectra = signatures[labels] * rng.lognormal(0, 0.7, (len(labels), 1)) + rng.normal(
        0, 0.10, (len(labels), 10)
    )
    gain = [
        adjusted_rand_score(labels, kmeans(matrix, 5))
        for matrix in (
            spectra,
            normalize(spectra),
            spectra / spectra.std(axis=0),
        )
    ]

    errors = []
    for _ in range(12):
        count = rng.integers(3, 7)
        centers = np.arange(count) * (2 * np.pi / count)
        locations = np.stack([np.sin(centers), np.cos(centers)], axis=1) * 5
        x = np.repeat(locations, 40, axis=0) + rng.normal(size=(40 * count, 2)) * [1.6, 0.45]
        criteria = []
        for k in range(2, 8):
            z = kmeans(x, k)
            mixture = GaussianMixture(k, random_state=seed, n_init=2, max_iter=300).fit(x)
            criteria.append([calinski_harabasz_score(x, z), silhouette_score(x, z), -mixture.bic(x)])
        errors.append(abs(count - (np.argmax(criteria, axis=0) + 2)))

    train = rng.normal(size=(48, 32))
    test = rng.normal(size=(400, 32))
    orthogonal = np.linalg.qr(rng.normal(size=(32, 32)))[0]
    target = train @ orthogonal + rng.normal(0, 0.3, size=train.shape)
    expected = test @ orthogonal + rng.normal(0, 0.3, size=test.shape)
    calibration = [
        np.mean((prediction - expected) ** 2)
        for prediction in (
            test,
            test @ orthogonal_procrustes(train, target)[0],
            Ridge(alpha=1.0, fit_intercept=False).fit(train, target).predict(test),
        )
    ]
    return moon, shape, gain, np.mean(errors, axis=0), calibration


def _map(train, _, test, truth, seed):
    x, z = _flat(train), _flat(test)
    projections = (
        GaussianRandomProjection(n_components=2, random_state=seed),
        PCA(n_components=2, svd_solver="full"),
        Isomap(n_components=2, n_neighbors=10, eigen_solver="dense"),
    )
    return [
        trustworthiness(z, projection.fit(x).transform(z), n_neighbors=10) for projection in projections
    ]


def _recognition_cases():
    alignment, rotation, prototypes, covariance, sparse, novelty = zip(
        *[_recognition(*split) for split in _digit_splits()]
    )
    yield _case(
        "registration",
        "handwriting alignment",
        "A nearest-neighbor digit reader uses Euclidean distance between 8 by 8 grayscale patches. "
        "The training crops are centered, but a new scanner displaces each axis by up to one pixel.",
        "Maximize held-out digit accuracy under the scanner shift.",
        [
            "Apply the same deterministic preprocessing to stored and query crops.",
            "Keep one stored crop per example, the input size and the 1-NN rule.",
        ],
        "accuracy",
        True,
        DIGIT_PROTOCOL + "Translate each test axis independently by a uniform integer in {-1, 0, 1}. "
        "Use zero-filled bilinear shifts to align centers to (3.5, 3.5).",
        "No alignment",
        [
            (
                "Center on intensity mass",
                "Translate the intensity-weighted centroid to the crop center.",
                "Exclude centering by the outermost active pixels.",
                "Compute the gray-value center of gravity of each crop and shift it to the midpoint.",
            ),
            (
                "Center on a tight box",
                "Center the box enclosing pixels brighter than 25% of full scale.",
                "Exclude weighted means of coordinates and cropping followed by resizing.",
                "Find extrema in both axes above quarter intensity and move their midpoint to the center.",
            ),
        ],
        "Center the single brightest pixel in each patch before storing or querying it.",
        "Resampling may discard strokes at the boundary. Real crop errors may include rotation.",
        alignment,
    )
    yield _case(
        "tilt",
        "training augmentation for rotated digits",
        "Training images show upright handwritten digits. Query crops can be rotated in either direction "
        "by up to 30 degrees. The reader finds the closest stored grayscale example in Euclidean distance.",
        "Maximize accuracy on rotated queries.",
        [
            "Use at most two extra views per training crop and preserve the original.",
            "Keep queries untouched, the canvas at 8 by 8 and prediction at one nearest neighbor.",
        ],
        "accuracy",
        True,
        DIGIT_PROTOCOL
        + "Rotate queries by angles uniform on [-30, 30] degrees. All transforms use first-order "
        "interpolation about the patch center with zero padding.",
        "Store originals only",
        [
            (
                "Rotated views",
                "Add two copies rotated by plus and minus 20 degrees.",
                "Exclude reflections and slant changes without rigid rotation.",
                "Put one clockwise and one counterclockwise twenty-degree copy in the reference set.",
            ),
            (
                "Sheared views",
                "Add opposite horizontal shears with slope magnitude 0.35 about mid-height.",
                "Exclude rigid rotation and vertical shears.",
                "Generate two extra samples by offsetting each row sideways by ±0.35 times its signed distance from center.",
            ),
        ],
        "Keep training examples intact and average the query's distances over five test rotations.",
        "The nuisance distribution is specified in advance and may favor transformations of that kind.",
        rotation,
    )
    yield _case(
        "exemplars",
        "prototype selection under a memory cap",
        "An embedded handwriting reader has room for exactly six grayscale templates per digit. "
        "It currently draws them uniformly without replacement within each class.",
        "Maximize held-out recognition accuracy with the fixed template budget.",
        [
            "Use only labeled training images to build the 60 templates.",
            "Do not change the Euclidean nearest-template decision or add a feature extractor.",
        ],
        "accuracy",
        True,
        DIGIT_PROTOCOL + "All template construction is independent per class.",
        "Six random templates per class",
        [
            (
                "Cluster representatives",
                "Use the six K-means centroids of each class as templates.",
                "Exclude replacing each center with an observed image.",
                "Run K-means separately on each digit with k=6 and store the resulting average images.",
            ),
            (
                "Greedy coverage",
                (
                    "Start with the sample nearest the class mean, then repeatedly pick "
                    "the sample farthest from its closest selected exemplar."
                ),
                "Exclude picking all six farthest from the global mean in one step.",
                "Seed with the most central example and add the point with largest distance to the current set until six remain.",
            ),
        ],
        "Use six medoids per class minimizing the sum of distances to the closest retained observation.",
        "K-means uses five initializations. Equal numbers of templates need not imply equal storage precision.",
        prototypes,
    )
    yield _case(
        "pixel-model",
        "class-conditional digit modeling",
        "A classifier stores one mean image per digit and picks the closest mean by squared error. "
        "Some pixels have almost no variance and several neighboring strokes move together.",
        "Maximize held-out top-one digit accuracy.",
        [
            "Keep all 64 raw intensity features and a single statistical component per class.",
            "Estimate statistics only on training samples. No augmentation or ensembles.",
        ],
        "accuracy",
        True,
        DIGIT_PROTOCOL + "Fit GaussianNB or least-squares LDA with empirical class priors.",
        "Euclidean nearest class mean",
        [
            (
                "Class-specific diagonal model",
                "Fit a Gaussian naive Bayes model with class-wise pixel variances.",
                "Exclude a full covariance matrix or pooling all variances across classes.",
                "Score each digit with the product of per-pixel normal likelihoods learned separately for that digit.",
            ),
            (
                "Regularized pooled discriminant",
                (
                    "Use linear discriminant analysis with automatic "
                    "covariance shrinkage and shared within-class covariance."
                ),
                "Exclude quadratic discriminants and unregularized covariance inversion.",
                "Fit shrinkage LDA so class scores account for correlations estimated jointly across digits.",
            ),
        ],
        "Fit a separate regularized full covariance for every digit and compare quadratic likelihood scores.",
        "Priors and covariance assumptions both change from the nearest mean rule.",
        covariance,
    )
    yield _case(
        "few-labels",
        "semi-supervised image classification",
        "A digit reader has three labeled scans per digit and a larger pool of unlabeled scans from "
        "the same training collection. It currently copies the label of the closest labeled image.",
        "Maximize accuracy on future scans excluded from the unlabeled pool.",
        [
            "Keep the label budget at 30, with no queries for additional labels.",
            "Use Euclidean pixel geometry. Do not use any test images to fit the model.",
        ],
        "accuracy",
        True,
        DIGIT_PROTOCOL
        + "Sample three training labels per class without replacement. Hide all other training labels. "
        "LabelSpreading uses alpha=0.2 and up to 100 iterations.",
        "1-NN on the labeled subset alone",
        [
            (
                "Neighborhood diffusion",
                "Apply soft-clamped label spreading on a 16-nearest-neighbor graph.",
                "Exclude direct voting over labeled neighbors and fully connected Gaussian graphs.",
                "Build a graph connecting each training image to its 16 closest scans and diffuse the labels with soft clamping.",
            ),
            (
                "Dense diffusion",
                "Apply soft-clamped label spreading using an RBF affinity with gamma 0.5.",
                "Exclude sparsifying the similarities to a nearest-neighbor graph.",
                "Spread class scores over all training pairs with weights exp(-0.5 times squared distance), retaining a soft label anchor.",
            ),
        ],
        "Fit a linear classifier and iteratively retrain it on its own high-confidence predictions.",
        "Stratified seed selection assumes balanced labeling is possible. There are no unrelated classes in the pool.",
        sparse,
    )
    yield _case(
        "novelty",
        "unseen character detection",
        "A scanning line accepts nine familiar digit classes. A new digit may appear along with normal "
        "traffic. The current novelty score is distance to the overall mean of accepted crops.",
        "Maximize held-out AUROC for identifying the unfamiliar digit.",
        [
            "Fit one unsupervised detector using only unlabeled accepted training crops.",
            "Use the raw 64 intensities and return one continuous anomaly score per new crop.",
        ],
        "novelty AUROC",
        True,
        DIGIT_PROTOCOL
        + "Remove every eight from training. Score all held-out crops with eights as positives, "
        "using Euclidean mean distance or negated detector score_samples.",
        "Distance from the training mean",
        [
            (
                "Isolation trees",
                "Use an isolation forest with 100 trees to score each query by isolation depth.",
                "Exclude a supervised random forest or density estimated from nearest neighbors.",
                "Rank scans with a hundred random partition trees that flag points isolated in few splits.",
            ),
            (
                "Local density ratio",
                "Fit local outlier factor in novelty mode with 15 neighbors.",
                "Exclude plain nearest distance or fitting LOF on the combined train and query set.",
                "Learn a 15-neighbor LOF detector on familiar scans and score unseen crops against those local densities.",
            ),
        ],
        "Fit a one-class support vector machine with a Gaussian kernel and rank by negative signed distance.",
        "Only digit eight is withheld. A centrally located new class can invert the global distance ranking.",
        novelty,
    )


def _restoration_cases():
    spikes, noise, stripe, deblur, upscale, transform, palette, mask = zip(
        *[_restoration(*split) for split in _digit_splits()]
    )
    mse = "mean squared intensity error"
    bounded = DIGIT_PROTOCOL + "Clip estimates to [0, 1] before measuring error on held-out pixels. "
    yield _case(
        "impulses",
        "impulse noise restoration",
        "The scanner occasionally replaces a pixel with either extreme of the grayscale range. "
        "Thin strokes in 8 by 8 digit patches can look like isolated dark or bright defects.",
        "Minimize mean squared error against the clean held-out images.",
        [
            "Use a single pass with a 3 by 3 neighborhood and reflected edges.",
            "Process each patch independently without labels, training data or a corruption mask.",
        ],
        mse,
        False,
        bounded + "With independent probability 0.08 each, set a pixel to black or white.",
        "Pass the corrupted scan through",
        [
            (
                "Median everywhere",
                "Replace every pixel by its 3 by 3 median.",
                "Exclude switching between the input and median according to residual size.",
                "Write the fifth ordered sample in each 3 by 3 window to the central pixel unconditionally.",
            ),
            (
                "Selective median",
                "Use the neighborhood median only if the absolute residual exceeds 0.70 of full scale.",
                "Exclude absolute brightness thresholds and unconditional filtering.",
                "Keep a pixel unless its gap from the local median exceeds 70% of the range, then substitute that median.",
            ),
        ],
        "Replace each pixel by a trimmed mean after discarding the brightest and darkest samples in its window.",
        "Only isolated independent corruptions are simulated. No missing blocks or optical blur are included.",
        spikes,
    )
    yield _case(
        "read-noise",
        "denoising with clean reference scans",
        "A sensor adds approximately independent Gaussian noise to low-resolution glyph images. "
        "An archive of clean, unpaired glyphs from the same alphabet is available.",
        "Minimize pixel MSE between restored and clean held-out glyphs.",
        [
            "Use one noisy 8 by 8 measurement per query and no class labels.",
            "Do not include the clean evaluation glyphs in the reference archive.",
        ],
        mse,
        False,
        bounded + "Add zero-mean Gaussian noise with standard deviation 0.25 before restoration.",
        "Clip the noisy input",
        [
            (
                "Reference averaging",
                "Average the five clean training images nearest the noisy query in Euclidean distance.",
                "Exclude matching within-image patches or weighting neighbors by distance.",
                "Find the five closest full glyphs in the clean library and return their unweighted pixel average.",
            ),
            (
                "Gaussian smoothing",
                "Convolve the noisy crop with a Gaussian of sigma 0.6 pixels.",
                "Exclude matching against other scans or using a nonlinear median filter.",
                "Blur each scan spatially with a 0.6-pixel standard deviation Gaussian kernel.",
            ),
        ],
        "Estimate a low-rank subspace on the archive and project each noisy crop onto it.",
        "Retrieval has access to clean examples and a larger memory budget. Pixel error does not measure legibility.",
        noise,
    )
    yield _case(
        "dead-column",
        "failed scanner column imputation",
        "One fixed sensor column, the fifth of eight, has failed. A fallback fills each missing "
        "entry with its average at that location in a clean digit archive.",
        "Minimize held-out squared error on the eight missing pixels alone.",
        [
            "Leave the other seven columns unchanged.",
            "Use only complete training images and observed query pixels, without class labels.",
        ],
        "missing-column MSE",
        False,
        bounded + "Hide zero-based column 4 of every test image.",
        "Training mean at each missing coordinate",
        [
            (
                "Horizontal interpolation",
                "Fill each missing entry with the average of the adjoining columns in its row.",
                "Exclude vertically averaging the missing column or fitting a predictor.",
                "Interpolate halfway between the fourth and sixth sensor columns row by row.",
            ),
            (
                "Global conditional prediction",
                (
                    "Fit multi-output ridge regression with alpha 1 from all 56 visible "
                    "pixels to the eight missing entries."
                ),
                "Exclude independent local fits based only on adjacent pixels.",
                "Learn an L2-regularized linear map with unit penalty from the remaining seven columns to the whole lost column.",
            ),
        ],
        "Copy the missing column from the one archive image closest on visible pixels.",
        "The defect location is fixed and the training archive is complete. Other masks require new fits.",
        stripe,
    )
    yield _case(
        "optics",
        "blur inversion under sensor noise",
        "An optical simulator attenuates high frequencies of tiny grayscale glyphs with a known Gaussian "
        "transfer function of width 0.9 pixels. Additive white noise follows the blur.",
        "Minimize reconstruction MSE against the clean image.",
        [
            "Use one observation, no learned prior and no class information.",
            "Preserve resolution and account for the simulator's circular convolution.",
        ],
        mse,
        False,
        bounded
        + "Multiply Fourier coefficients by exp(-2π²·0.9²·squared frequency), then add Gaussian noise of SD 0.03.",
        "Return the observed image",
        [
            (
                "Unsharp mask",
                "Add 1.5 times the residual from a sigma-one Gaussian smoothing of the observation.",
                "Exclude direct inversion of the optical transfer function.",
                "Sharpen the scan by adding back its high-pass component at gain 1.5 using a one-pixel Gaussian.",
            ),
            (
                "Damped inverse",
                "Use the Fourier filter H/(H²+0.02) for the specified real transfer H.",
                "Exclude dividing directly by H or applying only a high-pass boost.",
                "Deconvolve in frequency space with a squared transfer denominator regularized by 0.02.",
            ),
        ],
        "Divide each observed Fourier coefficient by the blur transfer without regularization.",
        "The damping assumes this noise regime. The unsharp mask uses reflected boundaries.",
        deblur,
    )
    yield _case(
        "upscale",
        "single-image resolution enhancement",
        "A low-bandwidth scanner sends a 4 by 4 thumbnail created by averaging non-overlapping 2 by 2 "
        "blocks. The decoder repeats each received intensity in a 2 by 2 square.",
        "Minimize MSE against held-out 8 by 8 originals.",
        [
            "Use exactly one thumbnail at inference and no digit labels.",
            "Paired examples may be made by applying the same downsampler to training originals only.",
        ],
        mse,
        False,
        bounded + "Downsample by area averaging. Score all 64 reconstructed pixels.",
        "Nearest replication",
        [
            (
                "Cubic resampling",
                "Upscale by a factor of two using cubic B-spline interpolation on pixel extents.",
                "Exclude linear interpolation or fitting an upsampler to digit pairs.",
                "Apply an order-three spline zoom with grid mode enabled and edge-value extension.",
            ),
            (
                "Learned linear upsampling",
                "Fit a ridge map with alpha 0.1 from all 16 thumbnail values to 64 output values.",
                "Exclude independent patch lookup and nonlinear neural upsampling.",
                "Train a multi-output linear decoder on paired thumbnails and full crops with an L2 penalty of 0.1.",
            ),
        ],
        "Interpolate the thumbnail bilinearly to double each axis.",
        "The forward model is exact block averaging without sensor noise or JPEG artifacts.",
        upscale,
    )
    yield _case(
        "transform",
        "fixed-width image transform coding",
        "A digit archive keeps ten real coefficients per 8 by 8 glyph. Its orthonormal 2D cosine coder "
        "retains a low-frequency rectangle with five vertical and two horizontal frequency indices.",
        "Minimize held-out pixel MSE after decoding.",
        [
            "Use exactly ten real coordinates per image, with no adaptive coefficient positions.",
            "A fixed shared transform and mean may be estimated from training images. No quantization.",
        ],
        mse,
        False,
        bounded + "Compare fixed DCT-II masks with full-SVD PCA fitted on clean training crops.",
        "Top-left 5 by 2 DCT block",
        [
            (
                "Triangular frequencies",
                "Keep all cosine coefficients for which the two zero-based indices sum to at most three.",
                "Exclude choosing by coefficient magnitude or rectangular truncation.",
                "Store the first four complete diagonals of the DCT starting at the DC corner.",
            ),
            (
                "Learned principal axes",
                "Encode centered crops with their first ten training principal components.",
                "Exclude fixed cosine masks and nonlinear autoencoders.",
                "Obtain a ten-dimensional PCA basis on archive images and restore their mean after linear decoding.",
            ),
        ],
        "Use a fixed set of ten two-dimensional Haar wavelet coefficients per image.",
        "This controls coordinate count only. The shared PCA basis and mean incur extra storage.",
        transform,
    )
    yield _case(
        "palette",
        "two-bit grayscale coding",
        "A display controller maps each digit pixel independently to one of four shared gray levels. "
        "The current palette spaces levels evenly from pure black through pure white.",
        "Minimize held-out squared quantization error.",
        [
            "Preserve exactly four real reconstruction levels shared across all images.",
            "Assign each pixel to its nearest level, without dithering or test-time fitting.",
        ],
        mse,
        False,
        bounded + "Training and test intensities lie on the 17-point optical digits scale.",
        "Palette 0, 1/3, 2/3, 1",
        [
            (
                "Bin centers",
                "Use the four midpoints of equal-width intervals across [0,1].",
                "Exclude equally spaced levels including both endpoints.",
                "Reconstruct pixels using 1/8, 3/8, 5/8 or 7/8 of full brightness.",
            ),
            (
                "Distribution-adapted palette",
                "Cluster all training intensities with scalar K-means at k=4.",
                "Exclude clustering whole images or computing four quantiles.",
                "Fit four one-dimensional cluster means to the training pixel histogram and use them as the palette.",
            ),
        ],
        "Choose reconstruction levels at the 12.5th, 37.5th, 62.5th and 87.5th training percentiles.",
        "Frequent black background pixels receive full weight. The objective omits subjective contrast.",
        palette,
    )
    yield _case(
        "binarize",
        "foreground extraction under exposure drift",
        "A binarizer labels pixels at or above half scale as ink. Exposure gain and background offset "
        "now vary across scans but remain constant within each crop, with light read noise.",
        "Maximize pooled held-out foreground F1 relative to clean half-scale masks.",
        [
            "Choose one global threshold per scan without labels or an external reference chart.",
            "Keep all pixels and do not process neighboring scans jointly.",
        ],
        "pixel F1",
        True,
        DIGIT_PROTOCOL
        + "Multiply each patch by a uniform gain in [0.35,0.9], add a uniform offset in [0,0.3] "
        "and independent Gaussian noise of SD 0.03. Threshold without clipping.",
        "Fixed threshold 0.5",
        [
            (
                "Mean threshold",
                "Use the arithmetic mean of the scan as its threshold.",
                "Exclude a midrange computed from two extrema.",
                "Average all 64 observed values to choose that crop's foreground cutoff.",
            ),
            (
                "Midrange threshold",
                "Use the halfway point between the darkest and brightest observed pixels.",
                "Exclude the mean over all pixels and percentile trimming.",
                "Map the crop minimum and maximum to zero and one and threshold at half of this new scale.",
            ),
        ],
        "Apply Otsu's between-class variance criterion to each crop histogram.",
        "The target is a thresholded clean image. Outliers or mostly empty crops could distort the extrema.",
        mask,
    )


def _spatial_cases():
    counts, edges, angles, points, shifts, bands = zip(*[_spatial(seed) for seed in SEEDS])
    shared = SIM_PROTOCOL + "Average over 48 independently drawn 48 by 48 fields per seed. "
    yield _case(
        "spots",
        "counting overlapping objects",
        "A counter labels connected components above intensity 0.45. Each object produces a unit-height "
        "Gaussian spot with a two-pixel standard deviation. Nearby spots frequently overlap.",
        "Minimize mean absolute error in the number of objects per frame.",
        [
            "Use a single intensity field without access to object coordinates or a training set.",
            "Count distinct detections without assuming a fixed number per frame.",
        ],
        "absolute count error",
        False,
        shared
        + "Place 7 to 14 spots uniformly at least five pixels inside the field. Add Gaussian noise "
        "of SD 0.08. Group adjacent maxima by four-connectivity using a 5 by 5 peak window.",
        "Four-connected components above 0.45",
        [
            (
                "Intensity peaks",
                "Count local maxima above 0.45 after Gaussian smoothing with sigma one.",
                "Exclude counting components of the full foreground or peaks of distance to the background.",
                "Smooth by a one-pixel Gaussian and count distinct bright peaks exceeding 0.45.",
            ),
            (
                "Interior distance peaks",
                (
                    "Threshold at 0.45, then count maxima above 1.5 of the Euclidean "
                    "distance to the nearest background pixel."
                ),
                "Exclude maxima in the grayscale image or distance from the frame center.",
                "Transform the foreground mask into distances to its exterior and count peaks deeper than 1.5 pixels.",
            ),
        ],
        "Estimate the count by dividing total frame intensity by the calibrated flux of a single spot.",
        "Nearly coincident objects can be invisible as separate peaks. Count error allows false positives to cancel misses.",
        counts,
    )
    yield _case(
        "edges",
        "noisy boundary ranking",
        "A detector ranks pixels by finite-difference gradient magnitude. Circular parts appear with "
        "mild optical blur and independent high-frequency noise, producing false edges in the background.",
        "Maximize average precision of the edge ranking against the true two-sided boundary.",
        [
            "Use one local gradient magnitude map at native resolution.",
            "Do not fit a parametric circle or use the known center or radius.",
        ],
        "boundary average precision",
        True,
        shared
        + "A binary disk of radius uniform from 6 to 14 pixels receives Gaussian blur (sigma 1.2) and "
        "noise (SD 0.2). Rank against the XOR of cross-shaped dilation and erosion of the clean disk.",
        "Magnitude of NumPy gradient",
        [
            (
                "Sobel derivatives",
                "Compute gradient magnitude from orthogonal 3 by 3 Sobel responses.",
                "Exclude a second derivative or an explicit Gaussian derivative.",
                "Combine horizontal and vertical Sobel maps with the Euclidean norm.",
            ),
            (
                "Derivative of Gaussian",
                "Take the gradient magnitude at Gaussian scale 1.5 pixels.",
                "Exclude raw Sobel responses and a Laplacian of Gaussian.",
                "Use first derivative Gaussian kernels with sigma 1.5 along both axes and combine by magnitude.",
            ),
        ],
        "Rank pixels by absolute Laplacian-of-Gaussian response at sigma 1.5.",
        "The two-sided mask rewards responses on either side. No final threshold or contour linking is tested.",
        edges,
    )
    yield _case(
        "orientation",
        "periodic texture orientation",
        "A fabric inspection camera sees a roughly sinusoidal grating with a period of five to ten pixels. "
        "A global structure tensor calculated from raw finite differences estimates its wave-vector axis, "
        "but additive noise has the same scale as the signal.",
        "Minimize mean absolute angular error in degrees, modulo 180 degrees.",
        [
            "Return one continuous or discretized direction per field without a training set.",
            "Do not use the actual frequency, phase or direction supplied by the simulator.",
        ],
        "angular error (degrees)",
        False,
        shared
        + "Draw a unit cosine with uniform orientation, phase and period and add white Gaussian noise "
        "of SD 1. Compare the normal to the stripes, identifying opposite directions.",
        "Principal orientation of the unsmoothed gradient tensor",
        [
            (
                "Smooth before gradients",
                "Apply a sigma-one Gaussian before computing the global gradient tensor.",
                "Exclude smoothing only the final tensor entries.",
                "Suppress noise with a one-pixel Gaussian, then use the original dominant gradient axis estimator.",
            ),
            (
                "Dominant Fourier bin",
                "Remove the mean and return the angle to a strongest non-DC Fourier bin.",
                "Exclude fitting a spectral ridge or interpolating sub-bin peak positions.",
                "Read the orientation of the largest discrete Fourier magnitude away from DC after mean subtraction.",
            ),
        ],
        "Estimate the direction from the autocorrelation peak nearest one grating period away.",
        "The Fourier grid discretizes orientation. Synthetic gratings have no curvature or competing directions.",
        angles,
    )
    yield _case(
        "localize",
        "bright spot localization",
        "An imager must locate a single compact source against a tilted background. Its peak intensity "
        "is one above the local background and its Gaussian width is two pixels. The brightest raw "
        "pixel sometimes lands on the bright side of the field.",
        "Minimize the average Euclidean distance to the true subpixel source center.",
        [
            "Return a single integer pixel location without fitting to neighboring frames.",
            "Use no supplied background slope or center coordinates.",
        ],
        "localization error (pixels)",
        False,
        shared
        + "Source center uniform on [7,41] in both axes. Uniform planar slopes from -0.03 to 0.03 "
        "per pixel with independent Gaussian noise of SD 0.30.",
        "Argmax of raw intensities",
        [
            (
                "Single-scale smoothing",
                "Pick the peak after a Gaussian blur of width 1.5 pixels.",
                "Exclude any explicit correction for background variation.",
                "Find the brightest pixel after smoothing the image at sigma 1.5.",
            ),
            (
                "Local background rejection",
                "Maximize a difference of Gaussians, sigma 1.5 minus sigma 4.",
                "Exclude subtracting a global constant or using a single smoothed map.",
                "Subtract a four-pixel Gaussian background from the 1.5-pixel smoothed image and locate the peak.",
            ),
        ],
        "Estimate a planar background by least squares on border pixels and find the largest residual.",
        "There is exactly one target, well away from the border. Tilted backgrounds need not model real clutter.",
        points,
    )
    yield _case(
        "translation",
        "pairwise image registration",
        "A camera records two noisy views of a blurred disk. One is circularly shifted by whole pixels. "
        "The current offset is the difference between intensity centroids after clipping negatives to zero.",
        "Minimize Euclidean displacement error in pixels.",
        [
            "Estimate a single two-axis translation using only the pair of frames.",
            "Treat boundaries as periodic. No rotation, rescaling or template training.",
        ],
        "displacement error (pixels)",
        False,
        shared
        + "Blur a disk with a sigma-1.2 Gaussian. Roll each axis by a uniform integer from -6 to 6. "
        "Add independent Gaussian noise of SD 0.12 to both frames.",
        "Difference of nonnegative centroids",
        [
            (
                "Cross-correlation",
                "Choose the peak of circular cross-correlation preserving frequency magnitudes.",
                "Exclude normalization to unit magnitude per frequency.",
                "Inverse-transform the moving spectrum times the conjugated reference spectrum and read off its peak lag.",
            ),
            (
                "Phase correlation",
                "Normalize the cross-spectrum to unit magnitude per bin and maximize its inverse transform.",
                "Exclude raw correlation and global scalar normalization.",
                "Whiten the Fourier cross-product to retain phase alone before searching for the displacement peak.",
            ),
        ],
        "Threshold both frames at half brightness and subtract the two binary foreground centroids.",
        "The simulation has periodic motion and a shared shape. Untextured regions can amplify phase noise.",
        shifts,
    )
    yield _case(
        "banding",
        "periodic interference removal",
        "A sensor adds horizontal brightness bands of known period four rows to grayscale images of "
        "smooth disks. The phase varies from frame to frame. Images currently pass through unchanged.",
        "Minimize squared pixel error relative to the clean image.",
        [
            "Preserve the spatial grid and average brightness.",
            "Process one frame at a time without access to the actual phase or clean image.",
        ],
        "pixel MSE",
        False,
        shared
        + "Add a row sinusoid of amplitude 0.2 with random phase to a sigma-1.2 blurred unit disk. No other noise.",
        "Unfiltered frame",
        [
            (
                "Period average",
                "Average four consecutive rows along each column using circular boundaries.",
                "Exclude a 2D box blur or differencing rows.",
                "Apply a four-tap vertical moving average with wraparound to each column.",
            ),
            (
                "Frequency notch",
                "Zero just the conjugate pair at ±1/4 cycles per row and zero horizontal frequency.",
                "Exclude removing whole frequency rows or broader low-pass filtering.",
                "Null the two Fourier bins for the period-four row sinusoid and invert the transform.",
            ),
        ],
        "Subtract each row's mean intensity and restore the overall frame mean.",
        "The interference lies exactly on the discrete frequency grid. The clean signal can also occupy those bins.",
        bands,
    )
    yield _case(
        "unmix",
        "blind separation of three image layers",
        "Three sensor channels are unknown linear mixtures of three statistically independent, non-Gaussian "
        "source layers with small additive noise. The current decoder treats each channel as one source.",
        "Maximize mean absolute correlation with the true sources after one-to-one assignment.",
        [
            "Use three linear outputs without any pure-source training examples.",
            "Reserve the true layers for scoring. Their order, sign and scale are arbitrary.",
        ],
        "matched absolute correlation",
        True,
        SIM_PROTOCOL
        + "Mix 4,096 independent pixel triples from Laplace, uniform and Bernoulli(0.25) sources "
        "through a fixed 3 by 3 matrix. Add Gaussian noise of SD 0.1. Maximize total absolute "
        "Pearson correlation by linear assignment on the same scene.",
        "Unprocessed channels",
        [
            (
                "Whitened components",
                "Return the three whitened principal component scores.",
                "Exclude any subsequent rotation by a non-Gaussianity criterion.",
                "Diagonalize the channel covariance by PCA and rescale each component to unit variance.",
            ),
            (
                "Independent components",
                "Apply FastICA with three sources.",
                "Exclude PCA alone and supervised regression using the clean layers.",
                "Estimate three demixing vectors using the fixed-point ICA algorithm on observed pixel triples.",
            ),
        ],
        "Factor a nonnegative offset version of the measurements into three nonnegative components.",
        "An in-sample separation experiment with independent pixels does not test spatially correlated real sensors.",
        [_mixing(seed) for seed in SEEDS],
    )


def _representation_cases():
    moon, shape, gain, errors, calibration = zip(*[_clusters(seed) for seed in SEEDS])
    ari = "adjusted Rand index"
    yield _case(
        "manifolds",
        "nonconvex embedding clusters",
        "Two interlocking crescent-shaped groups occupy a two-dimensional embedding. A Euclidean "
        "K-means partition cuts through the curved neighborhoods.",
        "Maximize adjusted Rand agreement with the two latent groups.",
        [
            "Return exactly two clusters of the given points.",
            "Do not use generating labels, additional dimensions from the generator or manually drawn boundaries.",
        ],
        ari,
        True,
        SIM_PROTOCOL
        + "Use scikit-learn make_moons with 400 points and noise 0.07. Fit and assess each partition "
        "on the same unlabeled cloud using hidden labels for scoring only.",
        "K-means with five initializations",
        [
            (
                "Average linkage",
                "Merge clusters by average pairwise Euclidean distance down to two groups.",
                "Exclude single linkage and centroid distance.",
                "Build an agglomerative hierarchy with average linkage and cut it at two clusters.",
            ),
            (
                "Graph partition",
                "Apply spectral clustering with a 20-nearest-neighbor affinity.",
                "Exclude a dense Gaussian affinity and direct voting among neighbors.",
                "Use the 20-neighbor graph's spectral embedding to produce a two-way partition.",
            ),
        ],
        "Use an agglomerative hierarchy with minimum pairwise distance and stop at two groups.",
        "This measures recovery on a single two-moon geometry. Noise can reconnect the two manifolds.",
        moon,
    )
    yield _case(
        "covariances",
        "heterogeneous cluster geometry",
        "An embedding contains three partly overlapping populations. Some are elongated in different "
        "directions while another is approximately round. The existing partition uses Euclidean K-means.",
        "Maximize adjusted Rand index against hidden source membership.",
        [
            "Use three components and five random starts for each estimator.",
            "Fit from the two observed coordinates alone. Do not inspect labels during clustering.",
        ],
        ari,
        True,
        SIM_PROTOCOL
        + "Draw 200 points each from axis-aligned Gaussians centered at (0,0), (2,1.6), (-1,3) "
        "with standard deviations (1.8,0.25), (0.25,1.8), (1,1). Score in-sample assignments.",
        "Three Euclidean centroids",
        [
            (
                "Shared covariance mixture",
                "Fit a Gaussian mixture with a single tied covariance for all clusters.",
                "Exclude separate covariance estimates for different components.",
                "Use EM to learn three Gaussian means and one common full covariance matrix.",
            ),
            (
                "Component covariance mixture",
                "Fit a Gaussian mixture with a separate full covariance per component.",
                "Exclude diagonal-only, spherical and shared covariance constraints.",
                "Let each of three Gaussian components learn its own unrestricted covariance during EM.",
            ),
        ],
        "Fit three Gaussians with a distinct diagonal covariance per component.",
        "The generator is itself a Gaussian mixture. In-sample agreement does not test out-of-distribution density.",
        shape,
    )
    yield _case(
        "spectra",
        "spectral clustering by material signature",
        "A sensor measures ten bands for each of five materials. A changing illumination gain multiplies "
        "all bands in an observation by the same factor. Raw K-means groups observations by brightness.",
        "Maximize adjusted Rand agreement with the material labels.",
        [
            "Change only preprocessing. Keep five-cluster Euclidean K-means with five starts.",
            "Use neither material labels nor the true brightness factors for fitting.",
        ],
        ari,
        True,
        SIM_PROTOCOL
        + "Generate five independent signatures uniform on [0.1,1] with 100 pixels per material. "
        "Multiply each by a lognormal gain with log SD 0.7 and add Gaussian noise of SD 0.1 per band. "
        "Evaluate on the clustered pixels.",
        "Unscaled spectral vectors",
        [
            (
                "Normalize observations",
                "Divide each pixel's feature vector by its Euclidean length.",
                "Exclude normalization across pixels independently per band.",
                "Project every individual ten-band signature to unit L2 norm before clustering.",
            ),
            (
                "Scale channels",
                "Divide each band by its empirical standard deviation across observations.",
                "Exclude within-observation normalizations.",
                "Scale the ten columns separately to unit variance before the same K-means fit.",
            ),
        ],
        "Compute first differences between adjacent bands and cluster the nine-dimensional derivative vectors.",
        "Gain has no wavelength dependence. Normalization can magnify noise in dim pixels.",
        gain,
    )
    yield _case(
        "cardinality",
        "unsupervised group count selection",
        "A pipeline chooses the number of clusters in two-dimensional point clouds by maximizing the "
        "Calinski-Harabasz score over K-means fits. Populations are separated but vertically narrow.",
        "Minimize mean absolute error in the selected number of groups.",
        [
            "Choose an integer from two through seven without using source counts or labels.",
            "Fit independently per cloud. Do not pool coordinates across clouds.",
        ],
        "absolute cluster count error",
        False,
        SIM_PROTOCOL
        + "Per seed simulate 12 clouds with 3 to 6 equally spaced means on a radius-five circle. "
        "Draw 40 Gaussian points per mean with axis SDs 1.6 and 0.45. Use five K-means starts "
        "or two full-covariance mixture starts. Select the smallest count on ties.",
        "Maximize Calinski-Harabasz for K-means",
        [
            (
                "Mean silhouette",
                "Choose the K-means partition maximizing mean Euclidean silhouette.",
                "Exclude selecting the best individual silhouette or scoring a mixture fit.",
                "For each k average all sample silhouette coefficients and return the maximizing k.",
            ),
            (
                "Mixture BIC",
                "Minimize BIC over fitted Gaussian mixtures with component-specific full covariances.",
                "Exclude AIC or applying a penalty to K-means inertia.",
                "Compare full-covariance Gaussian mixtures by Bayesian information criterion and take its minimum.",
            ),
        ],
        "Choose the Gaussian mixture size by the lowest Akaike information criterion.",
        "The BIC arm changes both the estimator and criterion. All true counts are inside the search range.",
        errors,
    )
    yield _case(
        "basis-transfer",
        "cross-encoder feature alignment",
        "Two frozen image encoders produce 32-dimensional features in different bases. Their pairwise "
        "geometry is nearly preserved but corresponding coordinates disagree. Only 48 paired examples "
        "are available for learning a map from the old basis to the new one.",
        "Minimize per-coordinate squared error on unseen feature pairs.",
        [
            "Fit a linear map through the origin without tuning on evaluation pairs.",
            "Use only source features at inference and keep both encoders fixed.",
        ],
        "coordinate MSE",
        False,
        SIM_PROTOCOL
        + "Draw independent standard normal inputs for 48 training and 400 test pairs. Rotate by an "
        "orthogonal matrix from QR factorization of Gaussian noise and add Gaussian noise of SD 0.3.",
        "Reuse the source coordinates unchanged",
        [
            (
                "Orthogonal fit",
                "Solve the orthogonal Procrustes problem without translation or rescaling.",
                "Exclude generic least squares or adding an independently fitted scale.",
                "Fit the closest distance-preserving linear change of basis to the 48 paired rows.",
            ),
            (
                "Penalized regression",
                "Fit multi-output ridge regression with alpha 1 and no intercept.",
                "Exclude imposing an orthogonal weight matrix or learning a nonlinear mapping.",
                "Regress all target coordinates on the source vector jointly with unit L2 penalty and zero bias.",
            ),
        ],
        "Fit an unregularized arbitrary linear map by taking the pseudoinverse of the paired source matrix.",
        "These simulated embeddings follow a nearly isometric map. Real encoder changes can alter distances.",
        calibration,
    )
    yield _case(
        "map",
        "two-dimensional embedding visualization",
        "A dashboard displays each handwritten digit as a point in a fixed two-dimensional map. Its "
        "Gaussian random projection sometimes places unrelated images next to each other.",
        "Maximize held-out trustworthiness at ten neighbors relative to original pixel distances.",
        [
            "Fit only on training images and map new points without refitting.",
            "Use no classes or augmented views. Produce exactly two coordinates per image.",
        ],
        "trustworthiness at 10",
        True,
        DIGIT_PROTOCOL
        + "Fit each projection on training images. Use scikit-learn trustworthiness on each test fold "
        "alone with Euclidean input distances.",
        "Gaussian random projection to two dimensions",
        [
            (
                "Principal plane",
                "Project onto the first two principal components of centered training images.",
                "Exclude kernel or neighborhood methods.",
                "Learn the two highest-variance orthogonal pixel axes and project new digits onto them.",
            ),
            (
                "Geodesic chart",
                "Fit two-dimensional Isomap with ten nearest neighbors.",
                "Exclude ordinary metric multidimensional scaling or Laplacian eigenmaps.",
                "Build a ten-neighbor shortest-path manifold with Isomap and use its out-of-sample transform.",
            ),
        ],
        "Use locally linear embedding with ten neighbors and two output coordinates.",
        "Trustworthiness penalizes false neighbors in the display. It does not measure class separation or recall.",
        [_map(*split) for split in _digit_splits()],
    )


def generate():
    """Yield one decision for each independent comparison, never one per seed."""
    yield from _recognition_cases()
    yield from _restoration_cases()
    yield from _spatial_cases()
    yield from _representation_cases()
