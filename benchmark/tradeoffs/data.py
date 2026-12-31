"""Pinned inputs. Do not commit source files or derived impressions."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from .delivery import delivery_batches
from .news import news_batches
from .retail import retail_batches
from .suite import SIZES, TARGETS

# Author releases mirrored on Hugging Face. Pin file bytes, including CSV headers.
WEB = "philipphager/MSLR-WEB10k"
LOG = "numberbeat6/kuairand"
ITEM = "RuihaoZhang/KuaiRand-1k"
EARLY = "log_standard_4_08_to_4_21_1k.csv"
LATE = "log_standard_4_22_to_5_08_1k.csv"
ITEMS = "item_features_mapped.csv"
RETAIL = "DanielKiani/RetailRocket-Recommender-Data"
NEWS = "open-index/hacker-news"
DELIVERY = "bulutttt/olist-raw-data"
REVISIONS = {
    WEB: "e8b9021084b6824f950175d3d23df7ffbfb14bac",
    LOG: "b86438794b71ac3ebb95d96e167f52d22edccda7",
    ITEM: "69344b394642cb79afcaaa3b3bf8c6683a1e4dac",
    RETAIL: "8fd99d33aec35ddce7cbcf5f94d9e51f644be5ca",
    NEWS: "c54ced5973b95d80cd934b8921f44ec8d87c3cd1",
    DELIVERY: "5acf1f37d7197d4979e714721a1ec13a7c3da728",
}
FILES = {
    "train.parquet": (
        WEB,
        "294bf60bf0fb72e7f3b41c396e3e5589438cbd15cf444ec6c0938b3ce0f37e20",
    ),
    "validation.parquet": (
        WEB,
        "95af427a4f8f5d0974c2647de986e7903ee1caea269557c7472c016308c38d9a",
    ),
    "test.parquet": (
        WEB,
        "b809399f3299e1070a782caac0541db3c51c9dfc436c44c62ec5543e7a57e804",
    ),
    EARLY: (LOG, "355355897a84baa4df26b78b0271bb9a27b127a39cd7aa4a898cf86db0bc1810"),
    LATE: (LOG, "548daf771e54e2b73086cc8e7c6f56787d44421f5026c2100421810e47ae9dd4"),
    ITEMS: (ITEM, "ae0108559e182825643c04a9d46a31eb1fdeb609e47f5c464ee689b8d1ff107c"),
    "events.csv": (
        RETAIL,
        "3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7",
    ),
    "2020-01.parquet": (
        NEWS,
        "7d8784b404d9830a048ce61be146debca439994ca6f2195644263dc12f6c0a5c",
    ),
    "2020-02.parquet": (
        NEWS,
        "f474bb59565ce9f61b5285cac0486cc78d35e5ca7eb9dacfb053e7892442d634",
    ),
    "2020-03.parquet": (
        NEWS,
        "26ed428444c25b5c4113858cb8af1a273f3ea2bc888336f42d959836d347f082",
    ),
    "2020-04.parquet": (
        NEWS,
        "cdeba2ef71d56114e69de157d7b711f34e4b3c68d3de0e94e9730b88b7035c12",
    ),
    "olist_sellers_dataset.csv": (
        DELIVERY,
        "1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e",
    ),
    "olist_products_dataset.csv": (
        DELIVERY,
        "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc",
    ),
    "olist_customers_dataset.csv": (
        DELIVERY,
        "983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2",
    ),
    "olist_order_reviews_dataset.csv": (
        DELIVERY,
        "012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7",
    ),
    "olist_order_items_dataset.csv": (
        DELIVERY,
        "0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279",
    ),
    "olist_orders_dataset.csv": (
        DELIVERY,
        "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    ),
}
REMOTE_DIRS = {RETAIL: "data/RetailRocket-Recommender-Data/data/", NEWS: "data/2020/"}
PARTS = ("train", "validation", "test")


def verify(path, expected):
    with path.open("rb") as source:
        checksum = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
        if checksum.hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def source_url(name):
    dataset, _ = FILES[name]
    remote = REMOTE_DIRS.get(dataset, "") + name
    return f"https://huggingface.co/datasets/{dataset}/resolve/{REVISIONS[dataset]}/{remote}"


def sources(root, *, fetch=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, (_, digest) in FILES.items():
        target = root / name
        if fetch and not target.exists():
            url = source_url(name)
            print(f"Downloading {name}", flush=True)
            with tempfile.TemporaryDirectory(dir=root) as temp:
                path = Path(temp) / name
                with (
                    urllib.request.urlopen(url, timeout=180) as source,
                    path.open("xb") as dest,
                ):
                    while block := source.read(1024 * 1024):
                        dest.write(block)
                verify(path, digest)
                os.replace(path, target)
        else:
            verify(target, digest)


def web_features(features, labels):
    """Hold out all three log features on *every* pair, including unused ones."""
    import numpy as np

    if features.shape[-1] != 136 or features.shape[:-1] != labels.shape:
        raise ValueError("Expected MSLR rows with 136 fields")
    # Ignore the two opaque quality scores as well.
    x = features[..., :131].astype("float32")
    x = np.sign(x) * np.log1p(np.abs(x))
    gains = np.stack(
        [
            (np.exp2(labels) - 1) / 15,
            np.log1p(features[..., 133].clip(0, 1000)) / np.log(1001),
            np.log1p(features[..., 134].clip(0, 1000)) / np.log(1001),
            np.log1p(features[..., 135].clip(0, 300)) / np.log(301),
        ],
        axis=-1,
    )
    return x, gains.astype("float32")


def web(root, split):
    import numpy as np
    import pyarrow.parquet as pq

    size = SIZES["web"][0]
    table = pq.read_table(root / f"{split}.parquet")
    qids = table["query"].to_numpy()
    features = table["features"].combine_chunks()
    labels = table["labels"].combine_chunks()
    lengths = features.value_lengths().to_numpy()
    if (
        not np.array_equal(lengths, labels.value_lengths().to_numpy())
        or not (features.values.value_lengths().to_numpy() == 136).all()
    ):
        raise ValueError("Broken query groups")
    keep = np.flatnonzero(lengths >= size)
    # Seed using the query, irrespective of judgments or row order in the file.
    order = np.stack(
        [
            np.random.default_rng(int(qids[j]) + 34501).choice(
                lengths[j], size, replace=False
            )
            for j in keep
        ]
    )
    idx = order + features.offsets.to_numpy()[keep, None]
    x, y = web_features(
        features.values.values.to_numpy().reshape(-1, 136)[idx],
        labels.values.to_numpy()[idx],
    )
    return x, y, qids[keep]


def read_csv(path, names):
    from pyarrow import csv

    names = names.split()
    table = csv.read_csv(
        path,
        convert_options=csv.ConvertOptions(include_columns=names),
        read_options=csv.ReadOptions(use_threads=False),
    )
    return tuple(table[k].to_numpy() for k in names)


def metadata(root):
    """Index only item attributes. Never expose numeric item IDs or log order."""
    import numpy as np

    item, duration, author, music, kind, upload = read_csv(
        root / ITEMS,
        "video_id video_duration author_id music_type video_type upload_type",
    )
    buf = np.full((item.max() + 1, 5), -1, dtype="int32")
    if len(np.unique(item)) != len(item) or item.min() < 0:
        raise ValueError("Invalid item IDs")
    buf[item] = np.column_stack([duration, author, music, kind, upload])
    return buf


def sample_slates(user, stamp, video, width, limit, seed):
    """Choose simultaneous exposure groups without inspecting any responses."""
    import numpy as np

    rng = np.random.default_rng(seed)
    order = np.lexsort((video, stamp, user))
    # One item per group. On repeated impressions retain the first record.
    unique = np.r_[
        True,
        (np.diff(user[order]) != 0)
        | (np.diff(stamp[order]) != 0)
        | (np.diff(video[order]) != 0),
    ]
    order = order[unique]
    order = order[np.lexsort((rng.random(len(order)), stamp[order], user[order]))]
    change = (np.diff(user[order]) != 0) | (np.diff(stamp[order]) != 0)
    starts = np.r_[0, np.flatnonzero(change) + 1, len(order)]
    eligible = starts[:-1][np.diff(starts) >= width]
    chosen = rng.permutation(eligible)[:limit]
    return order[chosen[:, None] + np.arange(width)]


def video_gains(tab, click, long_view, play, duration, like):
    import numpy as np

    complete = (duration > 0) & (play >= duration)
    seconds = np.clip(play, 0, 60000) / 60000
    if tab == 0:
        # Require a logged click for downstream utility in the two-column feed.
        values = [click, click * long_view, click * complete, click * seconds]
    elif tab == 1:
        values = [long_view, complete, seconds, like]
    else:
        raise ValueError("Unsupported feed")
    return np.stack(values, axis=-1).astype("float32")


def profile(meta, hist_user, hist_item, gains, users, videos):
    """Fixed first-week history. Smoothed rates for users, length bands and creators."""
    import numpy as np

    raw = meta[videos]
    prior = gains.mean(axis=0, dtype="float64")
    columns = []

    def rates(train, current, smoothing):
        count = np.bincount(train, minlength=max(int(current.max()) + 1, 1))
        n = count[current]
        columns.append(np.log1p(n))
        for g, base in zip(gains.T, prior, strict=True):
            total = np.bincount(train, weights=g, minlength=len(count))
            columns.append((total[current] + smoothing * base) / (n + smoothing))

    users = np.broadcast_to(users[:, None], videos.shape)
    rates(hist_user, users, 25)
    rates(meta[hist_item, 1], raw[..., 1], 10)
    for col, width in ((0, 16), (2, 7), (3, 4)):
        if raw[..., col].max() >= width or meta[hist_item, col].max() >= width:
            raise ValueError("Metadata category out of range")
        rates(
            hist_user * width + meta[hist_item, col], users * width + raw[..., col], 15
        )
    columns.append(raw[..., 0])
    for col in (0, 2, 3, 4):
        # These are frozen metadata vocabularies, not frequencies over test impressions.
        for value in range(1, int(meta[:, col].max()) + 1):
            columns.append(raw[..., col] == value)
    return np.stack(columns, axis=-1).astype("float32")


def video_batches(root):
    import numpy as np

    meta = metadata(root)
    histories = {}
    for filename in (EARLY, LATE):
        user, vid, date, stamp, tab, click, long, play, duration, like = read_csv(
            root / filename,
            "user_id video_id date time_ms tab is_click long_view play_time_ms duration_ms is_like",
        )
        if tuple(np.bincount(tab).argsort()[-2:]) != (0, 1):
            raise ValueError("Unrecognized KuaiRand interface frequencies")
        for ui, domain in enumerate(("gallery", "feed")):
            # Filter by pre-existing metadata, never by playback or click outcome.
            valid = (tab == ui) & (meta[vid, 0] > 0)
            if filename == EARLY:
                h = valid & (date <= 20220414)
                history = video_gains(
                    ui, click[h], long[h], play[h], duration[h], like[h]
                )
                histories[ui] = user[h], vid[h], history
                partitions = [("train", valid & (date > 20220414), 16384)]
            else:
                partitions = [
                    ("validation", valid & (date <= 20220428), 10000),
                    ("test", valid & (date > 20220428), 20000),
                ]
            for split, mask, limit in partitions:
                rows = np.flatnonzero(mask)
                pick = rows[
                    sample_slates(
                        user[rows],
                        stamp[rows],
                        vid[rows],
                        SIZES[domain][0],
                        limit,
                        6080 + 10 * ui + PARTS.index(split),
                    )
                ]
                users = user[pick[:, 0]]
                x = profile(meta, *histories[ui], users, vid[pick])
                y = video_gains(
                    ui, click[pick], long[pick], play[pick], duration[pick], like[pick]
                )
                yield domain, split, (x, y, users)


def prepare(root, output):
    import numpy as np

    root, output = Path(root), Path(output)
    sources(root)
    output.mkdir(parents=True, exist_ok=True)
    seen = set()

    def write(domain, split, data):
        x, gains, cluster = data
        x, gains = x.astype("float32", copy=False), gains.astype("float32", copy=False)
        if (
            len(x) < 1000
            or x.shape[:2] != (len(cluster), SIZES[domain][0])
            or gains.shape != (*x.shape[:2], len(TARGETS[domain]))
            or not (gains.max(axis=1) > 0).any(axis=0).all()
            or not np.isfinite(x).all()
            or not np.isfinite(gains).all()
            or gains.min() < 0
            or gains.max() > 1
        ):
            raise ValueError(f"Invalid {domain} {split} packet")
        path = output / f"{domain}-{split}.npz"
        print(domain, split, x.shape, "groups", len(np.unique(cluster)), flush=True)
        np.savez(path, x=x, gains=gains, cluster=cluster)

    for split in PARTS:
        data = web(root, split)
        if seen.intersection(data[2]) or len(set(data[2])) != len(data[2]):
            raise ValueError("MSLR query overlap")
        seen.update(data[2])
        write("web", split, data)
    for batches in (video_batches, retail_batches, news_batches, delivery_batches):
        for domain, split, data in batches(root):
            write(domain, split, data)
