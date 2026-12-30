"""Hacker News. Predict discussion outcomes without feeding comment activity to models."""

import math
from collections import defaultdict
from urllib.parse import urlsplit

from .groups import time_groups


def story_features(title, url, stamp):
    title = title.lower()
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        host = ""
    hour = stamp // 3600 % 24
    return [
        len(title),
        len(title.split()),
        len(host),
        len(url),
        math.cos(hour * math.pi / 12),
        math.sin(hour * math.pi / 12),
        (stamp // 86400 + 3) % 7 >= 5,
        sum(c.isdigit() for c in title),
        *[
            token in title
            for token in (
                "ask hn",
                "show hn",
                "tell hn",
                "launch hn",
                "?",
                "!",
                ":",
                "(",
                "[",
                "video",
                "how ",
                "why ",
                "what ",
                "open source",
                "2020",
                "free ",
                "data",
                "new ",
                "covid",
                "coronavirus",
                "linux",
                "google",
                "apple",
                "javascript",
                "python",
                "programming",
                "startup",
            )
        ],
        not url,
        url.lower().endswith(".pdf"),
        *[
            host == base or host.endswith("." + base)
            for base in (
                "github.com",
                "medium.com",
                "youtube.com",
                "twitter.com",
                "arxiv.org",
                "wikipedia.org",
                "nytimes.com",
                "reddit.com",
                "edu",
                "gov",
                "org",
                "io",
            )
        ],
    ]


def discussion(articles, comments):
    """Match a time-ordered reply stream to stories, including nested replies."""
    # Keep only chains connected through visible parents in the first 24 hours.
    tree = {key: (key, 0) for key in articles}
    distinct = defaultdict(set)
    first, depth = {}, {}
    for cid, parent, stamp, user in comments:
        if parent not in tree or not user:
            continue
        root, level = tree[parent]
        start, author = articles[root]
        lag = stamp - start
        if not 0 <= lag < 86400:
            continue
        tree[cid] = (root, level + 1)
        depth[root] = max(depth.get(root, 0), level + 1)
        if parent == root and author != user:
            distinct[root].add(user)
            first.setdefault(root, lag)
    return {
        key: (
            len(distinct[key]),
            depth.get(key, 0),
            1800 / (1800 + first[key]) if key in first else 0.0,
        )
        for key in articles
    }


def month(path, month_index):
    import numpy as np
    import pyarrow.parquet as pq

    table = pq.read_table(
        path, columns=["id", "type", "parent", "by", "time", "title", "url", "score"]
    )
    ids, kind, parent, votes = (
        table[k].to_numpy() for k in ("id", "type", "parent", "score")
    )
    seconds = table["time"].to_numpy().astype("datetime64[s]").astype("int64")
    users = table["by"].to_pylist()
    titles = table["title"].to_pylist()
    urls = table["url"].to_pylist()
    days = seconds // 86400
    keep = [
        int(i)
        for i in np.flatnonzero((kind == 1) & (days < days.max()))
        if titles[i].strip()
    ]
    articles = {ids[i]: (seconds[i], users[i]) for i in keep}
    order = np.lexsort((ids, seconds))
    threads = discussion(
        articles,
        ((ids[j], parent[j], seconds[j], users[j]) for j in order if kind[j] == 2),
    )
    counts = np.asarray([threads[ids[i]] for i in keep])
    features = np.array([story_features(titles[i], urls[i], seconds[i]) for i in keep])
    gains = np.column_stack(
        [
            np.log1p((votes[keep] - 1).clip(0, 500)) / np.log(501),
            np.log1p(counts[:, 0].clip(0, 50)) / np.log(51),
            np.log1p(counts[:, 1].clip(0, 16)) / np.log(17),
            counts[:, 2],
        ]
    )
    return time_groups(
        "news", seconds[keep] // 3600, days[keep], features, gains, 9100 + month_index
    )


def news_batches(root):
    import numpy as np

    jan, feb = (month(root / f"2020-{m:02d}.parquet", m) for m in (1, 2))
    yield (
        "news",
        "train",
        tuple(np.concatenate(pair) for pair in zip(jan, feb, strict=True)),
    )
    for split, m in (("validation", 3), ("test", 4)):
        yield "news", split, month(root / f"2020-{m:02d}.parquet", m)
