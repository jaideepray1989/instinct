"""Mechanism mentions for retrieval. A mention is not evidence of an effect."""

import re
from collections import Counter

# Prefer concepts that transfer between application families. One proposal may
# cover several axes. Unrecognized mechanisms can still be named by the author.
_AXES = {
    "sequence": r"gru|lstm|rnn|recurrent|recurrenc\w*|markov|transitions?|state space",
    "position": r"position\w*|recency|elapsed|time gaps?|lag\w*|rotary|relative bias",
    "attention": r"attention|transformers?|attentive",
    "pooling": r"pool\w*|aggregat\w*|averag\w*|summar\w*",
    "convolution": r"conv\w*|cnn\w*|dilation|dilated|filters?|kernels?",
    "representation": r"embed\w*|encod\w*|quantil\w*|bucket\w*|token\w*|codebook\w*",
    "interactions": r"cross\w*|bilinear|factoriz\w*|interaction\w*|pairwise|products?",
    "readout": r"head\w*|readout\w*|classifier\w*|logits?|predictors?",
    "sharing": r"shar\w*|tied|tying|invarian\w*|symmetr\w*",
    "routing": r"gat\w*|rout\w*|experts?|mixtures?|spars\w*",
    "scaling": r"scal\w*|normaliz\w*|calibrat\w*|layernorm|rmsnorm|batchnorm",
    "residual": r"residual\w*|skip connections?",
    "objective": r"loss\w*|distill\w*|contrastive|optim\w*|regulariz\w*|dropout",
    "frequency": r"spectr\w*|fourier|frequenc\w*|wavelet\w*|fft",
    "precision": r"quantiz\w*|precision|int[48]|fp\d+|bf16",
    "execution": r"parallel\w*|schedul\w*|batching|fus\w*|shard\w*|compil\w*",
    "storage": r"cach\w*|offload\w*|prefetch\w*|paging|bandwidth",
}
_PATTERNS = {
    name: re.compile(r"\b(?:" + pattern + r")\b", re.I)
    for name, pattern in _AXES.items()
}


def mechanisms(text):
    """Return stable, inspectable retrieval tags, including multiword terms."""
    text = re.sub("[-_]", " ", text)
    return sorted(name for name, pattern in _PATTERNS.items() if pattern.search(text))


def coverage(draft, attempted=()):
    """Keep what has been tried distinct from what has merely been proposed."""
    by_slot = [mechanisms(s) for s in draft]
    counts = Counter(tag for tags in by_slot for tag in tags)
    return dict(
        by_slot=by_slot,
        counts=dict(counts),
        shared=sorted(k for k, v in counts.items() if v >= 2),
        attempted=sorted({tag for s in attempted for tag in mechanisms(s)}),
    )
