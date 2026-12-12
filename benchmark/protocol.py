"""Experimental constants. The nth bit of a recipe turns on edit n, starting at zero."""
DATA = ("ml100k", "instruments", "music")
MODELS = ("gr", "slm", "dnn")
ARMS = ("no_kb", "kb", "placebo", "uniform", "random")
VALID_SEEDS = (209, 331, 547)
REFIT_SEEDS = (1103, 1301, 1453, 1543, 1789)
PATH_SEEDS = tuple(range(400, 432))
BUDGETS = (4, 8, 16)
PRIMARY = 8
EPOCHS, EXAMPLES, BATCH = 5, 4096, 256
TEMP = 0.35
BASE = {
    "gr": "Generative retrieval. Average trainable item embeddings. A two-token decoder "
          "predicts a coarse group then a slot given that group. Start with item ID order. "
          "The joint probabilities score the full catalog.",
    "slm": "Small language model ranker. A frozen MiniLM encodes titles. Shared linear "
           "projection plus trainable item embeddings represent both history and candidates. "
           "Score by inner product with the mean history vector.",
    "dnn": "Neural collaborative filtering. Average item ID embeddings. A one-hidden-layer "
           "GELU user MLP predicts scores with a separate trainable output matrix."
}
COMMON = ("Expand the recent history window from 5 to 20 items.",
          "Apply dropout of 0.3 to pooled history during training.",
          "Raise the AdamW learning rate from 0.003 to 0.01.")
EDITS = {
    "gr": COMMON + ("Group similar titles with balanced semantic codes in place of ID order.",
                    "Replace the mean history encoder with a gated recurrent unit (GRU)."),
    "slm": COMMON + ("Use cosine similarity at temperature 0.1 instead of inner product.",
                     "Use a trainable two-layer projection with GELU instead of one linear layer."),
    "dnn": COMMON + ("Share output weights with the input item embedding table.",
                     "Add a residual MLP layer with layer normalization to the user tower.")
}
QUERY = {
    "gr": "Improve next item generative retrieval with semantic item codes, history encoding "
          "and a conditional next token loss. Which modeling choices should I test?",
    "slm": "Improve a small language model ranker that projects item text embeddings. "
           "How should I train and normalize query and document representations for ranking?",
    "dnn": "Improve an embedding based sequential recommender for next item ranking. "
           "What changes to model depth, regularization and scoring should I test?"
}
DISTRACTOR = "How should I handle retrieval latency, index compression and storage costs for a deployed search service?"
DOMAIN = {"ml100k": "movie ratings", "instruments": "musical instrument product reviews",
          "music": "digital music reviews"}


def bits(recipe):
    return tuple(bool(recipe & (1 << j)) for j in range(5))
