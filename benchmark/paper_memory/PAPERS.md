# Literature memory for architecture search

[Experiment](README.md) · [Paired results](RESULTS.md) · [Source cards](papers.jsonl) · 32 notes from 30 papers

Each entry summarizes an arXiv abstract. The limitation and proposed check are our interpretation. A proposed check may require edits outside a particular task's search space. Use the local constraints to decide whether it applies.

## Generative retrieval and sequential recommendation (`gr`)

[Reflect graph](graphs/gr.json)

### Does earlier session activity help predict the next interaction?

The authors model the entire session recurrently and adapt the training objective to item ranking.

**Transfer risk** · Changing the loss alongside the encoder complicates attribution.

**Suggested check** · Hold the ranking loss fixed and compare full sessions with last-item inputs.

[Session-based Recommendations with Recurrent Neural Networks](https://arxiv.org/abs/1511.06939v4) · `gr/1511.06939v4`

### Which past interactions matter when predicting the next item?

SASRec uses self-attention to select relevant actions from a potentially long history at each prediction step.

**Transfer risk** · Attention weights alone cannot establish which actions caused a prediction.

**Suggested check** · Mask older interactions and measure ranking changes separately for sparse and dense histories.

[Self-Attentive Sequential Recommendation](https://arxiv.org/abs/1808.09781v1) · `gr/1808.09781v1`

### Can local patterns of recent item interactions inform ranking?

Caser arranges recent item embeddings across time and latent dimensions so convolutional filters can learn local sequential patterns.

**Transfer risk** · General user preferences may explain some of the observed ranking quality.

**Suggested check** · Shuffle recent items within each history while keeping user features and candidate sets fixed.

[Personalized Top-N Sequential Recommendation via Convolutional Sequence Embedding](https://arxiv.org/abs/1809.07426v1) · `gr/1809.07426v1`

### Can masked item prediction train a bidirectional history encoder?

BERT4Rec hides target items and predicts them from surrounding interactions, preventing direct access to the answers during bidirectional training.

**Transfer risk** · Future interactions are unavailable at next-item inference.

**Suggested check** · Evaluate a terminal mask on each observed prefix and exclude all later events.

[BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690v2) · `gr/1904.06690v2`

### Can a decoder retrieve items by generating their identifiers?

The authors represent items as sequences of semantic codewords and train a Transformer to decode the next item’s identifier autoregressively.

**Transfer risk** · The approach requires a mapping between codeword sequences and catalog items.

**Suggested check** · Measure invalid identifiers and retrieval recall separately for new and previously observed items.

[Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065v3) · `gr/2305.05065v3`

## Dense ranking networks (`dnn`)

[Reflect graph](graphs/dnn.json)

### Can a shared input support both pairwise and higher-order interactions?

DeepFM feeds the same raw features to a factorization machine and a deep network to model different interaction orders jointly.

**Transfer risk** · Joint training makes the individual contribution of each branch uncertain.

**Suggested check** · Remove the factorization branch while keeping feature preprocessing and the deep branch fixed.

[DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247v1) · `dnn/1703.04247v1`

### Should a user’s history representation depend on the candidate ad?

The Deep Interest Network uses a local activation unit to weight past behaviors according to the ad under consideration.

**Transfer risk** · Candidate-dependent pooling may require extra computation for each ad.

**Suggested check** · Compare candidate-conditioned pooling with mean pooling and measure latency across candidate set sizes.

[Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978v4) · `dnn/1706.06978v4`

### Can attention combine categorical and numerical fields for click prediction?

AutoInt projects both field types into a shared space and stacks residual multi-head attention layers to model feature combinations of different orders.

**Transfer risk** · Additional attention layers also increase model capacity.

**Suggested check** · Compare field attention with a parameter-matched perceptron using identical input projections.

[AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks](https://arxiv.org/abs/1810.11921v2) · `dnn/1810.11921v2`

### Do dynamic feature gates add value alongside bilinear interactions?

FiBiNET uses squeeze-and-excitation gates to learn feature importance and bilinear functions to model interactions between fields.

**Transfer risk** · Gating and bilinear interactions can independently affect click prediction.

**Suggested check** · Replace learned gates with unit weights while preserving the same bilinear layer.

[FiBiNET: Combining Feature Importance and Bilinear feature Interaction for Click-Through Rate Prediction](https://arxiv.org/abs/1905.09433v1) · `dnn/1905.09433v1`

### How does cross-layer capacity affect ranking quality and cost?

DCN-V2 expands the expressiveness of explicit feature crosses and explores mixtures of low-rank components to control computation.

**Transfer risk** · The reported tradeoff depends on the serving workload and tuning budget.

**Suggested check** · Vary cross-layer rank at fixed depth and record validation loss alongside serving latency.

[DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535v2) · `dnn/2008.13535v2`

## Unordered sets (`sets`)

[Reflect graph](graphs/sets.json)

### Can a classifier process unordered point clouds directly?

PointNet consumes point coordinates directly and uses permutation-invariant aggregation to represent shapes for recognition and segmentation.

**Transfer risk** · Invariance to point order alone does not guarantee invariance to rotation.

**Suggested check** · Check classification stability under separate point shuffles and rigid rotations.

[PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation](https://arxiv.org/abs/1612.00593v2) · `sets/1612.00593v2`

### How can a prediction stay unchanged when set elements are reordered?

Deep Sets describes a permutation-invariant architecture that applies a shared encoder to each element, sums the representations, and maps the sum to a prediction.

**Transfer risk** · Mean pooling can discard cardinality when repeated elements matter.

**Suggested check** · Shuffle inputs to verify invariance, then compare sum and mean pooling across set sizes.

[Deep Sets](https://arxiv.org/abs/1703.06114v3) · `sets/1703.06114v3`

### How can a point cloud model recognize local structure at different sampling densities?

PointNet++ groups nearby points into nested neighborhoods and combines features across scales to capture local geometry under uneven sampling.

**Transfer risk** · Neighborhoods are useful only when the distance metric reflects meaningful proximity.

**Suggested check** · Compare multiscale and global pooling after thinning points unevenly across regions.

[PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space](https://arxiv.org/abs/1706.02413v1) · `sets/1706.02413v1`

### How can set elements influence each other before pooling?

Set Transformer uses attention to model interactions among elements and introduces inducing points to reduce the cost of attention on large sets.

**Transfer risk** · A small set of inducing points may obscure rare interactions.

**Suggested check** · Compare induced and full attention across set sizes, recording memory use and validation error.

[Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks](https://arxiv.org/abs/1810.00825v3) · `sets/1810.00825v3`

## Small language models (`slm`)

[Reflect graph](graphs/slm.json)

### Does a gated recurrent unit improve on a plain recurrent update?

The study compares GRU, LSTM and tanh units and reports similar GRU and LSTM performance on its signal modeling tasks.

**Transfer risk** · The experiments cover music and speech, leaving transfer to token prediction open.

**Suggested check** · Compare recurrent cells at matched parameter counts with identical sequence truncation.

[Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling](https://arxiv.org/abs/1412.3555v1) · `slm/1412.3555v1`

### How do gates affect optimization in a convolutional language model?

The authors use gated linear units to help gradients propagate through stacked convolutions and give each decoder layer its own attention module.

**Transfer risk** · Decoder attention also contributes to the translation architecture.

**Suggested check** · Swap only the convolutional activation and track gradient norms by layer.

[Convolutional Sequence to Sequence Learning](https://arxiv.org/abs/1705.03122v3) · `slm/1705.03122v3`

### Can attention alone carry information across a token sequence?

The Transformer uses attention for sequence interactions and allows parallel computation across positions during translation training.

**Transfer risk** · Translation training speed does not establish latency for incremental language generation.

**Suggested check** · Compare masked attention with recurrence at matched width and measure decoding latency separately.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762v7) · `slm/1706.03762v7`

### How much usable history does a temporal convolution retain?

The authors report longer effective memory for their convolutional model than for the recurrent baselines they evaluated.

**Transfer risk** · A large receptive field alone does not demonstrate use of distant tokens.

**Suggested check** · Truncate prefixes at increasing distances and compare loss changes across models.

[An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271v2) · `slm/1803.01271v2`

### Can token spacing influence attention independently of the starting position?

RoFormer encodes absolute positions as rotations so that attention scores can depend explicitly on relative positions.

**Transfer risk** · The long-text classification experiments do not guarantee extrapolation in autoregressive generation.

**Suggested check** · Shift all position indices equally and compare attention logits with identical token inputs.

[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864v5) · `slm/2104.09864v5`

## Convolutional vision models (`vision`)

[Reflect graph](graphs/vision.json)

### How can each pixel use more surrounding context without shrinking the feature map?

Dilated convolutions space kernel samples apart to gather context at multiple scales while preserving spatial resolution for dense prediction.

**Transfer risk** · Poorly chosen dilation rates can leave gaps in spatial coverage.

**Suggested check** · Vary dilation at fixed stride and inspect boundary errors and receptive field coverage.

[Multi-Scale Context Aggregation by Dilated Convolutions](https://arxiv.org/abs/1511.07122v3) · `vision/1511.07122v3`

### How can a deeper image model stay easy to train?

ResNet adds a learned correction to the block input, which eased optimization of deep image recognition networks in the study.

**Transfer risk** · An identity shortcut requires compatible spatial and channel dimensions.

**Suggested check** · Toggle shortcuts in equal-depth models and track training loss alongside validation error.

[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385v1) · `vision/1512.03385v1`

### Can a smaller convolutional model preserve image classification accuracy?

SqueezeNet matched the image classification accuracy of a larger reference with fewer parameters. The authors report further storage reduction from compression.

**Transfer risk** · Fewer parameters do not guarantee lower latency or accuracy on a different task.

**Suggested check** · Reduce width while preserving resolution. Compare accuracy and parameter counts before compression.

[SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and &lt;0.5MB model size](https://arxiv.org/abs/1602.07360v4) · `vision/1602.07360v4`

### Can spatial filtering cost less on a mobile device?

MobileNets use depthwise separable convolutions that filter each channel spatially and then mix channels with a pointwise convolution.

**Transfer risk** · Actual latency depends on how the target device executes each operation.

**Suggested check** · Swap dense convolutions for separable ones and measure device latency and accuracy at fixed resolution.

[MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications](https://arxiv.org/abs/1704.04861v1) · `vision/1704.04861v1`

### How can a model preserve precise locations while gathering broader context?

HRNet keeps a high-resolution stream active and repeatedly exchanges features with parallel streams at coarser resolutions.

**Transfer risk** · Keeping fine feature maps throughout the network can increase memory use.

**Suggested check** · Compare parallel streams against late upsampling on localization error and peak memory.

[Deep High-Resolution Representation Learning for Visual Recognition](https://arxiv.org/abs/1908.07919v2) · `vision/1908.07919v2`

## Time series models (`temporal`)

[Reflect graph](graphs/temporal.json)

### Does a sequence model need recurrence to use distant inputs?

The authors found that temporal convolutional networks retained longer effective memory than standard recurrent models across the sequence tasks they studied.

**Transfer risk** · The convolutional receptive field bounds how far back a prediction can reach.

**Suggested check** · Compare causal convolutions and recurrence as the delay between signal and target grows.

[An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271v2) · `temporal/1803.01271v2`

### When might frequency features help forecast a long time series?

FEDformer separates seasonal patterns from trends and uses frequency representations to exploit signals whose energy concentrates in a few components.

**Transfer risk** · Broadband signals may lose important detail when only selected frequencies are retained.

**Suggested check** · Compare forecasts with and without frequency processing while keeping the trend decomposition fixed.

[FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting](https://arxiv.org/abs/2201.12740v3) · `temporal/2201.12740v3`

### How can a model learn both within-cycle changes and differences across cycles?

TimesNet estimates periods and folds the series into grids so convolutions can follow patterns within and across cycles.

**Transfer risk** · Shifting or weak periods may make successive cycles hard to align.

**Suggested check** · Compare period-based grids with temporal convolutions on segments with stable and drifting cycles.

[TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://arxiv.org/abs/2210.02186v3) · `temporal/2210.02186v3`

### How can attention cover a longer history within a memory budget?

PatchTST turns consecutive samples into tokens and applies a shared Transformer separately to each channel, reducing the size of attention maps.

**Transfer risk** · Independent channel processing can miss useful relationships between signals.

**Suggested check** · Vary patch length at fixed history and measure peak memory and forecasting error.

[A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730v2) · `temporal/2211.14730v2`

## Tabular neural networks (`tabular`)

[Reflect graph](graphs/tabular.json)

### How can a model learn both pairwise and more complex feature interactions?

DeepFM feeds shared inputs to a factorization machine and a deep network so both branches can learn complementary interactions for click prediction.

**Transfer risk** · Click prediction results may not transfer to dense continuous features.

**Suggested check** · Remove each branch in turn and compare held-out error with the combined model.

[DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247v1) · `tabular/1703.04247v1`

### How can a model learn a nonlinear response for each feature separately?

Neural Additive Models jointly train a separate network for each feature and combine their outputs linearly, making individual response curves inspectable.

**Transfer risk** · An additive score cannot directly express interactions between features.

**Suggested check** · Plot learned response curves and test whether adding pairwise terms reduces held-out error.

[Neural Additive Models: Interpretable Machine Learning with Neural Nets](https://arxiv.org/abs/2004.13912v2) · `tabular/2004.13912v2`

### Which neural baselines make a fair comparison for tabular prediction?

Under shared tuning and training protocols, the authors identified a residual network and a tabular Transformer as competitive baselines alongside boosted trees.

**Transfer risk** · The study found no model family that consistently won across tasks.

**Suggested check** · Compare a residual network, a feature Transformer, and boosted trees with identical splits and tuning budgets.

[Revisiting Deep Learning Models for Tabular Data](https://arxiv.org/abs/2106.11959v5) · `tabular/2106.11959v5`

### How should numerical columns enter a neural network?

The authors found that piecewise linear encodings or periodic activations applied before mixing columns could improve several tabular architectures, including simple multilayer perceptrons.

**Transfer risk** · Periodic encodings can map distant values to similar representations.

**Suggested check** · Compare raw, piecewise linear, and periodic inputs with the same downstream network and splits.

[On Embeddings for Numerical Features in Tabular Deep Learning](https://arxiv.org/abs/2203.05556v4) · `tabular/2203.05556v4`
