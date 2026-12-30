# Literature for architecture research

The original library contains 66 notes from 64 papers. Two publications have separate notes for different domains. The [supplement](data/literature.json) adds 58 arXiv papers and 20 engineering posts. See [usage and reader instructions](README.md#use-the-expanded-literature).

## How to use these sources

These are original summaries with links to the authors. Each entry describes a mechanism, a limitation and a controlled test. Checks are proposed experiments. A post describes implementation experience and may depend on a particular deployment. A paper does not establish that an adaptation will succeed on an Instinct task. The published work remains subject to its own terms.

The expansion targets ranking and slate interactions, repeat and session recommendation, permutation-invariant aggregation, short-context sequence modeling, tabular feature interactions and validation transfer. Sources were selected for a specific architecture decision or a failure mode that the researcher can test. The collection is curated and does not claim exhaustive coverage. Some papers were screened using the abstract alone. The source locations below indicate the scope reviewed.

| Research area | Added papers | Added posts |
| --- | ---: | ---: |
| DNN and slate ranking | 20 | 8 |
| Generative recommendation | 21 | 8 |
| Sets | 9 | 3 |
| Small language models | 11 | 4 |
| Tabular | 11 | 4 |

Counts overlap when a source informs more than one family. Each publication appears once in the additional source list.

## Additional papers

| Note | Scope | Source | Reviewed location |
| --- | --- | --- | --- |
| `arithmetic-units` | tabular | [Neural Arithmetic Units](https://arxiv.org/abs/2001.05016) | arXiv · Abstract |
| `attention-mil` | sets | [Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712) | arXiv · Abstract |
| `byt5` | slm | [ByT5: Towards a token-free future with pre-trained byte-to-byte models](https://arxiv.org/abs/2105.13626) | arXiv · Abstract |
| `canine` | slm | [CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation](https://arxiv.org/abs/2103.06874) | arXiv · Abstract |
| `char-convnet` | slm | [Character-level Convolutional Networks for Text Classification](https://arxiv.org/abs/1509.01626) | arXiv · Abstract |
| `choice-residual` | dnn | [Theory-based residual neural networks: A synergy of discrete choice models and deep neural networks](https://arxiv.org/abs/2010.11644) | arXiv · Abstract |
| `code2seq` | slm | [code2seq: Generating Sequences from Structured Representations of Code](https://arxiv.org/abs/1808.01400) | arXiv · Abstract |
| `context-dependent-choice` | dnn | [Discovering Context Effects from Raw Choice Data](https://arxiv.org/abs/1902.03266) | arXiv · Abstract and equation (1) |
| `controller-search` | dnn, gr, sets, slm, tabular | [Neural Architecture Search with Reinforcement Learning](https://arxiv.org/abs/1611.01578) | arXiv · Abstract |
| `copynet` | gr | [Incorporating Copying Mechanism in Sequence-to-Sequence Learning](https://arxiv.org/abs/1603.06393) | arXiv · Abstract |
| `deep-retrieval` | gr | [Deep Retrieval: Learning A Retrievable Structure for Large-Scale Recommendations](https://arxiv.org/abs/2007.07203) | arXiv · Abstract |
| `deeper-gcn` | sets | [DeeperGCN: All You Need to Train Deeper GCNs](https://arxiv.org/abs/2006.07739) | arXiv · Abstract |
| `dien` | gr | [Deep Interest Evolution Network for Click-Through Rate Prediction](https://arxiv.org/abs/1809.03672) | arXiv · Abstract |
| `diverse-metric` | dnn | [Improved Diversity-Promoting Collaborative Metric Learning for Recommendation](https://arxiv.org/abs/2409.01012) | arXiv · Abstract |
| `dsi` | gr | [Transformer Memory as a Differentiable Search Index](https://arxiv.org/abs/2202.06991) | arXiv · Abstract |
| `dual-propensity` | dnn, gr | [Unbiased Learning to Rank with Unbiased Propensity Estimation](https://arxiv.org/abs/1804.05938) | arXiv · Abstract |
| `egnn` | sets | [E(n) Equivariant Graph Neural Networks](https://arxiv.org/abs/2102.09844) | arXiv · Abstract |
| `fill-middle` | slm | [Efficient Training of Language Models to Fill in the Middle](https://arxiv.org/abs/2207.14255) | arXiv · Abstract |
| `fossil` | gr | [Fusing Similarity Models with Markov Chains for Sparse Sequential Recommendation](https://arxiv.org/abs/1609.09152) | arXiv · Abstract |
| `fspool` | sets | [FSPool: Learning Set Representations with Featurewise Sort Pooling](https://arxiv.org/abs/1906.02795) | arXiv · Abstract |
| `gami-net` | tabular | [GAMI-Net: An Explainable Neural Network based on Generalized Additive Models with Structured Interactions](https://arxiv.org/abs/2003.07132) | arXiv · Abstract |
| `gated-conv-lm` | slm | [Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083) | arXiv · Abstract |
| `groupwise-scoring` | dnn | [Learning Groupwise Multivariate Scoring Functions Using Deep Neural Networks](https://arxiv.org/abs/1811.04415) | arXiv · Abstract and Figure 1 |
| `hgn` | gr | [Hierarchical Gating Networks for Sequential Recommendation](https://arxiv.org/abs/1906.09217) | arXiv · Abstract |
| `hstu` | gr | [Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations](https://arxiv.org/abs/2402.17152) | arXiv · Section 3.1, Pointwise aggregated attention |
| `hypernetworks` | tabular | [HyperNetworks](https://arxiv.org/abs/1609.09106) | arXiv · Abstract |
| `implicit-mnar` | gr | [Unbiased Recommender Learning from Missing-Not-At-Random Implicit Feedback](https://arxiv.org/abs/1909.03601) | arXiv · Abstract |
| `instance-selection` | tabular | [Learning to Explain: An Information-Theoretic Perspective on Model Interpretation](https://arxiv.org/abs/1802.07814) | arXiv · Abstract |
| `janossy` | sets | [Janossy Pooling: Learning Deep Permutation-Invariant Functions for Variable-Size Inputs](https://arxiv.org/abs/1811.01900) | arXiv · Abstract |
| `lattice-monotone` | dnn, tabular | [Deep Lattice Networks and Partial Monotonic Functions](https://arxiv.org/abs/1709.06680) | arXiv · Abstract |
| `linear-context-logit` | dnn | [Learning Interpretable Feature Context Effects in Discrete Choice](https://arxiv.org/abs/2009.03417) | arXiv · Section 3.1, Linear Context Logit |
| `listwise-context` | dnn | [Learning a Deep Listwise Context Model for Ranking Refinement](https://arxiv.org/abs/1804.05936) | arXiv · Abstract |
| `low-rank-adapters` | slm, gr | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | arXiv · Abstract |
| `megabyte` | slm | [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185) | arXiv · Abstract |
| `mind-routing` | gr | [Multi-Interest Network with Dynamic Routing for Recommendation at Tmall](https://arxiv.org/abs/1904.08030) | arXiv · Abstract |
| `narm` | gr | [Neural Attentive Session-based Recommendation](https://arxiv.org/abs/1711.04725) | arXiv · Abstract |
| `node-ensemble` | tabular | [Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data](https://arxiv.org/abs/1909.06312) | arXiv · Abstract |
| `order-embeddings` | dnn | [Order-Embeddings of Images and Language](https://arxiv.org/abs/1511.06361) | arXiv · Section 2.2, Penalizing Order Violations, equation (2) |
| `pcmc-net` | dnn | [PCMC-Net: Feature-based Pairwise Choice Markov Chains](https://arxiv.org/abs/1909.11553) | arXiv · Abstract and Section 3.1, Architecture |
| `personalized-reranking` | dnn | [Personalized Re-ranking for Recommendation](https://arxiv.org/abs/1904.06813) | arXiv · Abstract |
| `pinnerformer` | gr | [PinnerFormer: Sequence Modeling for User Representation at Pinterest](https://arxiv.org/abs/2205.04507) | arXiv · Abstract |
| `pointconv` | sets | [PointConv: Deep Convolutional Networks on 3D Point Clouds](https://arxiv.org/abs/1811.07246) | arXiv · Abstract |
| `positive-derivative` | dnn, tabular | [Unconstrained Monotonic Neural Networks](https://arxiv.org/abs/1908.05164) | arXiv · Abstract |
| `probabilistic-metric` | dnn | [Probabilistic Metric Learning with Adaptive Margin for Top-K Recommendation](https://arxiv.org/abs/2101.04849) | arXiv · Abstract |
| `prototype-distance` | dnn | [Prototypical Networks for Few-shot Learning](https://arxiv.org/abs/1703.05175) | arXiv · Section 2.2, Model, equations (1) and (2) |
| `repeatnet` | gr | [RepeatNet: A Repeat Aware Neural Recommendation Machine for Session-based Recommendation](https://arxiv.org/abs/1812.02646) | arXiv · Abstract |
| `rumnet` | dnn | [Representing Random Utility Choice Models with Neural Networks](https://arxiv.org/abs/2207.12877) | arXiv · Abstract |
| `session-multimodal` | gr | [Transformers with multi-modal features and post-fusion context for e-commerce session-based recommendation](https://arxiv.org/abs/2107.05124) | arXiv · Abstract |
| `setrank` | dnn | [SetRank: Learning a Permutation-Invariant Ranking Model for Information Retrieval](https://arxiv.org/abs/1912.05891) | arXiv · Abstract |
| `soft-medoid` | sets | [Reliable Graph Neural Networks via Robust Aggregation](https://arxiv.org/abs/2010.15651) | arXiv · Abstract |
| `sr-gnn` | gr | [Session-based Recommendation with Graph Neural Networks](https://arxiv.org/abs/1811.00855) | arXiv · Abstract |
| `stochastic-gates` | tabular | [Feature Selection using Stochastic Gates](https://arxiv.org/abs/1810.04247) | arXiv · Abstract |
| `tabm` | tabular | [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210) | arXiv · Abstract |
| `tastenet` | dnn | [A Neural-embedded Choice Model: TasteNet-MNL Modeling Taste Heterogeneity with Flexibility and Interpretability](https://arxiv.org/abs/2002.00922) | arXiv · Abstract |
| `temperature` | slm, dnn, gr | [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) | arXiv · Abstract |
| `transrec` | gr | [Translation-based Recommendation](https://arxiv.org/abs/1707.02410) | arXiv · Abstract |
| `tree-retrieval` | gr | [Learning Tree-based Deep Model for Recommender Systems](https://arxiv.org/abs/1801.02294) | arXiv · Abstract |
| `underspecification` | dnn, gr, sets, slm, tabular | [Underspecification Presents Challenges for Credibility in Modern Machine Learning](https://arxiv.org/abs/2011.03395) | arXiv · Abstract |

## Engineering posts

| Note | Scope | Source | Reviewed location |
| --- | --- | --- | --- |
| `byte-bpe` | slm | [How to train a new language model from scratch using Transformers and Tokenizers](https://huggingface.co/blog/how-to-train) | Hugging Face · 2. Train a tokenizer |
| `character-rnn` | slm | [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) | Andrej Karpathy · Visualizing the predictions and the “neuron” firings in the RNN |
| `controlled-lattice` | tabular, dnn | [TensorFlow Lattice: Flexible, controlled and interpretable ML](https://blog.tensorflow.org/2020/02/tensorflow-lattice-flexible-controlled-and-interpretable-ML.html) | TensorFlow Blog · Monotonicity and pairwise trust |
| `covisit` | gr | [Build Efficient Recommender Systems with Co-Visitation Matrices and NVIDIA cuDF](https://developer.nvidia.com/blog/build-efficient-recommender-systems-with-co-visitation-matrices-and-rapids-cudf/) | NVIDIA Technical Blog · Going further |
| `cyclical-basis` | tabular | [Three Approaches to Encoding Time Information as Features for ML Models](https://developer.nvidia.com/blog/three-approaches-to-encoding-time-information-as-features-for-ml-models/) | NVIDIA Technical Blog · Approach #3: radial basis functions |
| `doordash-substitutions` | dnn | [Evolving DoorDash’s Substitution Recommendations Algorithm](https://careersatdoordash.com/blog/evolving-doordashs-substitution-recommendations-algorithm/) | DoorDash Engineering · Phase 3: Deep learning recommendations model |
| `gated-state` | gr, slm | [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) | Christopher Olah · Step-by-Step LSTM Walk Through |
| `graph-message-passing` | sets | [Graph neural networks in TensorFlow](https://research.google/blog/graph-neural-networks-in-tensorflow/) | Google Research · GNNs: Making predictions for an object in context |
| `lag-embeddings` | gr | [How to Build a Winning Deep Learning Powered Recommender System-Part 3](https://developer.nvidia.com/blog/how-to-build-a-winning-deep-learning-powered-recommender-system-part-3/) | NVIDIA Technical Blog · MLP with Session-based Matrix Factorization head (MLP-SMF) |
| `lattice-calibration` | tabular | [TensorFlow Lattice: Flexibility Empowered by Prior Knowledge](https://research.google/blog/tensorflow-lattice-flexibility-empowered-by-prior-knowledge/) | Google Research · Pre-built Estimators |
| `merlin-sessions` | gr | [Transformers4Rec: Building Session-Based Recommendations with an NVIDIA Merlin Library](https://developer.nvidia.com/blog/transformers4rec-building-session-based-recommendations-with-an-nvidia-merlin-library/) | NVIDIA Technical Blog · Steps for building an end-to-end, session-based recommendation pipeline using NVIDIA Merlin |
| `mixed-entity-ranking` | dnn | [Homepage Recommendation with Exploitation and Exploration](https://careersatdoordash.com/blog/homepage-recommendation-with-exploitation-and-exploration/) | DoorDash Engineering · Building a universal ranker to empower exploitation |
| `network-debugging` | dnn, gr, sets, slm, tabular | [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) | Andrej Karpathy · Set up the end-to-end training/evaluation skeleton |
| `playlist-towers` | gr | [Scaling deep retrieval with TensorFlow Recommenders and Vertex AI Matching Engine](https://cloud.google.com/blog/products/ai-machine-learning/scaling-deep-retrieval-tensorflow-two-towers-architecture) | Google Cloud Blog · Feature engineering |
| `ranking-gam` | dnn | [Advances in TF-Ranking](https://research.google/blog/advances-in-tf-ranking/) | Google Research · Interpretable Learning-to-Rank |
| `rax-ranking` | dnn | [Rax: Composable Learning-to-Rank Using JAX](https://research.google/blog/rax-composable-learning-to-rank-using-jax/) | Google Research · Approximate Metric Optimization |
| `retrieval-towers` | dnn, gr | [Introducing TensorFlow Recommenders](https://blog.tensorflow.org/2020/09/introducing-tensorflow-recommenders.html) | TensorFlow Blog · Two-tower model and retrieval task |
| `semantic-id-beam` | gr | [How Generative Recommenders Are Redefining RecSys at Scale](https://developer.nvidia.com/blog/how-generative-recommenders-are-redefining-recsys-at-scale/) | NVIDIA Technical Blog · Semantic ID-GR |
| `traffic-graphs` | sets | [Traffic prediction with advanced Graph Neural Networks](https://deepmind.google/blog/traffic-prediction-with-advanced-graph-neural-networks/) | Google DeepMind · On the road to novel machine learning architectures for traffic prediction |
| `twitter-split-networks` | dnn | [Ranking Tweets with TensorFlow](https://blog.tensorflow.org/2019/03/ranking-tweets-with-tensorflow.html) | The TensorFlow Blog · Split Networks |

## Original paper notes

| Note | Scope | Source | Reviewed location |
| --- | --- | --- | --- |
| `align` | dnn, gr, sets | [Stacked Cross Attention for Image-Text Matching](https://arxiv.org/abs/1803.08024) | arXiv · Original note |
| `arithmetic` | tabular, sets, temporal, dnn | [Neural Arithmetic Logic Units](https://arxiv.org/abs/1808.00508) | arXiv · Original note |
| `attention` | slm | [Attention Is All You Need](https://arxiv.org/abs/1706.03762v7) | arXiv · Original note |
| `autoint` | dnn | [AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks](https://arxiv.org/abs/1810.11921v2) | arXiv · Original note |
| `bert4rec` | gr | [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690v2) | arXiv · Original note |
| `caser` | gr | [Personalized Top-N Sequential Recommendation via Convolutional Sequence Embedding](https://arxiv.org/abs/1809.07426v1) | arXiv · Original note |
| `channel` | vision, temporal | [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507) | arXiv · Original note |
| `char` | slm | [Character-Aware Neural Language Models](https://arxiv.org/abs/1508.06615) | arXiv · Original note |
| `contour` | vision | [Holistically-Nested Edge Detection](https://arxiv.org/abs/1504.06375) | arXiv · Original note |
| `convseq` | slm | [Convolutional Sequence to Sequence Learning](https://arxiv.org/abs/1705.03122v3) | arXiv · Original note |
| `copy` | gr, slm | [Get To The Point: Summarization with Pointer-Generator Networks](https://arxiv.org/abs/1704.04368) | arXiv · Original note |
| `dcn` | dnn | [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535v2) | arXiv · Original note |
| `deepfm` | dnn | [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247v1) | arXiv · Original note |
| `deepsets` | sets, dnn | [Deep Sets](https://arxiv.org/abs/1703.06114v3) | arXiv · Original note |
| `dilated` | vision | [Multi-Scale Context Aggregation by Dilated Convolutions](https://arxiv.org/abs/1511.07122v3) | arXiv · Original note |
| `din` | dnn | [Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978v4) | arXiv · Original note |
| `edge` | sets, dnn | [Dynamic Graph CNN for Learning on Point Clouds](https://arxiv.org/abs/1801.07829) | arXiv · Original note |
| `experts` | tabular, dnn, gr | [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) | arXiv · Original note |
| `exposure` | gr, dnn | [Unbiased Learning-to-Rank with Biased Feedback](https://arxiv.org/abs/1608.04468) | arXiv · Original note |
| `expressive` | sets, dnn | [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826) | arXiv · Original note |
| `fedformer` | temporal | [FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting](https://arxiv.org/abs/2201.12740v3) | arXiv · Original note |
| `fibinet` | dnn | [FiBiNET: Combining Feature Importance and Bilinear feature Interaction for Click-Through Rate Prediction](https://arxiv.org/abs/1905.09433v1) | arXiv · Original note |
| `film` | tabular, dnn, vision, gr, temporal | [FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871) | arXiv · Original note |
| `fourier` | tabular, temporal | [Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains](https://arxiv.org/abs/2006.10739) | arXiv · Original note |
| `ft` | tabular | [Revisiting Deep Learning Models for Tabular Data](https://arxiv.org/abs/2106.11959v5) | arXiv · Original note |
| `gate` | temporal, tabular, gr | [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363) | arXiv · Original note |
| `geometry` | vision | [Deformable Convolutional Networks](https://arxiv.org/abs/1703.06211) | arXiv · Original note |
| `gru` | slm | [Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling](https://arxiv.org/abs/1412.3555v1) | arXiv · Original note |
| `gru4rec` | gr | [Session-based Recommendations with Recurrent Neural Networks](https://arxiv.org/abs/1511.06939v4) | arXiv · Original note |
| `hrnet` | vision | [Deep High-Resolution Representation Learning for Visual Recognition](https://arxiv.org/abs/1908.07919v2) | arXiv · Original note |
| `instance` | vision | [Instance Normalization: The Missing Ingredient for Fast Stylization](https://arxiv.org/abs/1607.08022) | arXiv · Original note |
| `metric` | sets, dnn, gr, tabular | [FaceNet: A Unified Embedding for Face Recognition and Clustering](https://arxiv.org/abs/1503.03832) | arXiv · Original note |
| `mobile` | vision | [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications](https://arxiv.org/abs/1704.04861v1) | arXiv · Original note |
| `multiview` | gr, slm, sets, temporal, dnn | [A Structured Self-attentive Sentence Embedding](https://arxiv.org/abs/1703.03130) | arXiv · Original note |
| `nam` | tabular | [Neural Additive Models: Interpretable Machine Learning with Neural Nets](https://arxiv.org/abs/2004.13912v2) | arXiv · Original note |
| `ngram` | slm, temporal | [Convolutional Neural Networks for Sentence Classification](https://arxiv.org/abs/1408.5882) | arXiv · Original note |
| `norm` | slm, tabular, temporal, gr | [Layer Normalization](https://arxiv.org/abs/1607.06450) | arXiv · Original note |
| `numemb` | tabular | [On Embeddings for Numerical Features in Tabular Deep Learning](https://arxiv.org/abs/2203.05556v4) | arXiv · Original note |
| `order` | slm, gr | [Effective Use of Word Order for Text Categorization with Convolutional Neural Networks](https://arxiv.org/abs/1412.1058) | arXiv · Original note |
| `partial` | vision | [Image Inpainting for Irregular Holes Using Partial Convolutions](https://arxiv.org/abs/1804.07723) | arXiv · Original note |
| `patchtst` | temporal | [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730v2) | arXiv · Original note |
| `periodic` | tabular, temporal | [Implicit Neural Representations with Periodic Activation Functions](https://arxiv.org/abs/2006.09661) | arXiv · Original note |
| `phase` | vision | [Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network](https://arxiv.org/abs/1609.05158) | arXiv · Original note |
| `pointer` | gr, dnn | [Pointer Networks](https://arxiv.org/abs/1506.03134) | arXiv · Original note |
| `pointnet` | sets | [PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation](https://arxiv.org/abs/1612.00593v2) | arXiv · Original note |
| `pointnext` | sets | [PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space](https://arxiv.org/abs/1706.02413v1) | arXiv · Original note |
| `pool` | sets, dnn, temporal, tabular | [Principal Neighbourhood Aggregation for Graph Nets](https://arxiv.org/abs/2004.05718) | arXiv · Original note |
| `relations` | sets, dnn, tabular, gr, temporal | [A simple neural network module for relational reasoning](https://arxiv.org/abs/1706.01427) | arXiv · Original note |
| `relative` | slm, gr, temporal | [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860) | arXiv · Original note |
| `residual` | vision, temporal | [Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising](https://arxiv.org/abs/1608.03981) | arXiv · Original note |
| `resnet` | vision | [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385v1) | arXiv · Original note |
| `rope` | slm | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864v5) | arXiv · Original note |
| `sasrec` | gr | [Self-Attentive Sequential Recommendation](https://arxiv.org/abs/1808.09781v1) | arXiv · Original note |
| `select` | tabular | [TabNet: Attentive Interpretable Tabular Learning](https://arxiv.org/abs/1908.07442) | arXiv · Original note |
| `skip` | vision | [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) | arXiv · Original note |
| `slate` | dnn, gr | [Seq2Slate: Re-ranking and Slate Optimization with RNNs](https://arxiv.org/abs/1810.02019) | arXiv · Original note |
| `sort` | sets, dnn, tabular, temporal | [Stochastic Optimization of Sorting Networks via Continuous Relaxations](https://arxiv.org/abs/1903.08850) | arXiv · Original note |
| `squeeze` | vision | [SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size](https://arxiv.org/abs/1602.07360v4) | arXiv · Original note |
| `table-deepfm` | tabular | [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247v1) | arXiv · Original note |
| `tcn` | slm | [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271v2) | arXiv · Original note |
| `tcn-time` | temporal | [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271v2) | arXiv · Original note |
| `tie` | gr, slm | [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) | arXiv · Original note |
| `tiger` | gr | [Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065v3) | arXiv · Original note |
| `time` | temporal, gr | [Time2Vec: Learning a Vector Representation of Time](https://arxiv.org/abs/1907.05321) | arXiv · Original note |
| `timesnet` | temporal | [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://arxiv.org/abs/2210.02186v3) | arXiv · Original note |
| `transformer-set` | sets | [Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks](https://arxiv.org/abs/1810.00825v3) | arXiv · Original note |
