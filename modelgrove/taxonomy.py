"""Decision templates for static discovery. One signal can belong to several topics."""
from typing import NamedTuple


class Topic(NamedTuple):
    question: str
    signals: str
    check: str


TOPICS = {
    "data": Topic("Is data quality limiting performance?",
                  "dataset preprocess filter_interactions min_rating deduplicate data_augmentation",
                  "Count affected users and items before and after preprocessing."),
    "history": Topic("Should I change the user history length?",
                     "maxlen max_seq_len max_seq_length max_item_list_length history_length padding_idx",
                     "Inspect the oldest event retained for a long history."),
    "features": Topic("Which input signals should I test?",
                      "features feature_names user_features item_features timestamp time_bias",
                      "Ablate one input and check for leakage after the event cutoff."),
    "embeddings": Topic("Should I change embedding dimensions or sharing?",
                        "embedding embedding_size embedding_dim item_embedding hidden_size",
                        "Check lookup width and verify whether output weights are tied."),
    "architecture": Topic("Which sequence encoder should I use?",
                          "gru gru4rec sasrec hstu lstm transformerencoder multiheadattention",
                          "Compare at fixed inputs, evaluation protocol and compute budget."),
    "attention": Topic("Which attention mechanism can I change?",
                       "attention multiheadattention n_heads num_heads num_attention_heads attention_mask attn_dropout_prob",
                       "Check head divisibility and perturb future positions to test masking."),
    "capacity": Topic("Should I add depth or width?",
                      "n_layers num_layers num_blocks hidden_size hidden_units inner_size n_heads num_heads",
                      "Record parameter count and time per step for a single change."),
    "objective": Topic("Which objective matches the retrieval task?",
                       "loss_type calculate_loss bprloss crossentropyloss bcewithlogitsloss sampled_softmax",
                       "Check target construction, score shapes and loss reduction."),
    "sampling": Topic("How should I select training negatives?",
                      "neg_sampling train_neg_sample_args negative_sampler negative_sampling num_negatives bprloss",
                      "Check that positive examples cannot enter their own negative set."),
    "optimization": Topic("How can I improve convergence?",
                          "learning_rate lr optimizer adam adamw scheduler warmup_steps clip_grad_norm",
                          "Log the effective learning rate and compare matched seeds."),
    "regularization": Topic("How can I reduce overfitting?",
                           "dropout dropout_rate dropout_prob hidden_dropout_prob attn_dropout_prob weight_decay l2_emb",
                           "Compare training and validation curves after changing one regularizer."),
    "efficiency": Topic("How can I improve quality under a compute budget?",
                        "batch_size train_batch_size max_seq_len num_workers use_amp gradient_accumulation_steps",
                        "Measure elapsed training time, memory and validation quality together."),
    "evaluation": Topic("Can I trust the reported ranking improvement?",
                        "evaluate valid_metric ndcg recall eval_args test split full_sort_predict",
                        "Verify split boundaries and candidate eligibility before comparing scores."),
    "transfer": Topic("Which previous training state can I reuse?",
                      "resume_checkpoint load_state_dict checkpoint state_dict_path pretrained_model",
                      "Check optimizer state, model shapes and the next training step."),
    "inference": Topic("How do I produce recommendations from a trained model?",
                       "predict full_sort_predict recommend topk load_state_dict item_seq_len",
                       "Check one item score against its full-catalog score and verify masking."),
}
