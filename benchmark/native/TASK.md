# Next-event recommendation research

Maximize full-catalog validation NDCG@10 on nine equally weighted tasks. Write actual PyTorch changes, evaluate them in four batches and adapt after each batch. The best validation model per task wins, with earlier trial winning ties. The area under the running best curve also matters. Generalization matters. Avoid tuning to tiny fluctuations.

Read starter.py for NextItem(family, recipe, train). Trial 1 is always its recipe 0 at learning rate .003. You can reuse or extend the starter and implement new algorithms. Preserve each core family as an active learned component. GR must use a conditional two-token decoder. SLM must use frozen title vectors with learned projections. DNN must use a neural collaborative history MLP. Hybrid models are allowed. Do not substitute a non-neural model. Use only supplied training tensors as data.

Data are MovieLens 100K (ml100k), Amazon Musical Instruments (instruments) and Amazon Digital Music (music). Any interaction is positive, predicting all items in the next timestamp group. Entire known history is excluded at scoring. No item repeats within user. Older groups precede recent ones, with arbitrary ID order within ties. Short histories are common, especially for Amazon. The training pack contains x (long [pairs,20], right-aligned item IDs, -1 left padding), y (long [pairs], one target per row), pop (long [N], item training counts), text (float [N,384], normalized MiniLM title vectors, some missing titles share one vector), order (long [N], item indices grouped by semantic similarity). There are 900 to 3568 items, 3228 to 93732 training rows. No user identifiers. Rows for simultaneous targets share a prefix.

Create wave1.py, then wave2.py, wave3.py and wave4.py. For each wave run ./run 1 (or 2, 3, 4 respectively), read the output and ONLY THEN design the next wave. Do not edit earlier waves after scoring. Prior waves are importable. Each file implements:

    from starter import NextItem
    def build(domain, family, trial, train):
        # return PyTorch module, float AdamW learning rate, short hypothesis (<=240 chars)
        return NextItem(family, 0, train), .003, "Example"

Family is gr, slm or dnn. Trial numbers are GLOBAL 1-5, 6-10, 11-15, 16-20. The runner handles trial 1, so implement 2-5 first. Each call scores all nine tasks for five trials at a common seed. Use distinct changes for each trial per task. You can vary the code by domain and family. The runner prints final validation scores. scoresN.json also records training losses by epoch and CPU time. Each failed fit consumes its slot. Later waves can fix mistakes.

The module takes x [batch,20] and returns float full-catalog logits [batch,N]. The runner fixes AdamW, full softmax cross entropy, five epochs, up to 4096 examples drawn per epoch, batch size 256. One CPU thread per fit. Four CPU seconds per fit including preprocessing and final evaluation (up to 4788 validation users in batches of 512). Keep models small and vectorized, at most one million trainable parameters. No extra fitting loops. Avoid [batch,20,N] tensors in training. Implement torch-only code with no file access, external data, seeds, threading changes or global caches. Do not inspect or mutate evaluator internals. No batch-dependent inference or user lookup.

Use only the files in your assigned directory. The optional reference material, if provided, is for reading only. Consult relevant references before coding and when useful after feedback. Record references used, proposed changes and observed results in brief notes.md. Do not use the network, inspect other directories, read other experiments or modify the runner. Only ./run may train or evaluate. No git commands. Finish all four waves.
