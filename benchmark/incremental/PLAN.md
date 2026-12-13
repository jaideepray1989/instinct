# Incremental KB value in a paired native GPT experiment

**Question.** With the same strong trained recommender, feature access and number of attempts, does changing only the ModelGrove retrieval corpus improve the code selected by fresh native GPT coding agents?

## Assignment

Run nine pairs of fresh native GPT sessions in shuffled opaque folders. One session handles six cells comprising two target domains (Amazon Musical Instruments and Digital Music) and three model families (GR, SLM, DNN). Identical task, model, runner, inputs, mask, seed within pair and fixed feature set. Use a common natural-language query, lexical search and the same evidence slots. Each receives eight L2 playbooks, four common anchor scores and twelve retrieved rows of three-seed auxiliary scores spanning the three families. Reading the packet is required. Agents write independent deterministic PyTorch scoring code. No other files, network or knowledge of prior test results. Directory isolation is by instruction on a shared machine.

* Original uses the eight pre-expansion implementation graphs and the 162 pilot observations from MovieLens 1M and Patio.
* Expanded adds the Patio graph distilled from six papers and repositories and the 108 Patio validation scoring records. Exactly the same retrieval and grouping code selects text for both arms. New hits can displace old hits. Text lengths can vary.
* Exclude the target-domain grid and all prior native sessions. Do not include any held-out scores, target outcome history or previous agent programs. The two target datasets have been studied before by the benchmark authors. They are held out from these reference packets, not new datasets.

## Budget and scoring

Reuse the five-epoch mixed recipe in both conditions. Fit once per domain, model and seed. Each agent writes three candidate rerankers in the first wave, observes validation NDCG@10 and writes three more. A different formula is allowed per cell. No choice menu. No new input or model training by the agent. Validate all six attempts, preserving the best so far including the common starter. Earliest wins ties. Failed attempts consume slots. Record the programs and validation results before scoring any final users. Retain the trial-three and trial-six winners per task for paired evaluation on five fresh training seeds. No further agent feedback. Compare equally weighted cells and pairs. The same final user split and refit seeds apply across pairs.

The single primary endpoint is the paired change in mean full-catalog test NDCG@10 at six attempts. Report the relative difference of means. Compute the exact two-sided sign-flip p-value on nine whole pair differences (512 flips, alpha 0.05). Report 95% paired bootstrap intervals resampling whole agent pairs and a joint sensitivity resampling pairs, refit seeds and users within each domain, sharing the same samples across arms and families. Use 5,000 draws or more. Do not count six tasks or refits as independent agent replicates. Secondary comparisons include test at three, validation area (mean running best after attempts one to six), end validation, Recall@10, hit rate, failures and consistency by domain. Treat secondary comparisons as descriptive. Check exact equality on the common starting model. No claim about a KB-free arm, component attribution, token savings, or full architecture search.
