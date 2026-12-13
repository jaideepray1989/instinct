# Reranking notes

Training pairs can occur in either order. I added reverse transitions and shared-reviewer links to forward counts, then varied the balance between these signals and product text. All first-wave proposals beat the starter in every validation cell. The balanced blend won on Instruments and Music GR. The graph-heavy model led on Music SLM and DNN.

For trial 4 I stayed near the balanced blend on Instruments and moved toward the graph-heavy model on Music. This improved on wave one in five cells. The original blend remained best on Instruments GR. Trial 5 pooled pair counts and gave extra weight to low-degree reviewers. It won no cells. Trial 6 reduced the popularity weight for candidates with direct graph support and emphasized strong links. It won on Music GR and SLM. Trial 4 led on Instruments SLM and DNN and Music DNN. The small gaps on Music do not establish a reliable ordering on unseen data.
