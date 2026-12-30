# Can joint training keep a useful plan and learn when to use its challenger?

This is a public development experiment. The earlier raw scores of the individual components on these tasks are known. The combinations are new. Use the same 14 familiar tasks and three paired proposal draws from the two-paper study. Do not open any private workloads or draw new conclusions from the old significance tests.

## Before fitting

Reconstruct the original reviewed components and ranking from the four-edit state, before either final fit. The fifth proposal stays fixed. The sixth tested model contains both the original Max sixth architecture and the highest ranked non-backup option from the same anonymous vote. Use that option even when it ranks below Max. This can be either a standalone architecture or a residual on the current leader. Do not consult the individual scores to choose the attachment. An absent alternative, invalid vote or failed mixture check keeps the original sixth plan. No replacement author. Use the same rules for the independent author N and the author K drawing on the expanded library. Each pair uses the same author, editorial, ranking and training opportunities. No new model sampling.

Test two variants per author in separate six-edit paths. Adaptive starts at equal weights and learns two weights per example. For slates, weight the centered utilities using confidence and disagreement summaries. For retrieval, attend to session events and mix normalized probabilities. Fixed has the same components at constant half weights. Each model trains from scratch in a single graph with the official optimizer, seeds and step budget. No pretraining, extra optimizer steps or model selection inside an edit. Probe both components for gradient flow without fitting or using training targets. Freeze all choices before measuring either variant. Report failed trials, elements and CPU cost. Preserve any timeouts and the official validation lock. Never select the best of the two policies per task.

## Decision

Primary comparison is K adaptive minus N adaptive in retained public validation NDCG@10. Average both seed scores, then the three paired contrasts within task, then weight all 14 tasks equally. Treat absolute differences at most 1e-12 as ties. Give task, family, draw and leave-one-task-out results. Compare both adaptive models with their fixed counterparts. Also report the historical common Max and both single votes from the same menus. Keep the distinction between the joint architecture and any benefit from additional literature.

Advance only if adaptive K exceeds adaptive N, common Max, the two previous votes and fixed K overall and within each family, its gap over adaptive N stays positive when any one task is left out, and at least nine task means differ from adaptive N. Passing these development checks would motivate testing on new data. No significance claim on this panel and no change to defaults.

## Preflight clarification before any new model fits

An initial probe at revision 9917776 also required a nonzero gradient for the mixing weights. It excluded 27 adaptive combinations and none of their fixed counterparts. Two zero-start residual models can produce identical predictions until they learn different corrections. Requiring their mixing coefficient to matter at initialization would change which models enter the fixed comparison. Require nonzero ranking gradients for both component models in both arms and a connected, finite gate gradient for the adaptive arm. Log the initial gate gradient even when zero. After fitting, report how often the gate varied across the first 256 training inputs. This descriptive check has no effect on selection.
