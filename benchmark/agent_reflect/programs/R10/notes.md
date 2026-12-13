# R10 validation notes

The Patio description probe motivated an isolated centered-description bonus in trial 1. All three Music families improved. Of the Instruments families, only DNN improved. I kept the neural contribution in the alternative blends and scaled it per user to keep the relative weights comparable across families.

Trial 2 led on Instruments with a stronger popularity prior and discounted pair counts. Trial 3 led on Music with a larger contribution from shared review history. Neither comparison isolates a single cause.

Trial 4 tested one change against each domain's first-wave winner. Increasing the description weight on Music improved all families. Increasing the exact category weight on Instruments hurt all families despite the modest Patio category gains.

Trial 5 ranked first in all six validation comparisons. It combined normalized pair counts with shared-reviewer evidence before log compression. Instruments received a larger popularity weight than Music. The stronger graph contribution, smaller neural coefficient and other changes were tested together, so the results do not identify which change drove the gain. Trial 6 also beat each first-wave winner. Held-out test performance remains unknown.
