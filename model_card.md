# Pulse model card

Version: eICU demo, 16 Nov 2026. Seeds 42–46. Not for clinical use.

## Question

Will this adult, discharged alive from the ICU, have a later ICU stay in the same hospitalization?

## Data

eICU Collaborative Research Database Demo. One row per ICU stay. Age at least 18. ICU deaths excluded. 2,375 stays, 1,747 patients, 335 positives (14.1%).

The label counts a later stay whose admission is at or after this discharge. 198 of the 335 positives exist only because a gap of zero minutes counts. A strict “after” rule leaves 137 positives. No higher-visit stay starts before this discharge.

## Deployed model

L2 logistic regression, saga, C=10, Platt scaling fit on training-fold scores. Chosen as the highest mean AUROC. That ranking is not significant against the other four models. EBM is better on AUPRC and Brier (paired corrected t-test, p=0.038 for both). The deployed model was not changed.

## What the score actually uses

Same 25 patient-level evaluations, L2 logistic, C fixed at 10.

| Features | AUROC (95% CI) | AUPRC (95% CI) | Brier (95% CI) |
|---|---|---|---|
| All features | 0.874 (0.817–0.915) | 0.683 (0.568–0.812) | 0.063 (0.046–0.076) |
| Discharge destination only | 0.877 (0.838–0.920) | 0.655 (0.554–0.773) | 0.055 (0.041–0.069) |
| All features except destination | 0.597 (0.546–0.650) | 0.211 (0.164–0.258) | 0.120 (0.101–0.136) |

Without destination, Brier matches a constant prediction of the base rate (about 0.121). An in-sample destination-only score of 0.890 is optimistic and is not the cross-validated result.

Pulse-NoDest is the same L2 model trained without discharge destination. It answers the harder question. It does not replace the slide model.

## Not in the matrix

Hospital death, hospital length of stay, and hospital discharge location are not features. ICU discharge destination is known at ICU discharge and is a feature of the deployed model only.

## Limits

Demo cohort, wide intervals, no clinician review of the explanations. What-if edits are associations, not causal effects.
