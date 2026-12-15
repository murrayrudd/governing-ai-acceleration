# Experimental design

The unit of comparison is one laboratory facing the same technological history and assessment workload under each arrangement. The model follows the laboratory from the opening of its review through the first eligible use of the qualifying model. The assessment can still be incomplete at that date.

## Technology and evidence

The 18 observations in [frontier.csv](baseline/engine/frontier.csv) were digitized from Figure 1 of [Jones et al. (2026)](https://www.anthropic.com/research/working-papers/2026-04). The research technology follows their Equation 19. The reference grid in [cases.csv](baseline/engine/cases.csv) is an approximate reconstruction with inferred parameter nodes. The simulation uses separate parameter draws, excludes duplicate grid points, and holds initial conditions constant within each comparison.

Two families of trajectories allow for constant or rising compute elasticity. Each family has four blocks of 128 discovery paths and four blocks of 64 check paths. Each path has 32 assessment contexts, giving 32,768 discovery cases and 16,384 check cases. The design file also defines a pilot and an anchor context that are excluded from the main comparison. Each laboratory starts with a 14-day wait. It can lift the wait, retain it, extend it to 60 or 90 days, or condition a change on evidence from tests at 14-day intervals. The model integrates over report histories within each case. It assigns no probabilities to technological futures.

## Performance and selection

The model keeps separate records of assessment completion, the timing of corrections, services forgone, and residual harm. At the reference settings a complete remedy averts 80% of baseline exposure. The actors assign weights of 0.25 and 0.75 to harm and the complementary weights to services. Each accepts at most 0.35 units of weighted loss. Joint acceptance requires both actors to meet their limits in the same history. It does not imply that either actor prefers the change to continuation.

The design combines 16 procedures with two staffing levels. Reassigning staff increases review output by 25% and displaces 0.10 units of services. The 64 settings cross two technology families, four estimates of the cost of delaying services, two exposure levels, two ways of implementing corrections, and two pairs of weights. The model compares 32 fixed arrangements and 7,936 distinct instructions with two branches conditional on workload. Each instruction is evaluated against the best coverage attainable in each setting. The selected instruction minimizes the largest of those shortfalls. Ties within 1e-9 percentage points favor fewer branches, then the order of the arrangements in the model.

The check sample was available during earlier research on timing. The comparison of joint acceptance and subsequent extensions are exploratory. The selected rules are fixed on the discovery sample before comparison on the check sample. The additional analyses examine the effects of technical and administrative constraints, service standards, alternative policy menus, and disagreement about the cost of delay. The counts describe a computational design. They provide no estimate of public preferences, social welfare, or the likelihood that a laboratory will face any particular future.
