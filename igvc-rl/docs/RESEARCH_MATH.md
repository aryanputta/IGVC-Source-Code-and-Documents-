# Experimental research mathematics

## Paired evaluation

Inspired by the evaluation methodology in Agarwal et al., Deep Reinforcement Learning at the Edge of the Statistical Precipice (NeurIPS 2021): https://proceedings.neurips.cc/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf

Our implementation is a simpler paired course-level bootstrap, not a reproduction of the paper's stratified bootstrap. For matched course scores A_i and B_i, define D_i=A_i-B_i. Estimate the mean contrast by sum(D_i)/n. Resample whole independent course pairs with replacement and take the 2.5 and 97.5 percentiles of the resampled means. Repeated runs within one course must be aggregated under a predeclared rule, not treated as independent courses. The interval is exploratory for small samples; a fixed fixture suite does not establish population generalization. Retain timeouts and failures in the endpoint.

## Risk grid

Each traversable edge has cost 1 + lambda*risk(destination), with lambda and risk nonnegative. Manhattan distance is admissible and consistent on the four-connected grid because each edge costs at least one and Manhattan distance decreases by at most one per edge. This does not prove physical collision avoidance.

## Directional covariance

For a unit normal n and covariance P, the projected variance is n^T P n. Under a Gaussian linear projection assumption, a k-standard-deviation margin is k sqrt(n^T P n). It is not a joint trajectory collision probability or a certified safety guarantee.

All modules are experimental offline utilities. No physical actuator integration. Source notes informed the evaluation design; no full-text paper replication or novelty claim is made.
