library(scalespecR)
P <- build_transition_matrix(3)
d <- spectral_diagnostics(P, 3)
stopifnot(abs(d$spectral_gap - 1/3) < 1e-12, d$eig_discrepancy < 1e-12)
