library(scalespecR)
for (n in 2:5) {
  d <- spectral_diagnostics(build_transition_matrix(n), n)
  stopifnot(abs(d$spectral_gap - 1/n) < 1e-12)
}
