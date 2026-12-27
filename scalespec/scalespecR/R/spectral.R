theoretical_spectrum <- function(n) {
  eigs <- c(1.0)
  for (j in 0:(2 * n - 2)) {
    L <- 2 * n - 2 - j
    lo <- max(0, L - n + 1)
    hi <- min(L, n - 1)
    mult <- if (lo <= hi) sum(sapply(lo:hi, function(i) choose(L, i))) else 0
    if (mult > 0) eigs <- c(eigs, rep(j / (2 * n), mult))
  }
  sort(eigs)
}

spectral_diagnostics <- function(P, n) {
  ev <- Re(eigen(P, only.values = TRUE)$values)
  ev_sort <- sort(ev, decreasing = TRUE)
  lambda_sub <- max(abs(ev_sort[-1]))
  gamma_n <- 1 - lambda_sub
  list(
    n = n, state_space_size = nrow(P), lambda_sub = lambda_sub,
    spectral_gap = gamma_n, relaxation_time = 1 / gamma_n,
    eig_discrepancy = max(abs(sort(ev) - theoretical_spectrum(n)))
  )
}
