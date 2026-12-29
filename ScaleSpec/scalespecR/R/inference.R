paired_bootstrap_diff <- function(a, b, n_boot = 2000, conf = 0.95, seed = 42) {
  set.seed(seed)
  diff <- a - b
  n <- length(diff)
  means <- replicate(n_boot, mean(diff[sample.int(n, n, replace = TRUE)]))
  alpha <- (1 - conf) / 2
  c(mean_diff = mean(diff), ci_low = unname(quantile(means, alpha)), ci_high = unname(quantile(means, 1 - alpha)))
}
