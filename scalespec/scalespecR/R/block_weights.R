block_weighted_estimator <- function(values, block_ids) {
  blocks <- sort(unique(block_ids))
  mu_b <- sapply(blocks, function(b) mean(values[block_ids == b]))
  pi_b <- sapply(blocks, function(b) mean(block_ids == b))
  sum(pi_b * mu_b)
}
