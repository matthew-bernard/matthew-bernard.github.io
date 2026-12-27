generate_temporal_blocks <- function(n_samples = 240, n_features = 6, n_blocks = 4, seed = 42) {
  set.seed(seed)
  block_ids <- rep(0:(n_blocks - 1), each = n_samples / n_blocks)
  X <- matrix(rnorm(length(block_ids) * n_features), nrow = length(block_ids)) + 0.5 * block_ids
  w_true <- seq(1.0, -0.5, length.out = n_features)
  y <- as.vector(X %*% w_true) + 0.25 * rnorm(length(block_ids))
  list(X = X, y = y, block_ids = block_ids)
}
