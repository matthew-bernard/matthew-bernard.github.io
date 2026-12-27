sample_minibatch <- function(X, y, batch_size = 32, strategy = "uniform", block_ids = NULL) {
  N <- length(y)
  if (strategy == "uniform" || is.null(block_ids)) {
    idx <- sample.int(N, min(batch_size, N), replace = FALSE)
  } else {
    b <- sample(unique(block_ids), 1)
    pool <- which(block_ids == b)
    idx <- sample(pool, min(batch_size, length(pool)), replace = length(pool) < batch_size)
  }
  list(X = X[idx, , drop = FALSE], y = y[idx], idx = idx)
}
