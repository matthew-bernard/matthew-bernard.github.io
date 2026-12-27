run_optimizer <- function(X, y, lr = 0.01, epochs = 15, batch_size = 32, strategy = "uniform", block_ids = NULL, seed = 42) {
  set.seed(seed)
  d <- ncol(X)
  w <- rep(0, d)
  m <- rep(0, d)
  v <- rep(0, d)
  step <- 0
  for (ep in seq_len(epochs)) {
    for (b in seq_len(max(1, floor(nrow(X) / batch_size)))) {
      step <- step + 1
      mb <- sample_minibatch(X, y, batch_size, strategy, block_ids)
      g <- as.vector(t(mb$X) %*% (mb$X %*% w - mb$y)) / length(mb$y)
      m <- 0.9 * m + 0.1 * g
      v <- 0.999 * v + 0.001 * (g^2)
      w <- w - lr * (m / (1 - 0.9^step)) / (sqrt(v / (1 - 0.999^step)) + 1e-8)
    }
  }
  list(w = w, final_loss = mean((X %*% w - y)^2))
}
