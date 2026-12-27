enumerate_balanced_words <- function(n) {
  idx <- combn(2 * n, n)
  m <- ncol(idx)
  mat <- matrix(0L, nrow = m, ncol = 2 * n)
  for (j in seq_len(m)) mat[j, idx[, j]] <- 1L
  mat
}
