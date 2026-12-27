build_transition_matrix <- function(n) {
  states <- enumerate_balanced_words(n)
  m <- nrow(states)
  keys <- apply(states, 1, paste, collapse = "")
  map <- setNames(seq_len(m), keys)
  P <- matrix(0, nrow = m, ncol = m)
  for (i in seq_len(m)) {
    w <- states[i, ]
    first <- w[1]
    rem <- w[-1]
    for (r in 0:(2 * n - 1)) {
      nxt <- append(rem, first, after = r)
      j <- map[[paste(nxt, collapse = "")]]
      P[i, j] <- P[i, j] + 1 / (2 * n)
    }
  }
  P
}
