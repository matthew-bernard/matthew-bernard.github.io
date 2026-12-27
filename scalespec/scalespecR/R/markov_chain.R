simulate_top_to_random <- function(n, T_steps = 4000, seed = 42) {
  set.seed(seed)
  w <- sample(c(rep(0L, n), rep(1L, n)))
  f_first <- numeric(T_steps)
  for (t in seq_len(T_steps)) {
    first <- w[1]
    w <- append(w[-1], first, after = sample(0:(2 * n - 1), 1))
    f_first[t] <- which(w == 1L)[1] - 1
  }
  f_first
}
