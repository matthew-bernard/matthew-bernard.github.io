library(scalespecR)
P <- build_transition_matrix(2)
stopifnot(nrow(P) == 6, ncol(P) == 6, all(abs(rowSums(P) - 1) < 1e-12), all(abs(colSums(P) - 1) < 1e-12))
