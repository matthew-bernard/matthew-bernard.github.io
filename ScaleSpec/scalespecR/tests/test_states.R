library(scalespecR)
s2 <- enumerate_balanced_words(2)
stopifnot(nrow(s2) == 6, ncol(s2) == 4, all(rowSums(s2) == 2))
