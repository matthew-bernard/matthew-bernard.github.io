relative_drift <- function(z_low, z_fp64, eps = 1e-12) {
  sqrt(sum((z_low - z_fp64)^2)) / (sqrt(sum(z_fp64^2)) + eps)
}
