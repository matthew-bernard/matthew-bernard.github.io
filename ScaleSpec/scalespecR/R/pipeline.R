run_full_pipeline <- function(out_dir = "outputs/r") {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  spec_rows <- lapply(2:5, function(n) {
    P <- build_transition_matrix(n)
    as.data.frame(spectral_diagnostics(P, n))
  })
  write.csv(do.call(rbind, spec_rows), file.path(out_dir, "spectral_results.csv"), row.names = FALSE)

  mc_rows <- lapply(2:5, function(n) {
    f <- simulate_top_to_random(n, T_steps = 4000, seed = 42 + n)
    data.frame(n = n, mean_first = mean(f), sd_first = sd(f))
  })
  write.csv(do.call(rbind, mc_rows), file.path(out_dir, "markov_chain_results.csv"), row.names = FALSE)

  dat <- generate_temporal_blocks()
  opt_u <- run_optimizer(dat$X, dat$y, strategy = "uniform")
  opt_b <- run_optimizer(dat$X, dat$y, strategy = "block", block_ids = dat$block_ids)
  opt_df <- data.frame(strategy = c("uniform", "block"), final_loss = c(opt_u$final_loss, opt_b$final_loss))
  write.csv(opt_df, file.path(out_dir, "optimization_results.csv"), row.names = FALSE)

  meta <- '{"language":"R","package":"scalespecR","seed":42,"n_values":[2,3,4,5]}'
  writeLines(meta, file.path(out_dir, "experiment_metadata.json"))
}
