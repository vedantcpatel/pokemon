// Bradley-Terry with informative priors (nn/docs/bt-priors.md).
//
//   logit P(A wins) = sum_{i in A} beta_i - sum_{j in B} beta_j
//                   + sum_{pairs in A} theta - sum_{pairs in B} theta
//                   + sum_{i in A, j in B} delta_ij + side[format]
//
//   beta_i   = X_i   . gamma  + tau_b * z_b[i]        species: prior mean from base stats, types, usage
//   theta_p  = S_p   . kappa  + tau_t * z_t[p]        teammate pair: Smogon lift, partner statements
//   delta_q  = M_q   . lambda + tau_d * z_d[q]        cross pair: damage, 1v1, speed, counter rate, analyses
//
// Pairs that are rare get no z of their own: their term is the prior mean exactly.  So the design has
// a dense block per game, the SUM of the prior features over every pair on the sheets (XS, SS, MS), and
// sparse +1/-1 indicator blocks for the species (U), the kept teammate pairs (W) and the kept cross
// pairs (C).  The sparse blocks are passed in CSR form (rstan::extract_sparse_parts / Matrix).
data {
  int<lower=1> N;                       // games
  int<lower=1> V;                       // species
  int<lower=0> Pw;                      // kept teammate pairs
  int<lower=0> Pc;                      // kept cross pairs
  int<lower=1> K;                       // formats (side-term groups)
  int<lower=1> Kx;                      // species covariates
  int<lower=1> Ks;                      // teammate-pair features (2)
  int<lower=1> Km;                      // cross-pair features (5)
  array[N] int<lower=0, upper=1> y;     // 1 if A (player 1) won
  array[N] int<lower=1, upper=K> fmt;
  matrix[N, Kx] XS;                     // sum over A of x_i minus sum over B, standardised
  matrix[N, Ks] SS;                     // sum over A's 15 pairs of s minus B's, standardised
  matrix[N, Km] MS;                     // sum over the 36 pairings of m_ij, standardised
  // U: species indicators, +1 per species on A, -1 per species on B  (N x V, CSR)
  int<lower=0> nU; vector[nU] Uw; array[nU] int<lower=1> Uv; array[N + 1] int<lower=1> Uu;
  // W: kept teammate pairs, +1 on A, -1 on B  (N x Pw, CSR)
  int<lower=0> nW; vector[nW] Ww; array[nW] int<lower=1> Wv; array[N + 1] int<lower=1> Wu;
  // C: kept cross pairs, +1 if (a on A, b on B), -1 if (a on B, b on A), pair stored as a < b  (N x Pc, CSR)
  int<lower=0> nC; vector[nC] Cw; array[nC] int<lower=1> Cv; array[N + 1] int<lower=1> Cu;
  real<lower=0> tau_scale;              // half-normal scale for the taus (0.2 is a sensible start)
}
parameters {
  vector[Kx] gamma;
  vector[Ks] kappa;
  vector[Km] lambda;
  vector[K] side;
  real<lower=0> tau_b;
  real<lower=0> tau_t;
  real<lower=0> tau_d;
  vector[V] z_b;                        // non-centred departures from the prior means
  vector[Pw] z_t;
  vector[Pc] z_d;
}
model {
  vector[N] eta = XS * gamma + SS * kappa + MS * lambda + side[fmt]
                + tau_b * csr_matrix_times_vector(N, V, Uw, Uv, Uu, z_b);
  if (Pw > 0) eta += tau_t * csr_matrix_times_vector(N, Pw, Ww, Wv, Wu, z_t);
  if (Pc > 0) eta += tau_d * csr_matrix_times_vector(N, Pc, Cw, Cv, Cu, z_d);
  y ~ bernoulli_logit(eta);
  gamma ~ normal(0, 1);
  kappa ~ normal(0, 1);
  lambda ~ normal(0, 1);
  side ~ normal(0, 0.5);
  tau_b ~ normal(0, tau_scale);
  tau_t ~ normal(0, tau_scale);
  tau_d ~ normal(0, tau_scale);
  z_b ~ std_normal();
  z_t ~ std_normal();
  z_d ~ std_normal();
}
generated quantities {
  // the departures on their own scale; add the prior means (X_i . gamma etc., computed in R) for beta, theta, delta
  vector[V] u = tau_b * z_b;
  vector[Pw] v = tau_t * z_t;
  vector[Pc] w = tau_d * z_d;
}
