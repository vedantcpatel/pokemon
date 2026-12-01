# The prediction engine: the six-against-six team model of bt/model/model.qmd, in R.
#
#   logit P(your team wins) = sum of species strengths (yours minus theirs)
#                           + sum of teammate terms (yours minus theirs)
#                           + sum of matchup terms over the 36 pairings
#
# make_engine() takes the model saved by bt/app/build_data.R (data/<regulation>/engine.rds) and returns the
# functions the pages call. Everything is computed from full six-against-six predictions; an open slot is
# averaged over completions drawn from the field (see bt/model/roster.qmd for why).

to_id <- function(x) tolower(gsub("[^A-Za-z0-9]", "", x))     # Showdown ids, so pasted names match the data's

make_engine <- function(m, n_fill = 1000) {
  species <- m$species; S <- length(species); other <- match("OTHER", species)
  other0 <- if (is.na(other)) 0L else other                  # for comparisons when nothing is pooled
  sid <- to_id(species)
  coef <- m$coef; coef_dev <- m$coef_dev
  nw <- length(m$within_key); nc <- length(m$cross_key)
  rows <- list(main = seq_len(S), within = S + seq_len(nw), cross = S + nw + seq_len(nc))
  q_lo <- (1 - m$level) / 2; q_hi <- 1 - q_lo
  slot_pairs <- utils::combn(6L, 2L)
  cross_a <- rep(1:6, each = 6L); cross_b <- rep(1:6, times = 6L)

  # ---- lookups
  pair_ij <- function(key) cbind((key - 1) %/% S + 1, (key - 1) %% S + 1)
  w_ij <- pair_ij(m$within_key); c_ij <- pair_ij(m$cross_key)
  beta <- coef[rows$main]
  Theta <- matrix(0, S, S); Theta[w_ij] <- coef[rows$within]; Theta <- Theta + t(Theta)
  Delta <- matrix(0, S, S); Delta[c_ij] <- coef[rows$cross]; Delta <- Delta - t(Delta)     # [i, j]: i's team facing j
  theta_row <- matrix(0L, S, S); theta_row[rbind(w_ij, w_ij[, 2:1])] <- rep(rows$within, 2)
  delta_row <- matrix(0L, S, S); delta_row[rbind(c_ij, c_ij[, 2:1])] <- rep(rows$cross, 2)
  together_n <- m$together_n; against_n <- m$against_n
  usage <- m$usage
  fill_w <- if (m$fill == "usage") usage else rep(1, S)
  legal_pair <- together_n >= m$min_together
  if (!is.na(other)) legal_pair[other, ] <- legal_pair[, other] <- TRUE
  diag(legal_pair) <- FALSE
  r_idx <- match(m$restricted, species); max_restricted <- m$max_restricted
  field <- m$field_teams; field_w <- m$field_w / sum(m$field_w)

  # ---- reading a team
  # A Showdown export, or species names one per line or separated by commas.
  parse_team <- function(text) {
    lines <- trimws(unlist(strsplit(text %||% "", "\r?\n")))
    lines <- lines[nzchar(lines)]
    lines <- lines[!grepl("^(-|Ability:|Level:|Tera Type:|EVs:|IVs:|Shiny:|Happiness:|Gigantamax:|Dynamax Level:|Hidden Power:)", lines) &
                     !grepl(" Nature$", lines)]
    if (length(lines) && !any(grepl("@", lines))) lines <- trimws(unlist(strsplit(lines, ",")))
    lines <- sub("\\s*@.*$", "", lines)                        # item
    lines <- sub("\\s*\\((M|F)\\)\\s*$", "", lines)            # gender
    nick <- grepl("\\(([^()]+)\\)\\s*$", lines)                # Nickname (Species)
    lines[nick] <- sub("^.*\\(([^()]+)\\)\\s*$", "\\1", lines[nick])
    lines <- lines[nzchar(lines)]
    idx <- match(to_id(lines), sid)
    notes <- character(0)
    if (anyNA(idx)) {
      miss <- lines[is.na(idx)]
      near <- unlist(lapply(to_id(sub("-.*$", "", miss)), function(stem) species[nzchar(stem) & startsWith(sid, stem)]))
      notes <- paste0(paste(miss, collapse = ", "),
                      if (is.na(other)) ": not in the model." else ": not among the Pokémon with a term of their own, so scored as a generic rare Pokémon.",
                      if (length(near)) paste0(" Similar names in the model: ", paste(unique(near), collapse = ", "), "."))
      idx[is.na(idx)] <- other
    }
    list(idx = idx, names = ifelse(!is.na(idx) & idx != other0, species[idx], lines), notes = notes)
  }
  check_team <- function(t, who, full = TRUE) {
    if (anyNA(t$idx)) return(t$notes)
    known <- t$idx[t$idx != other0]
    if (anyDuplicated(known)) return(paste0(who, ": the same Pokémon is listed twice."))
    if (full && length(t$idx) != 6L) return(paste0(who, ": six Pokémon are needed, ", length(t$idx), " found."))
    if (length(t$idx) > 6L) return(paste0(who, ": more than six Pokémon found."))
    NULL
  }

  # ---- model features of rosters a (your side) against rosters b; same layout as bt_design in model.qmd
  design <- function(a, b) {
    n <- nrow(a); r6 <- rep(seq_len(n), 6L)
    main <- Matrix::sparseMatrix(i = c(r6, r6), j = c(a, b), x = rep(c(1, -1), each = 6L * n), dims = c(n, S))
    within_part <- function(x, sign) {
      i <- pmin(x[, slot_pairs[1L, ]], x[, slot_pairs[2L, ]]); j <- pmax(x[, slot_pairs[1L, ]], x[, slot_pairs[2L, ]])
      k <- match((i - 1) * S + j, m$within_key)
      keep <- !is.na(k)
      list(i = rep(seq_len(n), 15L)[keep], j = k[keep], x = rep(sign, sum(keep)))
    }
    wa <- within_part(a, 1); wb <- within_part(b, -1)
    within <- Matrix::sparseMatrix(i = c(wa$i, wb$i), j = c(wa$j, wb$j), x = c(wa$x, wb$x), dims = c(n, nw))
    ua <- a[, cross_a]; vb <- b[, cross_b]
    k <- match((pmin(ua, vb) - 1) * S + pmax(ua, vb), m$cross_key)
    keep <- !is.na(k) & ua != vb
    cross <- Matrix::sparseMatrix(i = rep(seq_len(n), 36L)[keep], j = k[keep], x = ifelse(ua < vb, 1, -1)[keep], dims = c(n, nc))
    cbind(main, within, cross)
  }
  block_parts <- function(L) {    # rows x (main, within, cross), in log-odds
    do.call(cbind, lapply(rows, function(r) as.vector(L[, r, drop = FALSE] %*% coef[r])))
  }
  rep_rows <- function(x, n) matrix(x, n, length(x), byrow = TRUE)
  # a fixed seed for the caller (the same question gets the same answer), without disturbing R's random numbers elsewhere
  keep_rng <- function(seed, env = parent.frame()) {
    old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv())
    do.call(on.exit, list(substitute(if (is.null(old)) suppressWarnings(rm(".Random.seed", envir = globalenv())) else assign(".Random.seed", old, envir = globalenv()), list(old = old)), add = TRUE), envir = env)
    set.seed(seed)
  }
  on_team <- function(x) {        # rosters x species: how many slots of the roster the species fills
    out <- matrix(0, nrow(x), S)
    for (k in seq_len(ncol(x))) { ij <- cbind(seq_len(nrow(x)), x[, k]); out[ij] <- out[ij] + 1 }
    out
  }

  # one team against a weighted set of opposing teams: win probability with its interval
  versus <- function(a, opp, w = rep(1 / nrow(opp), nrow(opp))) {
    D <- design(rep_rows(a, nrow(opp)), opp)
    eta <- as.vector(D %*% coef)
    p_draws <- as.vector(crossprod(w, plogis(eta + as.matrix(D %*% coef_dev))))
    list(p = sum(w * plogis(eta)), lo = unname(quantile(p_draws, q_lo)), hi = unname(quantile(p_draws, q_hi)),
         each = plogis(eta), parts = colSums(block_parts(D) * w))
  }

  # ---- matchup: one team sheet against another
  matchup <- function(text_a, text_b) {
    ta <- parse_team(text_a); tb <- parse_team(text_b)
    err <- c(check_team(ta, "Your team"), check_team(tb, "Opponent"))
    if (length(err)) return(list(error = paste(err, collapse = " ")))
    a <- ta$idx; b <- tb$idx
    v <- versus(a, matrix(b, 1L))
    grid <- expand.grid(i = seq_len(6L), j = seq_len(6L))
    ij <- cbind(a[grid$i], b[grid$j])
    pairings <- tibble::tibble(a = ta$names[grid$i], b = tb$names[grid$j], value = Delta[ij],
                               in_model = delta_row[ij] > 0, meetings = against_n[ij])
    pair_terms <- function(x, names, sign, who) {
      i <- x[slot_pairs[1L, ]]; j <- x[slot_pairs[2L, ]]
      tibble::tibble(label = paste0(names[slot_pairs[1L, ]], " + ", names[slot_pairs[2L, ]], who), block = "teammates",
                     contribution = sign * Theta[cbind(i, j)])
    }
    terms <- dplyr::bind_rows(
      pair_terms(a, ta$names, 1, ""), pair_terms(b, tb$names, -1, "  (theirs)"),
      dplyr::transmute(pairings, label = paste0(a, " against ", b), block = "matchups", contribution = value))
    list(p = v$p, lo = v$lo, hi = v$hi, team_a = ta$names, team_b = tb$names, notes = c(ta$notes, tb$notes),
         blocks = tibble::tibble(block = c("strength", "teammates", "matchups"), contribution = unname(v$parts)),
         pairings = pairings, terms = terms,
         ratings = tibble::tibble(pokemon = c(ta$names, tb$names), side = rep(c("A", "B"), each = 6L), rating = beta[c(a, b)]))
  }

  # ---- my team against the most played teams
  threats <- function(text_a) {
    ta <- parse_team(text_a)
    err <- check_team(ta, "Your team")
    if (length(err)) return(list(error = err))
    v <- versus(ta$idx, field, field_w)
    on <- on_team(field) > 0
    share <- as.vector(crossprod(on, field_w))
    by_pokemon <- tibble::tibble(pokemon = ifelse(species == "OTHER", "(any rare Pokémon)", species), share = share, p = as.vector(crossprod(on, field_w * v$each)) / share) |>
      dplyr::filter(share >= 0.03)
    list(overall = v$p, lo = v$lo, hi = v$hi, notes = ta$notes, by_pokemon = by_pokemon,
         teams = dplyr::mutate(m$field_table, p = v$each))
  }

  candidates <- function(known) {
    ok <- species != "OTHER" & !seq_len(S) %in% known
    for (i in known) ok <- ok & legal_pair[i, ]
    if (sum(known %in% r_idx) >= max_restricted) ok[r_idx] <- FALSE
    which(ok)
  }
  support <- function(n, cand, others) {
    others <- setdiff(others, other)
    if (!length(others)) return(rep(NA_integer_, length(cand)))
    apply(n[cand, others, drop = FALSE], 1, min)
  }

  # ---- one change at a time: every legal replacement for every slot, against the field
  improve <- function(text_a) {
    ta <- parse_team(text_a)
    err <- check_team(ta, "Your team")
    if (length(err)) return(list(error = err))
    a <- ta$idx; K <- nrow(field)
    current <- versus(a, field, field_w)
    worst <- order(current$each); worst <- worst[cumsum(field_w[worst]) <= 0.1 | seq_along(worst) == 1L]   # worst tenth of the field
    variants <- purrr::map_dfr(seq_len(6L), function(i) {
      cand <- c(a[i], candidates(a[-i]))          # row 1 is the current member
      C <- length(cand)
      own <- cbind(rep_rows(a[-i], C), cand, deparse.level = 0)
      D <- design(own[rep(seq_len(C), times = K), , drop = FALSE], field[rep(seq_len(K), each = C), , drop = FALSE])
      P <- matrix(plogis(as.vector(D %*% coef)), C, K)
      agg <- Matrix::sparseMatrix(i = rep(seq_len(C), K), j = seq_len(C * K), x = rep(field_w, each = C))
      dev <- as.matrix((agg %*% D) %*% coef_dev)                              # log-odds draws, averaged over the field
      lo <- as.vector(agg %*% (D %*% coef))
      draws <- (lo - lo[1]) + sweep(dev, 2, dev[1, ])
      tibble::tibble(kind = "swap", out = ta$names[i], `in` = species[cand],
                     gain = as.vector(P %*% field_w) - sum(P[1, ] * field_w),
                     worst_gain = as.vector((P[, worst, drop = FALSE] - rep_rows(P[1, worst], C)) %*% field_w[worst]) / sum(field_w[worst]),
                     prob_better = rowMeans(draws > 0),
                     seen_with_team = support(together_n, cand, a[-i]))[-1, ]
    })
    list(current = list(p = current$p, lo = current$lo, hi = current$hi), field = K, notes = ta$notes,
         variants = dplyr::arrange(variants, dplyr::desc(gain)))
  }

  # ---- open slots: completions drawn from the field
  # M random orders of the species (without replacement, proportional to fill_w); a roster takes the first
  # species in the order that may legally join it, so every candidate is completed with the same draws.
  fill_orders <- function(M) {
    key <- matrix(log(fill_w), M, S, byrow = TRUE) - log(-log(matrix(runif(M * S), M, S)))
    t(apply(-key, 1, order))
  }
  complete_rosters <- function(known, cand = NULL, orders) {       # candidates x completions x 6 species indices
    C <- max(1L, length(cand)); M <- nrow(orders)
    fixed <- cbind(matrix(known, C, length(known), byrow = TRUE), cand, deparse.level = 0)
    k0 <- ncol(fixed); need <- 6L - k0
    out <- array(0L, c(C, M, 6L))
    out[, , seq_len(k0)] <- fixed[, rep(seq_len(k0), each = M)]
    if (need == 0L) return(out)
    ok0 <- matrix(TRUE, C, S)
    for (j in seq_len(k0)) ok0 <- ok0 & legal_pair[fixed[, j], , drop = FALSE]
    n_res0 <- rowSums(matrix(fixed %in% r_idx, C))
    ok0[n_res0 >= max_restricted, r_idx] <- FALSE
    rws <- seq_len(C)
    for (k in seq_len(M)) {
      ord <- orders[k, ]
      ok <- ok0[, ord, drop = FALSE]; n_res <- n_res0
      for (t in seq_len(need)) {
        first <- max.col(ok * 1, ties.method = "first")
        pick <- ifelse(ok[cbind(rws, first)], ord[first], other)     # nothing legal left: the pooled OTHER
        out[, k, k0 + t] <- pick
        ok <- ok & legal_pair[replace(pick, is.na(pick), 1L), ord, drop = FALSE]
        n_res <- n_res + pick %in% r_idx
        ok[n_res >= max_restricted, ord %in% r_idx] <- FALSE
      }
    }
    out
  }
  # M opposing rosters: real sheets from the field, or the known opposing members with their open slots filled
  opposing_rosters <- function(opp, M) {
    if (!length(opp)) return(m$sheets[sample.int(nrow(m$sheets), M, replace = TRUE, prob = m$sheet_n), , drop = FALSE])
    matrix(complete_rosters(opp, NULL, fill_orders(M)), M, 6L)
  }

  # ---- the next pick for a team with open slots, against the field or a (full or partial) opposing team
  # score: log-odds gained over a typical pick (the usage-weighted average candidate) for the finished team.
  picks <- function(text_a, text_b = "", top_k = 5, seed = 1) {
    ta <- parse_team(text_a); tb <- parse_team(text_b)
    err <- c(check_team(ta, "Your team", full = FALSE), check_team(tb, "Opponent", full = FALSE))
    if (length(ta$idx) >= 6L) err <- c(err, "Your team is full: see 'One change at a time' on the My team page.")
    if (length(err)) return(list(error = paste(err, collapse = " ")))
    known <- ta$idx; opp <- tb$idx
    keep_rng(seed)
    cand <- candidates(known); C <- length(cand)
    if (C == 0L) return(list(picks = tibble::tibble(), team = ta$names, opponent = tb$names, notes = c(ta$notes, tb$notes), top_k = top_k))
    own <- complete_rosters(known, cand, fill_orders(n_fill))
    rivals <- opposing_rosters(opp, n_fill)
    # the finished games, a block of completions at a time: L is each candidate's average feature row
    L <- 0; win_prob <- 0; n_ok <- 0
    for (ch in split(seq_len(n_fill), ceiling(seq_len(n_fill) * C / 40000))) {
      a <- matrix(own[, ch, , drop = FALSE], C * length(ch), 6L)
      b <- rivals[rep(ch, each = C), , drop = FALSE]
      ok <- !is.na(rowSums(a)) & !is.na(rowSums(b))        # a roster that could not be filled (only without a pooled OTHER)
      a[!ok, ] <- 1L; b[!ok, ] <- 1L
      D <- design(a, b)
      agg <- Matrix::sparseMatrix(i = rep(seq_len(C), length(ch))[ok], j = which(ok), x = 1, dims = c(C, nrow(D)))
      L <- L + agg %*% D
      win_prob <- win_prob + as.vector(agg %*% plogis(as.vector(D %*% coef)))
      n_ok <- n_ok + Matrix::rowSums(agg)
    }
    L <- Matrix::Diagonal(x = 1 / n_ok) %*% L; win_prob <- win_prob / n_ok
    w <- usage[cand] / sum(usage[cand])
    centre <- function(x) sweep(x, 2, colSums(x * w))
    est <- centre(cbind(total = as.vector(L %*% coef), block_parts(L)))
    draws <- est[, "total"] + centre(as.matrix(L %*% coef_dev))
    tab <- tibble::tibble(species = species[cand], score = est[, "total"],
                          lower = apply(draws, 1, quantile, q_lo), upper = apply(draws, 1, quantile, q_hi),
                          prob_top = rowMeans(apply(-draws, 2, rank) <= top_k),
                          strength = est[, "main"], synergy = est[, "within"], matchup = est[, "cross"],
                          win_prob = win_prob,
                          usage = usage[cand], seen_with_team = support(together_n, cand, known),
                          seen_against = support(against_n, cand, opp))
    list(picks = dplyr::arrange(tab, dplyr::desc(score)), team = ta$names, opponent = tb$names, notes = c(ta$notes, tb$notes), top_k = top_k)
  }

  # ---- complete teams by beam search on the expected log-odds, then rated like any other team
  # The best of many noisy candidates is overrated on average: read the intervals, not just the order.
  build <- function(text_a, text_b = "", n = 10, beam = 300, seed = 1) {
    ta <- parse_team(text_a); tb <- parse_team(text_b)
    err <- c(check_team(ta, "Your team", full = FALSE), check_team(tb, "Opponent", full = FALSE))
    if (length(ta$idx) >= 6L) err <- c(err, "Your team is already full.")
    if (length(err)) return(list(error = paste(err, collapse = " ")))
    known <- ta$idx; opp <- tb$idx
    keep_rng(seed)
    if (length(opp)) {       # the opposing team itself, or 200 completions of it
      rivals <- opposing_rosters(opp, if (length(opp) == 6L) 1L else 200L); rivals_w <- rep(1 / nrow(rivals), nrow(rivals))
    } else { rivals <- field; rivals_w <- field_w }
    facing <- as.vector(crossprod(on_team(rivals), rivals_w))            # how often each species is on the other side
    v <- beta + as.vector(Delta %*% facing)
    states <- matrix(known, 1L)
    J <- sum(v[known]) + sum(Theta[known, known]) / 2
    last <- 0L
    for (slot in seq_len(6L - length(known))) {
      nb <- nrow(states)
      score <- J + matrix(v, nb, S, byrow = TRUE)
      ok <- matrix(species != "OTHER", nb, S, byrow = TRUE) & col(score) > last      # each set is visited once
      for (j in seq_len(ncol(states))) {
        score <- score + Theta[states[, j], , drop = FALSE]
        ok <- ok & legal_pair[states[, j], , drop = FALSE]
      }
      ok[rowSums(matrix(states %in% r_idx, nb)) >= max_restricted, r_idx] <- FALSE
      if (!any(ok)) return(list(error = "No legal way to fill the team from the Pokémon in the model."))
      score[!ok] <- -Inf
      keep <- order(score, decreasing = TRUE)[seq_len(min(beam, sum(ok)))]
      s <- (keep - 1L) %% nb + 1L; pick <- (keep - 1L) %/% nb + 1L
      states <- cbind(states[s, , drop = FALSE], pick, deparse.level = 0)
      J <- score[keep]; last <- pick
    }
    states <- states[seq_len(min(n, nrow(states))), , drop = FALSE]
    teams <- purrr::map_dfr(seq_len(nrow(states)), function(r) {
      t <- states[r, ]
      r_v <- versus(t, rivals, rivals_w)
      prs <- cbind(t[slot_pairs[1L, ]], t[slot_pairs[2L, ]])
      tibble::tibble(team = paste(ifelse(t == other0, "(rare)", species[t]), collapse = ", "),
                     added = paste(species[t[-seq_along(known)]], collapse = ", "),
                     p = r_v$p, lo = r_v$lo, hi = r_v$hi, strength = r_v$parts[["main"]], synergy = r_v$parts[["within"]],
                     matchup = r_v$parts[["cross"]], least_seen_pair = min(together_n[prs]),
                     paste = paste(species[t], collapse = "\n"))
    })
    list(teams = dplyr::arrange(teams, dplyr::desc(p)), notes = c(ta$notes, tb$notes), opponent = tb$names,
         against = if (length(opp)) "the opponent" else "the field")
  }

  list(species = species, regulation = m$regulation, matchup = matchup, threats = threats, improve = improve,
       picks = picks, build = build, parse_team = parse_team, versus = versus, n_field = nrow(field),
       beta = beta, Theta = Theta, Delta = Delta, theta_row = theta_row, delta_row = delta_row,
       candidates = candidates, complete_rosters = complete_rosters, fill_orders = fill_orders)       # for bt/app/checks
}

`%||%` <- function(a, b) if (is.null(a)) b else a
