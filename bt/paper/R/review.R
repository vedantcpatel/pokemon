# Text for the follow-up analyses of scripts/review_checks.R, run on the real games.
# Each function returns a finished sentence when data/paper/review/ holds that script's output, and a red
# placeholder (class .gap) naming the missing file when it does not, so that the manuscript renders either way.

rv_dir <- "data/paper/review"
if (!exists("and_list")) and_list <- function(x) if (length(x) < 3) paste(x, collapse = " and ") else
  paste0(paste(head(x, -1), collapse = ", "), " and ", tail(x, 1))
rv <- function(f) { p <- file.path(rv_dir, paste0(f, ".csv")); if (file.exists(p)) read.csv(p, check.names = FALSE) else NULL }
rv_gap <- function(what, file) sprintf("[REVIEW: %s, from `%s.csv` of `scripts/review_checks.R`]{.gap}", what, file)
f_num <- function(x, d = 3) { s <- formatC(x, format = "f", digits = d); ifelse(x < 0, paste0("$", s, "$"), s) }
f_big <- function(x) formatC(x, format = "d", big.mark = ",")
f_pct <- function(x, d = 1) paste0(formatC(100 * x, format = "f", digits = d), "%")
f_share <- function(x) ifelse(x == 0, "none", ifelse(x < 0.001, "fewer than 0.1%", f_pct(x)))
f_word <- function(k) ifelse(k %in% 0:10, c("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")[k + 1], f_big(k))

# the full model's test advantage over the Firth strengths-only model (paper_outputs.R --test)
adv_strengths <- function() { d <- read.csv("data/paper/test_log_loss_differences.csv"); d$full_model_lower_log_loss_by[d$compared_with == "strengths_only"] }

# Follow-up checks (scripts/followup_checks.R): the same conventions, in data/paper/followup
fu_dir <- "data/paper/followup"
fu <- function(f) { p <- file.path(fu_dir, paste0(f, ".csv")); if (file.exists(p)) read.csv(p, check.names = FALSE) else NULL }
fu_gap <- function(what, file) sprintf("[REVIEW: %s, from `%s.csv` of `scripts/followup_checks.R`]{.gap}", what, file)
cap1 <- function(x) paste0(toupper(substr(x, 1, 1)), substring(x, 2))
f_ci <- function(lo, hi, d = 4) paste(f_num(lo, d), "to", f_num(hi, d))
# the two sets of games set aside in exclusion_refit_official.csv
fu_set1 <- "names the rules do not allow, names that are not species, two forms of one species, kept rule clauses"
fu_set2 <- "the same, and regional forms the rules do not name"
fu_excl <- function(x, set) if ("set_aside" %in% names(x)) x[x$set_aside == set, ] else if (set == fu_set1) x else x[0, ]

# @sec-data, filtering: species names checked against the official Regulation F rules (scripts/regulation_f_eligibility.R)
rv_elig <- function() { p <- "data/paper/regulation_f_eligibility.csv"; if (file.exists(p)) read.csv(p, check.names = FALSE) else NULL }
rv_elig_text <- function() {
  e <- rv_elig()
  if (is.null(e)) return("[REVIEW: the eligibility check, from `data/paper/regulation_f_eligibility.csv` of `scripts/regulation_f_eligibility.R`]{.gap}")
  ne <- e[e$status == "not eligible", ]; ns <- e[e$status == "not a species name", ]
  stopifnot(all(c(ne$training_slots, ns$training_slots) < 100))      # so all of them fall into the pooled entry
  # the special (restricted legendary and mythical) Pokémon that The Pokémon Company lists for Regulation J (@pokemon2025)
  special <- c("mewtwo", "mew", "lugia", "ho-oh", "kyogre", "groudon", "rayquaza", "jirachi", "deoxys", "dialga", "palkia", "giratina",
               "phione", "manaphy", "darkrai", "shaymin", "arceus", "reshiram", "zekrom", "kyurem", "keldeo", "meloetta", "diancie", "hoopa",
               "volcanion", "cosmog", "cosmoem", "solgaleo", "lunala", "necrozma", "magearna", "zacian", "zamazenta", "eternatus", "zarude",
               "calyrex", "koraidon", "miraidon", "terapagos", "pecharunt")
  sp <- ne[ne$base %in% special, ]
  sprintf("We checked every name in the logs' species column against these rules (Supplementary Section S5). The logs contain %s species that the rules do not allow, each on at most %s training, %s validation and %s test sheets: %s of them, including %s, are on the list of restricted legendary and mythical Pokémon that The Pokémon Company gives for Regulation J [@pokemon2025], and the rest, such as %s, are in none of the three Pokédexes and not among the listed others. A further %s names are not species names at all; they look like nicknames typed in place of a species. The rules name forms only on the list of others. The official handbook of the 2026 season, like the 2024 revision of the rules, says that \"any regional Pokémon form that meets the above criteria and regulations may be used\" [@vgchandbook2026, sec. 2.4; @playrules2024, sec. 1.4], so we count forms of species in the three Pokédexes that the list does not name, such as Alolan Ninetales and Bloodmoon Ursaluna (a form, though not a regional one), as allowed; both were on teams at the Europe International Championships of February 2026, an official Regulation F event [@victoryroad2026euic; @limitless2026], and Supplementary Section S5 gives a refit without the games that list such a form. The disallowed species and the nicknames are all on fewer than 100 training sheets, so they fall into the pooled entry described below.",
          f_big(nrow(ne)), f_word(max(ne$training_slots)), f_word(max(ne$pooled_valid)), f_word(max(ne$pooled_test)), f_word(nrow(sp)),
          and_list(head(sp$species[order(-sp$training_slots)], 3)),
          and_list(head(ne$species[!ne$base %in% special][order(-ne$training_slots[!ne$base %in% special])], 2)), f_word(nrow(ns)))
}

# Supplementary Section S5: regional forms of Pokédex species that the rules do not name, counted as eligible
form_label <- function(x) {
  adj <- c(Alola = "Alolan", Galar = "Galarian", Hisui = "Hisuian", Bloodmoon = "Bloodmoon")
  m <- regmatches(x, regexec("^(.*)-(Alola|Galar|Hisui|Bloodmoon)$", x))
  vapply(m, function(v) if (length(v) == 3) paste(adj[[v[3]]], v[2]) else NA_character_, character(1))
}
elig_forms_text <- function() {
  e <- rv_elig()
  if (is.null(e)) return("[REVIEW: the forms that the rules do not name, from `data/paper/regulation_f_eligibility.csv`]{.gap}")
  f <- e[e$form_not_named %in% TRUE, ]; f <- f[order(-f$training_slots), ]
  big <- f[f$training_slots >= 1000, ]; small <- f[f$training_slots < 1000, ]
  nonreg <- form_label(f$species)[!grepl("-(Alola|Galar|Hisui)$", f$species)]
  first <- sprintf("The rules name forms only on the list of others and do not say which forms a Pokédex entry covers. The official rules for Play! Pokémon events say that \"any regional Pokémon form that meets the above criteria and regulations may be used\", both in their revision of 31 August 2024 [@playrules2024, sec. 1.4] and in the handbook of the 2026 season, which gives the same Pokédex ranges for Regulation F [@vgchandbook2026, secs. 2.2.1 and 2.4], so we count as allowed the %s forms in the logs whose species is in one of the three Pokédexes but which the list of others does not name%s. %s; the other %s, such as %s, are on %s training sheets together.",
                   f_word(nrow(f)),
                   if (length(nonreg)) sprintf("; all but %s are regional forms", and_list(nonreg)) else "",
                   cap1(and_list(sprintf("%s is on %s training sheets", form_label(big$species), f_big(big$training_slots)))),
                   f_word(nrow(small)), and_list(head(form_label(small$species), 2)), f_big(sum(small$training_slots)))
  if (identical(sort(form_label(big$species)), c("Alolan Ninetales", "Bloodmoon Ursaluna")))
    first <- paste(first, sprintf("%s were both on teams in the Masters division of the Europe International Championships in London on 13 to 15 February 2026, an official Regulation F event with open team lists [@victoryroad2026euic; @limitless2026], which supports counting them as allowed; it does not settle the other forms.", and_list(form_label(big$species))))
  x <- fu("exclusion_refit_official")
  caveat <- "This reading is not certain, because the list of others does name some regional forms of species that are in the three Pokédexes, such as Alolan Raichu and Hisuian Typhlosion."
  if (is.null(x) || !nrow(fu_excl(x, fu_set2))) return(paste(first, caveat, fu_gap("the refit without the games that list such a form", "exclusion_refit_official")))
  a <- fu_excl(x, fu_set1); b <- fu_excl(x, fu_set2)
  base <- a[a$fit == "paper's refit" & a$test_games == "all", ]
  ra <- a[a$fit != "paper's refit" & a$test_games == "all", ]; rb <- b[b$fit != "paper's refit" & b$test_games == "all", ]
  pb <- b[b$fit == "paper's refit" & b$test_games != "all", ]; qb <- b[b$fit != "paper's refit" & b$test_games != "all", ]
  n_tv <- sum(fu("games_by_period")$games[fu("games_by_period")$split %in% c("training", "validation")])
  paste(first, caveat,
        sprintf("As a stress test, we also set aside the games that list one of these forms, a large group that includes forms used at official events, not an equally plausible reading of the rules. Refitting the evaluated model without them too (set B: %s of the %s training and validation games, against %s in set A, which keeps the forms) changed its test log-loss from %s to %s, against %s for set A. On the %s test games not in set B it was %s, against %s for the paper's fit (@tbl-s-exclusion), so the loss of accuracy falls mostly on the %s test games in set B, which are the %s of set A and %s others that each list such a form, a form without training games in the refit; on the games in set B the log-loss rose by %s.",
                f_big(rb$games_set_aside_in_fit), f_big(n_tv), f_big(ra$games_set_aside_in_fit),
                f_num(base$log_loss, 4), f_num(rb$log_loss, 4), f_num(ra$log_loss, 4),
                f_big(qb$games), f_num(qb$log_loss, 4), f_num(pb$log_loss, 4), f_big(rb$games - qb$games),
                f_big(ra$test_games_set_aside), f_big(rb$test_games_set_aside - ra$test_games_set_aside),
                f_num((rb$games * (rb$log_loss - base$log_loss) - qb$games * (qb$log_loss - pb$log_loss)) / (rb$games - qb$games), 4)))
}

# @sec-data, filtering: sheets with such names, two forms of one species, pooled members, and the refit without them
rv_sheet_text <- function() {
  s <- fu("sheet_checks_official"); x <- fu("exclusion_refit_official")
  if (is.null(s) || is.null(x)) return(fu_gap("counts of sheets with a species the official rules do not allow, a name that is not a species, two forms of one species or two pooled members, and the refit without them", "sheet_checks_official"))
  x <- fu_excl(x, fu_set1)
  base <- x[x$fit == "paper's refit" & x$test_games == "all", ]; ex <- x[x$fit != "paper's refit" & x$test_games == "all", ]
  two <- sum(s$with_two_forms_of_one_species)
  change <- if (f_num(base$log_loss, 5) == f_num(ex$log_loss, 5)) sprintf("left its test log-loss at %s to five decimals", f_num(ex$log_loss, 5)) else
    sprintf("changed its test log-loss from %s to %s", f_num(base$log_loss, 5), f_num(ex$log_loss, 5))
  sprintf("of the %s sheets of the modeled games, %s list a species that the rules do not allow, %s a name that is not a species name and %s two or more pooled species%s. Two pooled members need not break a rule, because two different rare species that are both allowed share the pooled entry, so those sheets stay in. Refitting the evaluated model without the %s training and validation games that hold a sheet with a species the rules do not allow, a name that is not a species name or two forms of one species, or that list one of the 13 rule clauses kept below (set A), %s (Supplementary Section S5).",
          f_big(sum(s$sheets)), f_big(sum(s$with_an_ineligible_species)), f_big(sum(s$with_a_name_that_is_not_a_species)),
          f_big(sum(s$with_two_or_more_pooled)),
          if (two == 0) "; no sheet lists two forms of one species" else sprintf(", and %s list two forms of one species", f_word(two)),
          f_big(ex$games_set_aside_in_fit), change)
}

# @sec-data, split: test games played after Regulation F stopped being the official VGC ruleset
rv_period_text <- function() {
  p <- fu("games_by_period"); t <- fu("test_by_period")
  if (is.null(p) || is.null(t)) return(fu_gap("the number of test games played after 31 March 2026 and the test comparison before and after that date", "test_by_period"))
  pt <- p[p$split == "test", ]; a <- t[grepl("by 31 March", t$period), ]; b <- t[grepl("from 1 April", t$period), ]
  ok <- function(r) nrow(r) && !is.na(r$full_lower_log_loss_by)
  adv <- function(r) sprintf("%s (90%% interval from resampling whole sets, %s)", f_num(r$full_lower_log_loss_by, 4), f_ci(r$lower, r$upper))
  if (pt$played_after_31_march_2026 == 0) return("None of the test games were played after 31 March 2026.")
  gm <- fu("games_by_month"); gm <- if (is.null(gm)) NULL else gm[gm$split == "test", ]
  march <- !is.null(gm) && sum(gm$games[gm$month == "2026-03"]) == pt$games - pt$played_after_31_march_2026
  f <- tg_format_period()
  fmt <- if (is.null(f)) "" else {
    s1 <- function(p) { x <- f[grepl(p, f$period), ]; sum(x$games[x$format == "best-of-one"]) / sum(x$games) }
    sprintf(". The later games were also mostly best-of-one games, %s against %s before, so the comparison is not a pure effect of the calendar (Supplementary Section S5)",
            f_pct(s1("from 1 April"), 0), f_pct(s1("by 31 March"), 0)) }
  paste(sprintf("Of the test games, %s (%s) were played after 31 March 2026, by the battle's recorded start time. The split orders games by upload time instead%s.",
                f_big(pt$played_after_31_march_2026), f_pct(pt$share_after),
                if (march) "; by start time, the other test games were all played in March 2026" else ""),
        if (ok(a) && ok(b)) sprintf("The full model's log-loss was lower than that of the Firth strengths-only model of @sec-app-prediction by %s in the test games played up to that date and by %s in those played after it%s.", adv(a), adv(b), fmt) else "",
        if (!is.null(gm) && (nov <- sum(fu("games_by_month")$games[fu("games_by_month")$split == "training" & fu("games_by_month")$month < "2025-12"])) > 0)
          sprintf("At the other end, %s of the training games (%s) were played in November 2025, before the official period began.",
                  f_big(nov), f_pct(nov / p$games[p$split == "training"])) else "")
}

# @sec-data, split: sets that cross a boundary
rv_split_text <- function() {
  b <- rv("series_by_split"); p <- rv("sets_by_parts")
  if (is.null(b) || is.null(p)) return(rv_gap("the number of best-of-three sets with games on both sides of a boundary", "sets_by_parts"))
  cross <- p[grepl("\\+", p$parts), ]
  n_cross <- sum(cross$sets)
  sprintf("%s of the %s sets with a set identifier %s games on both sides of a boundary (%s games), and %s of the %s games have no set identifier.",
          f_word(n_cross), f_big(sum(p$sets)), if (n_cross == 1) "has" else "have", f_big(sum(cross$games)),
          f_big(sum(b$games) - sum(b$games_with_set_id)), f_big(sum(b$games)))
}

# @sec-model-ident: the model with only the strengths' sum constrained (--constraints)
rv_free_text <- function() {
  f <- rv("free_vs_constrained"); e <- rv("free_vs_constrained_examples")
  if (is.null(f) || is.null(e)) return(rv_gap("validation log-loss and example picks of the model with only the strengths' sum constrained (run with --constraints)", "free_vs_constrained"))
  con <- f[grepl("paper", f$model), ]; fr <- f[!grepl("paper", f$model), ]
  same_pen <- isTRUE(all.equal(c(fr$penalty_strengths, fr$penalty_teammates, fr$penalty_matchups), c(con$penalty_strengths, con$penalty_teammates, con$penalty_matchups)))
  d <- -fr$worse_than_full_model_by                                   # how much lower the free model's test log-loss is
  te <- e[e$example == "teammates against the field", ]; cp <- e[e$example == "counter-picks against the common sheet", ]
  top <- function(r) if (isTRUE(r$value_same_top)) sprintf("the same best candidate, %s,", r$top_constrained) else sprintf("%s first rather than our %s", r$top_free, r$top_constrained)
  paste(
    sprintf("We also fitted the thresholded model with only the strengths' sum constrained, tuning its penalties again over the same grid; the validation games selected %s, and the largest row sums of its teammate and of its matchup terms were %s and %s, against zero with the constraints.",
            if (same_pen) "the same penalties" else "other penalties",
            f_num(fr$max_abs_teammate_row_sum_training_fit, 2), f_num(fr$max_abs_matchup_row_sum_training_fit, 2)),
    sprintf("Its validation log-loss was %s, against %s with the constraints, and its test log-loss %s, against %s: %s by %s (90%% interval from resampling whole sets, %s), %s.",
            f_num(fr$valid_log_loss, 5), f_num(con$valid_log_loss, 5), f_num(fr$log_loss, 5), f_num(con$log_loss, 5),
            if (d > 0) "lower" else "higher", f_num(abs(d), 5), f_ci(min(-fr$upper, -fr$lower), max(-fr$upper, -fr$lower), 5),
            if (d > 0) sprintf("so the constraints cost a little accuracy, about %s%% of the full model's advantage over the Firth strengths-only model in @sec-app-prediction", formatC(round(100 * d / adv_strengths()), format = "d")) else "so the constraints cost no accuracy"),
    sprintf("In the two pick examples of @sec-app-examples, fitted on the training games, its pick values had rank correlations of %s with ours in the teammate and counter-pick examples, and %s of the five best candidates in common; it gave %s in the counter-pick example and put %s in the teammate example.",
            and_list(f_num(c(te$value_rank_correlation, cp$value_rank_correlation), 2)), and_list(f_word(c(te$value_top5_in_common, cp$value_top5_in_common))),
            top(cp), if (isTRUE(te$value_same_top)) sprintf("the same best candidate, %s, first", te$top_constrained) else sprintf("%s first rather than our %s", te$top_free, te$top_constrained)))
}

# @sec-app-prediction: test differences with whole series resampled
rv_series_diff_text <- function() {
  d <- rv("test_differences_by_series")
  if (is.null(d)) return(rv_gap("standard errors of the log-loss differences with whole series resampled", "test_differences_by_series"))
  so <- d[d$compared_with == "strengths_only", ]; bs <- d[d$compared_with == "bag_of_species", ]
  rel <- c(so$se_series / so$se_game, bs$se_series / bs$se_game)
  sprintf("Treating each best-of-three set as one unit, and each game without a set identifier as its own, the standard errors of these two differences were %s and %s, %s the %s and %s that treat games as independent, and the 90%% bootstrap intervals from resampling whole sets were %s to %s and %s to %s.",
          f_num(so$se_series, 5), f_num(bs$se_series, 5),
          if (all(rel < 1)) "slightly smaller than" else if (all(rel < 1.1)) "close to" else "larger than",
          f_num(so$se_game, 5), f_num(bs$se_game, 5), f_num(so$lower, 4), f_num(so$upper, 4), f_num(bs$lower, 4), f_num(bs$upper, 4))
}

# @sec-app-prediction: subsets of the test games
rv_subset_text <- function() {
  s <- rv("test_subsets")
  if (is.null(s)) return(rv_gap("test log-loss differences by format, forfeit and game of set", "test_subsets"))
  r <- function(lab) s[s$subset == lab, ]
  part <- function(lab, name) { x <- r(lab)
    if (!nrow(x) || is.na(x$full_lower_log_loss_by)) sprintf("%s (%s games, too few to compare)", name, f_big(if (nrow(x)) x$games else 0))
    else sprintf("%s (%s games, %s)", name, f_big(x$games), f_num(x$full_lower_log_loss_by, 4)) }
  excl <- all(s$lower[!is.na(s$lower)] > 0)
  sprintf(paste(if (rv_subset_all_positive()) paste0("The full model's advantage over the Firth strengths-only model held in every subset of Supplementary Table S7", if (excl) ", with every 90%% interval from resampling whole sets above zero" else "", ", among them")
                else "The full model's advantage over the Firth strengths-only model varied across subsets:",
                "%s, %s, %s, %s, %s, and the earlier and later halves of the test games by upload time (%s; %s), with the advantage in log-loss in parentheses."),
          part("best-of-one", "best-of-one games"), part("best-of-three", "best-of-three games"),
          part("first game of a set", "first games of a set"), part("not a forfeit", "games not ended by a forfeit"),
          part("neither player seen before", "games between players not seen before the test period"),
          sub("^ \\((.*)\\)$", "\\1", part("first half of test period", "")), sub("^ \\((.*)\\)$", "\\1", part("second half of test period", "")))
}
rv_subset_all_positive <- function() { s <- rv("test_subsets"); is.null(s) || all(s$full_lower_log_loss_by > 0, na.rm = TRUE) }

# @sec-blocks: slopes with whole series resampled, correlations of the parts, separately tuned models
rv_slope_text <- function() {
  b <- rv("test_block_slopes_by_series"); c <- rv("block_correlations")
  if (is.null(b) || is.null(c)) return(rv_gap("block-slope intervals with whole series resampled and the correlations of the three parts", "test_block_slopes_by_series"))
  g <- function(t) b[b$term == t, ]; ci <- function(t) sprintf("%s to %s", f_num(g(t)$lower_series, 2), f_num(g(t)$upper_series, 2))
  ct <- c[grepl("^test", c$games), ]
  sprintf("With whole sets resampled, the 90%% intervals were %s for the strengths, %s for the teammate terms and %s for the matchup terms. On the test games the three parts had correlations of %s (strength and teammate parts), %s (strength and matchup) and %s (teammate and matchup).",
          ci("species strength"), ci("teammate synergy"), ci("matchups"),
          f_num(ct$strength_teammate, 2), f_num(ct$strength_matchup, 2), f_num(ct$teammate_matchup, 2))
}
rv_nested_text <- function() {
  n <- rv("nested_test")
  if (is.null(n)) return(rv_gap("test log-loss of the separately tuned ridge models with fewer blocks", "nested_test"))
  r <- function(lab) n[n$model == lab, ]
  part <- function(lab, name) trimws(sprintf("%s %s (%s; 90%% interval from resampling whole sets, %s to %s)", name, f_num(r(lab)$log_loss, 4),
                                     f_num(r(lab)$worse_than_full_model_by, 4), f_num(r(lab)$lower, 4), f_num(r(lab)$upper, 4)))
  full <- n[grepl("paper", n$model), ]
  so <- r("strengths only"); tm <- r("strengths + teammate terms"); mt <- r("strengths + matchup terms")
  paste(
    sprintf("As a follow-up, we also fitted ridge models with fewer blocks, each with its penalties tuned on the validation games over the same grids and refitted on the training and validation games in the same way, so that the strengths could adapt to the blocks left out. Their test log-loss, with its excess over the full model's %s in parentheses, was %s for the ridge strengths-only model, %s with teammate terms added and %s with matchup terms added.",
            f_num(full$log_loss, 4), part("strengths only", ""),
            part("strengths + teammate terms", ""), part("strengths + matchup terms", "")),
    sprintf("The ridge strengths-only model thus predicts better than the Firth strengths-only model of @tbl-prediction, which has no ridge penalty, and the full model's advantage over it, %s, is about %s%% of the full model's advantage over the Firth model, %s. Teammate terms added to the strengths recover %s of that %s, and matchup terms %s; each of the three intervals excludes zero, so the full model improves on each model with fewer blocks.",
            f_num(so$worse_than_full_model_by, 4), formatC(round(100 * so$worse_than_full_model_by / adv_strengths()), format = "d"), f_num(adv_strengths(), 4),
            f_num(so$worse_than_full_model_by - tm$worse_than_full_model_by, 4), f_num(so$worse_than_full_model_by, 4),
            f_num(so$worse_than_full_model_by - mt$worse_than_full_model_by, 4)))
}

# @sec-app-examples: Monte Carlo error of the top-two difference
rv_mc_text <- function() {
  m <- rv("examples_mc_and_scale")
  if (is.null(m)) return(rv_gap("Monte Carlo standard errors of the top-two differences in the examples", "examples_mc_and_scale"))
  r <- m[m$example == "teammates against the field", ]; q <- m[m$example == "counter-picks against the common sheet", ]
  pooled <- c(r$open_slots_filled_by_pooled_entry, q$open_slots_filled_by_pooled_entry)
  paste0(sprintf("The Monte Carlo standard error of the difference between the first and second candidates, from the 1,000 shared completions, was %s against the field and %s against the sheet, %s the differences themselves, %s and %s.",
          f_num(r$mc_se_of_difference, 4), f_num(q$mc_se_of_difference, 4),
          { k <- max(c(r$mc_se_of_difference, q$mc_se_of_difference) / abs(c(r$value_difference, q$value_difference)))
            if (k < 1/4) "less than a quarter of" else if (k < 1/2) "less than half of" else "to be set beside" },
          f_num(r$value_difference), f_num(q$value_difference)),
         if (all(!is.na(pooled))) paste(if (isTRUE(all.equal(pooled[1], pooled[2]))) sprintf(" The pooled entry filled %s of the open slots of these completions.", f_pct(pooled[1], 2))
                                    else sprintf(" The pooled entry filled %s and %s of the open slots of these completions.", f_pct(pooled[1], 2), f_pct(pooled[2], 2)),
                                    "A pooled member has no National Pokédex number, so such a completion is a roster that the model allows, not a named legal team.", th_pool_text()) else "")
}

# @sec-discussion: recurrence of players and sheets
rv_recurrence_text <- function() {
  r <- rv("recurrence")
  if (is.null(r)) return(rv_gap("shares of test games whose players or sheets were seen before", "recurrence"))
  t <- r[grepl("^test", r$games), ]
  sprintf("In %s of the test games at least one player had played in the training or validation games, and in %s at least one of the two sheets had been played there, six for six.",
          f_pct(t$either_player_seen), f_pct(t$either_sheet_seen))
}

# @sec-discussion: held-out completions
rv_completion_text <- function() {
  x <- rv("completion_check")
  if (is.null(x)) return(rv_gap("how well the completion rule predicts hidden members of test sheets", "completion_check"))
  g <- function(h, r) x[x$hidden_members == h & x$rule == r, ]
  t1 <- g(1, "the tool's rule"); u1 <- g(1, "usage only"); p1 <- g(1, "pairwise co-occurrence")
  t3 <- g(3, "the tool's rule"); u3 <- g(3, "usage only"); p3 <- g(3, "pairwise co-occurrence")
  zero <- function(x, what, of) if (x == 0) paste("never gave", what, "probability zero") else paste("gave", what, "probability zero on", f_share(x), of)
  paste(
    sprintf("We hid one member, chosen at random, of each of %s sheets drawn at random from the test games. The tool's rule, which allows only species that have shared a training sheet with every member, %s%s.",
            f_big(t1$sheets), zero(t1$share_with_zero_probability, "the hidden species", "of them"),
            if (t1$share_with_zero_probability > 0) ", so over all these sheets its mean log probability, the logarithmic score [@gneiting2007], is minus infinity; usage alone and the co-occurrence rule below never give an actual completion probability zero" else ""),
    sprintf("On the %s sheets where every rule gave it positive probability, a comparison restricted to that common support, its mean log probability was %s under the tool's rule, %s under usage alone and %s under a rule that averages the co-occurrence frequencies of the other members (Supplementary Section S5), and it was the single most likely species on %s, %s and %s of all the sheets, a different measure.",
            f_big(t1$sheets_where_every_rule_is_positive), f_num(t1$mean_log_score_there, 2), f_num(u1$mean_log_score_there, 2), f_num(p1$mean_log_score_there, 2),
            f_pct(t1$top1_hit), f_pct(u1$top1_hit), f_pct(p1$top1_hit)),
    sprintf("With three members hidden, the tool's rule %s, and the mean log probabilities of the hidden three, in the same order and again on the sheets where every rule gave them positive probability, were %s, %s and %s.",
            zero(t3$share_with_zero_probability, "them", "of the sheets"), f_num(t3$mean_log_score_there, 2), f_num(u3$mean_log_score_there, 2), f_num(p3$mean_log_score_there, 2)),
    if (p1$mean_log_score_there > t1$mean_log_score_there && p3$mean_log_score_there > t3$mean_log_score_there &&
        abs(t1$mean_log_score_there - u1$mean_log_score_there) < abs(p1$mean_log_score_there - t1$mean_log_score_there))
      "So the tool's rule is not a better predictor of players' choices than usage alone: it scores a little better where both give positive probability, but it rules out some choices that players make, and a rule that conditions on every member predicts those choices much better. We keep the support filter as a deliberate rule, under which every named pair on a completed team co-occurred on at least one training sheet, not as a model of how players complete their teams. Hiding members of finished sheets also tests the reconstruction of final teams, not the order in which players chose them. The pick values of @sec-app-examples could change under a rule that conditions on every member; we have not computed them under one." else "")
}

# @sec-discussion: the rating difference as a covariate (followup_checks.R)
rv_rating_text <- function() {
  cv <- fu("rating_coverage"); cf <- fu("rating_coefficients"); tm <- fu("rating_test_metrics"); df <- fu("rating_differences")
  if (is.null(cv) || is.null(df) || is.null(cf) || is.null(tm)) return(fu_gap("test comparison with the players' rating difference as a covariate", "rating_differences"))
  te <- cv[cv$split == "test", ]
  co <- function(m, t) cf[cf$model == m & cf$term == t, ]
  dd <- function(a, b) df[df$worse == a & df$better_by_this_much == b, ]
  mm <- function(m) tm[tm$model == m, ]
  d1 <- dd("rating difference + strengths-only model", "rating difference + full model"); d0 <- dd("strengths-only model only", "full model only")
  d2 <- dd("full model only", "rating difference + full model")
  rf <- co("rating difference + full model", "rdiff"); ef <- co("rating difference + full model", "eta_f")
  pp <- co("rating difference + strengths + the full model's pair part", "I(eta_f - eta_s)")
  paste(
    sprintf("As a check, we used the players' ratings before each game, which the processed logs record for both players in %s of the %s test games (%s of the best-of-three games and %s of the best-of-one games). Using the games with both ratings, we fitted logistic regressions to the validation games, with the rating difference (per 100 points) and the Firth strengths-only or full model's predicted log-odds as covariates, and scored them on the test games. On the validation games the predicted log-odds came from the fits to the training games alone, which never saw those games' outcomes, although their penalties had been chosen on them; on the test games they came from the refits on the training and validation games, the predictions of @tbl-prediction.",
            f_big(sum(te$with_both_ratings)), f_big(sum(te$games)),
            f_pct(te$share_with_both[te$format == "best-of-three"], 0), f_pct(te$share_with_both[te$format == "best-of-one"], 0)),
    sprintf("With the full model, the coefficient of the rating difference was %s (90%% Wald interval, which treats games as independent, %s) and that of the model's log-odds %s (%s). The rating difference alone had a test log-loss of %s, against %s for the full model alone, and adding it to the full model %s.",
            f_num(rf$estimate, 3), f_ci(rf$lower, rf$upper, 3), f_num(ef$estimate, 2), f_ci(ef$lower, ef$upper, 2),
            f_num(mm("rating difference only")$log_loss, 4), f_num(mm("full model only")$log_loss, 4),
            if (d2$mean > 0) sprintf("lowered the log-loss by %s (90%% interval from resampling whole sets, %s)", f_num(d2$mean, 4), f_ci(d2$lower, d2$upper))
            else sprintf("did not lower the log-loss (the reduction was %s; 90%% interval from resampling whole sets, %s)", f_num(d2$mean, 4), f_ci(d2$lower, d2$upper))),
    sprintf("With the rating difference in both, the full model's log-loss was lower than the Firth strengths-only model's by %s (90%% interval from resampling whole sets, %s), against %s without it on the same games, and the full model's pair terms kept a coefficient of %s (%s) beside the strengths and the rating difference.",
            f_num(d1$mean, 4), f_ci(d1$lower, d1$upper), f_num(d0$mean, 4), f_num(pp$estimate, 2), f_ci(pp$lower, pp$upper, 2)),
    if (mm("rating difference only")$log_loss < mm("strengths-only model only")$log_loss) "The rating difference alone thus predicted better than the Firth strengths-only model and about as well as the full model, and the rating difference and the teams together predicted better than either, so each carries information that the other lacks." else "",
    if (d1$lower > 0) sprintf("The full model's advantage remains once the rating difference is in the model, though %s smaller, so part of the advantage goes with the players' ratings, as it would if stronger players favored some pairs. This is a descriptive comparison of predictors, not a separation of skill from team composition; refitting @eq-model with the rating difference inside it would go further.",
                              if (d1$mean < d0$mean) sprintf("about %s", f_pct(1 - d1$mean / d0$mean, 0)) else "not") else
      "So once the rating difference is in the model, the full model's advantage is no longer clear.")
}

# Data availability: the per-game file (followup_checks.R)
rv_pergame_text <- function() {
  if (!file.exists(file.path(fu_dir, "test_games.csv"))) return(fu_gap("the per-game file of the test games", "test_games"))
  "A file with one row per test game (`data/paper/followup/test_games.csv`), with player names, times and the original battle and set identifiers removed and a pseudonymous grouping code for sets retained, gives the outcome, every model's prediction, the three parts of the full model, the format, the game of the set, whether the game ended in a forfeit, the half of the test period, whether the game was played after 31 March 2026, the players' rating difference and the set code, so that @tbl-prediction and the intervals from resampling whole sets can be recomputed."
}
