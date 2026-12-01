# VGC team sheets, paired-comparison edition: what the Bradley-Terry team model of bt/model/model.qmd says about
# a matchup, a team under construction, a finished team, a Pokémon and the metagame.
#
#   shiny::runApp("bt/app")          # from the repository root (RStudio: open bt/app/app.R and press Run App)
#
# Everything is read from bt/app/data/<regulation>/, which `Rscript bt/app/build_data.R` writes from the fit
# saved by bt/model/model.qmd. The Matchup, Build and My team pages ask the prediction engine (R/engine.R),
# which runs inside the app: there is nothing else to start. See bt/app/README.md.

source("R/helpers.R", local = TRUE, encoding = "UTF-8")
source("R/engine.R", local = TRUE, encoding = "UTF-8")
source("R/plots.R", local = TRUE, encoding = "UTF-8")

REGS <- regulations()
if (length(REGS) == 0) stop("no data in bt/app/data/: run `Rscript bt/app/build_data.R` from the repository root (after rendering bt/model/model.qmd)")
DEFAULT_REG <- REGS[1]
HAS_PLOTLY <- requireNamespace("plotly", quietly = TRUE)

# team pickers: every match scores the same, so a search keeps the teams in order of games played
PICK_OPTS <- list(placeholder = "pick a popular team, or paste below",
                  score = I("function(search) { var s = this.getScoreFunction(search); return function(item) { return s(item) > 0 ? 1 : 0; }; }"))
card_plot <- function(title, id, height = "380px", note = NULL)
  card(card_header(title), plotOutput(id, height = height), if (!is.null(note)) card_footer(class = "text-muted small", note), full_screen = TRUE)
need_engine <- function(x, msg = "Paste the teams on the left and press the button.") {
  validate(need(!is.null(x), msg))
  validate(need(is.null(x$error), ""))                       # the message is shown once, at the top of the page
  x
}
# text-warning-emphasis: the dark amber of Bootstrap 5.3, readable on white (plain text-warning is not)
notes_div <- function(notes) if (length(notes)) div(class = "small text-warning-emphasis", lapply(notes, function(n) div(n)))
# Two cards side by side on wide screens (1400 px and up) and one above the other below that, where a grid of
# names and a bar chart cannot share the width legibly. bslib before 0.6.0 has no breakpoints(): side by side.
wide_cols <- function(widths) if (exists("breakpoints", envir = asNamespace("bslib"), inherits = FALSE)) bslib::breakpoints(sm = 12, xxl = widths) else widths
# result cards stay hidden until there is a result to show (output.<id> is set by the server)
shown_when <- function(id, ...) conditionalPanel(paste0("output.", id), ...)
# "Seen with your team" in words: the fewest team sheets the candidate shares with any one of the team
times_with <- function(n, whom) if (is.na(n)) "" else
  paste0("; it has shared a team sheet with each of ", whom, " ", if (n == 1) "at least once" else paste0("at least ", scales::comma(n), " times"))

ui <- page_navbar(
  title = "VGC team sheets (paired comparisons)", id = "nav", fillable = FALSE,
  theme = bs_theme(version = 5, primary = "#4682B4", secondary = "#FF8C00", base_font = font_collection("system-ui", "Segoe UI", "Helvetica", "Arial", "sans-serif")),
  header = tags$head(tags$style(HTML("
    .big-number { font-size: 3.2rem; font-weight: 600; line-height: 1; }
    textarea.form-control { font-family: ui-monospace, Consolas, monospace; font-size: 0.78rem; }
    .bar { height: 14px; border-radius: 7px; background: #FF8C00; overflow: hidden; }
    .bar > div { height: 100%; background: #4682B4; }
    .card-footer { background: transparent; }"))),
  sidebar = sidebar(
    width = 330, title = NULL,
    if (length(REGS) > 1) selectInput("reg", "Regulation", setNames(REGS, reg_label(REGS)), DEFAULT_REG),
    selectizeInput("pick_a", "Your team", choices = NULL, options = PICK_OPTS),
    textAreaInput("team_a", NULL, rows = 9, placeholder = "Paste a Showdown export (teambuilder > Import/Export), or type Pokémon names, one per line"),
    selectizeInput("pick_b", "Opponent", choices = NULL, options = PICK_OPTS),
    textAreaInput("team_b", NULL, rows = 9, placeholder = "Paste the opponent's open team sheet, or type names"),
    actionButton("go", "Analyse matchup", class = "btn-primary"),
    uiOutput("engine_status")
  ),

  nav_panel("Matchup",
    uiOutput("matchup_head"),
    shown_when("show_matchup",
      layout_columns(col_widths = wide_cols(c(7, 5)),
        card_plot("Every pairing (your team in rows)", "pl_pairings", "560px",
                  "The model's species-against-species term for each of the 36 pairings, in win probability points for you. A dot: no term, because the two met in too few of the games the model was fitted on; the model counts it as zero. A cell marked = is a mirror (the same Pokémon on both sides): it favours neither side, so the model has no term for it."),
        card(card_header("Why"), plotOutput("pl_blocks", height = "190px"), plotOutput("pl_columns", height = "390px"),
             card_footer(class = "text-muted small", "Top: the three parts of the model, which add up (in log-odds) to the prediction. Below: the largest single terms, teammate pairs on either side and pairings across the two teams together."))),
      card_plot("The Pokémon themselves", "pl_ratings", "300px",
                "Each Pokémon's own strength in the model: what it adds to a team beyond its teammate and matchup terms."))),

  nav_panel("Build",
    card(card_body(
      h4("Who should join the team?"),
      p("Put the Pokémon you have settled on in ", strong("Your team"), " on the left: any number from none to five. With the opponent box empty, candidates are judged against the field (team sheets drawn from the games the model was fitted on, in proportion to how often they were played). With an opponent in it, full or partial, they are judged against that team: a counter-pick."),
      layout_columns(col_widths = c(3, 3, 3, 3),
        selectizeInput("add_a", "Add to your team", choices = NULL, options = list(placeholder = "type a name")),
        selectizeInput("add_b", "Add to the opponent", choices = NULL, options = list(placeholder = "type a name")),
        div(style = "padding-top: 2rem", actionButton("go_picks", "Suggest the next pick", class = "btn-primary", width = "100%")),
        div(style = "padding-top: 2rem", actionButton("go_build", "Complete the team", class = "btn-primary", width = "100%"))),
      uiOutput("picks_head"))),
    shown_when("show_picks",
      card_plot("Best next picks", "pl_picks", "480px",
                "Each candidate is put on your team, the remaining open slots on both sides are filled many times from the field, and the finished six-against-six games are averaged. Bars: win probability points relative to a typical pick (the usage-weighted average candidate). The three parts add up to the total in log-odds. Line: the interval of the total."),
      card(card_header("All candidates"), DTOutput("tb_picks", fill = FALSE),
           card_footer(class = "text-muted small", "Top 5: the share of the model's plausible coefficient values in which the candidate is among the five best. Seen with your team: team sheets, in the games the model was fitted on, that it shares with the teammate it has been used with least. A high score from a handful of sheets deserves suspicion."))),
    uiOutput("build_head"),
    shown_when("show_build",
      layout_columns(col_widths = c(6, 6),
        card_plot("Complete teams", "pl_built", "480px",
                  "Found by a beam search over the model's terms, then scored like any other team. The best of many candidates is overrated on average, so read the intervals, not only the order."),
        card(card_header("The same teams in a table"), DTOutput("tb_built", fill = FALSE),
             div(actionButton("use_built", "Use the selected team as my team", class = "btn-outline-primary btn-sm")))))),

  nav_panel("My team",
    layout_columns(col_widths = c(6, 6),
      card(card_header("Against the field"),
           p("Your team against the most played teams of the games the model was fitted on, each weighted by how often it was played."),
           actionButton("go_threats", "Run against the field", class = "btn-primary", width = "260px"), uiOutput("threat_head")),
      card(card_header("One change at a time"),
           p("Each slot swapped for every Pokémon in the model that has shared a team sheet with the other five, scored against the same field."),
           actionButton("go_improve", "Look for improvements", class = "btn-primary", width = "260px"), uiOutput("improve_head"))),
    shown_when("show_threats",
      layout_columns(col_widths = c(6, 6),
        card_plot("How your matchups are spread", "pl_threat_hist", "300px"),
        card_plot("Opposing Pokémon your matchups depend on", "pl_threat_mons", "420px")),
      card(card_header("Field teams, worst matchup first"), DTOutput("tb_threats", fill = FALSE))),
    shown_when("show_improve",
      layout_columns(col_widths = c(6, 6),
        card_plot("Best single changes", "pl_improve", "480px",
                  "A large gain from an unusual change deserves suspicion: the model is least reliable away from common teams, and the best of many noisy candidates is overrated on average."),
        card(card_header("All changes tried"), DTOutput("tb_improve", fill = FALSE),
             card_footer(class = "text-muted small", "P(better): the share of the model's plausible coefficient values in which the change raises the average against the field. Seen with team: team sheets, in the games the model was fitted on, that the new Pokémon shares with the teammate it has been used with least."))))),

  nav_panel("Pokémon",
    layout_columns(col_widths = c(4, 8),
      card(selectizeInput("species", "Pokémon", choices = NULL), uiOutput("species_head")),
      card(card_header("Most played teams with it"), DTOutput("tb_species_teams", fill = FALSE))),
    layout_columns(col_widths = c(6, 6),
      card_plot("Best and worst teammates", "pl_teammates", "450px",
                "The model's teammate term: how much better or worse the two do together than their own strengths predict. Line: its interval. Label: the pair's raw win rate and the number of team sheets with both."),
      card_plot("Partners", "pl_partners", "450px", "Among its 40 most common teammates, the ones it is paired with most above chance.")),
    card_plot("Best and worst opposing Pokémon", "pl_matchups", "450px",
              "The model's species-against-species term. Line: its interval. Label: its side's raw win rate and the number of meetings.")),

  nav_panel("Teams",
    card(card_header("Most played teams"), DTOutput("tb_teams", fill = FALSE),
         card_footer(class = "text-muted small", "A team is six species. 'Against the field' is the model's win probability for it against the most played teams, weighted by how often each was played. Click a row for the sheet.")),
    uiOutput("team_detail")),

  nav_panel("Meta",
    card(card_header("Strength and usage"),
         if (HAS_PLOTLY) plotly::plotlyOutput("pl_tier", height = "520px") else plotOutput("pl_tier_static", height = "520px"),
         card_footer(class = "text-muted small", "Rating: the species' own strength in the model (win probability points per team slot, 0 = the average Pokémon in the model), with its interval in the hover text. Dashed line: the median share of teams among these Pokémon. Names are shown where they fit; hover over any point for the rest.")),
    layout_columns(col_widths = wide_cols(c(7, 5)),
      card(card_header("Pair terms among the most used Pokémon"),
           radioButtons("pair_kind", NULL, c("Teammates (row with column)" = "teammates", "Matchups (row against column)" = "matchups"), inline = TRUE),
           plotOutput("pl_heat", height = "560px"),
           card_footer(class = "text-muted small", "Win probability points beyond what the strengths predict. Blank: the diagonal (a Pokémon with itself), or no term, because the pair was seen too rarely.")),
      card(card_header("Largest pair terms"), DTOutput("tb_pairs", fill = FALSE),
           card_footer(class = "text-muted small", "All pairs in the model, largest first. Low and High: the ends of its interval. A matchup row reads: the first does better against the second than their teams' strengths predict."))),
    card(card_header("Who is used with whom"),
         if (HAS_PLOTLY) plotly::plotlyOutput("pl_map", height = "560px") else plotOutput("pl_map_static", height = "560px"),
         card_footer(class = "text-muted small", "Each point is one of the most used Pokémon; those that share teams sit close together (classical scaling of co-occurrence). Size = usage, colour = rating in win probability points. Names are shown where they fit; hover over any point for the rest."))),

  nav_panel("About", uiOutput("about"))
)

server <- function(input, output, session) {
  reg <- reactive(input$reg %||% DEFAULT_REG)
  D <- reactive(load_reg(reg()))
  E <- reactive(D()$engine)
  rv <- reactiveValues(matchup = NULL, picks = NULL, build = NULL, threats = NULL, improve = NULL)
  observeEvent(reg(), { rv$matchup <- NULL; rv$picks <- NULL; rv$build <- NULL; rv$threats <- NULL; rv$improve <- NULL })
  level <- reactive(paste0(round(100 * D()$meta$level), "%"))

  output$engine_status <- renderUI({
    m <- D()$meta
    div(class = "small text-success mt-2", paste0("Model ready (", reg_label(m$regulation), "): ", m$species, " Pokémon, ",
                                                  scales::comma(m$teammate_terms), " teammate and ", scales::comma(m$matchup_terms), " matchup terms."))
  })

  # ---- team pickers
  observeEvent(D(), {
    t <- D()$teams
    ch <- setNames(t$rank, paste0("#", t$rank, "  ", t$team, "  (", scales::comma(t$games), " games)"))
    # in the browser, so that a search keeps the teams in order of games played
    updateSelectizeInput(session, "pick_a", choices = c("", ch), selected = "", server = FALSE)
    updateSelectizeInput(session, "pick_b", choices = c("", ch), selected = "", server = FALSE)
    sp <- D()$species |> arrange(species)
    updateSelectizeInput(session, "species", choices = sp$species, selected = (D()$species |> slice_max(slots, n = 1, with_ties = FALSE))$species, server = TRUE)
    updateSelectizeInput(session, "add_a", choices = c("", sp$species), selected = "", server = FALSE)
    updateSelectizeInput(session, "add_b", choices = c("", sp$species), selected = "", server = FALSE)
  })
  paste_of <- function(rank) { t <- D()$teams; t$paste[match(as.integer(rank), t$rank)] }
  # A picked team fills its box. Once the box no longer holds that team (edited, or filled from another page),
  # the picker goes back to its placeholder, so it never names a team other than the one being scored.
  filled <- reactiveValues(team_a = NULL, team_b = NULL)
  same_text <- function(x, y) identical(gsub("\r", "", trimws(x %||% "")), gsub("\r", "", trimws(y %||% "")))
  sync_picker <- function(pick, box) {
    observeEvent(input[[pick]], if (nzchar(input[[pick]] %||% "")) {
      filled[[box]] <- paste_of(input[[pick]]); updateTextAreaInput(session, box, value = filled[[box]])
    })
    observeEvent(input[[box]], if (nzchar(input[[pick]] %||% "") && !same_text(input[[box]], filled[[box]]))
      updateSelectizeInput(session, pick, selected = ""), ignoreInit = TRUE)
  }
  sync_picker("pick_a", "team_a"); sync_picker("pick_b", "team_b")
  add_line <- function(box, name) {
    now <- trimws(input[[box]] %||% "")
    updateTextAreaInput(session, box, value = if (nzchar(now)) paste0(now, "\n", name) else name)
  }
  observeEvent(input$add_a, if (nzchar(input$add_a %||% "")) { add_line("team_a", input$add_a); updateSelectizeInput(session, "add_a", selected = "") })
  observeEvent(input$add_b, if (nzchar(input$add_b %||% "")) { add_line("team_b", input$add_b); updateSelectizeInput(session, "add_b", selected = "") })

  # ---- matchup
  observeEvent(input$go, {
    if (!nzchar(trimws(input$team_a)) || !nzchar(trimws(input$team_b))) {
      rv$matchup <- list(error = "Both teams are needed: paste them on the left, or pick two popular teams."); return()
    }
    withProgress(message = "Asking the model…", value = 0.5, rv$matchup <- engine_ask(E()$matchup(input$team_a, input$team_b)))
  })
  M <- reactive(need_engine(rv$matchup))
  # flags for the result cards (shown_when in the UI); computed even while their page is hidden
  ok_result <- function(x, rows = NULL) !is.null(x) && is.null(x$error) && (is.null(rows) || NROW(x[[rows]]) > 0)
  output$show_matchup <- reactive(ok_result(rv$matchup))
  output$show_picks <- reactive(ok_result(rv$picks, "picks"))
  output$show_build <- reactive(ok_result(rv$build, "teams"))
  output$show_threats <- reactive(ok_result(rv$threats))
  output$show_improve <- reactive(ok_result(rv$improve, "variants"))
  for (id in c("show_matchup", "show_picks", "show_build", "show_threats", "show_improve")) outputOptions(output, id, suspendWhenHidden = FALSE)
  output$matchup_head <- renderUI({
    m <- rv$matchup; meta <- D()$meta
    if (is.null(m)) return(card(card_body(
      h4("How likely is your team to beat theirs?"),
      p("Paste two team sheets on the left (or pick two popular teams) and press ", strong("Analyse matchup", .noWS = "after"), "."),
      p(class = "text-muted", paste0("The number comes from a paired-comparison (generalised Bradley-Terry) model that reads the six species on each sheet: a strength for every Pokémon, a term for every common pair of teammates and a term for every common pairing across the two teams. It knows nothing about items, moves or the players. On the ", check_label(meta), " games it is right about ",
        pct(meta$accuracy, 0), " of the time, and nine in ten of its predictions fall between ", pct(meta$p05, 0), " and ", pct(meta$p95, 0), ".")))))
    if (!is.null(m$error)) return(card(card_body(class = "text-danger", m$error)))
    b <- setNames(m$blocks$contribution, m$blocks$block)
    steps <- tibble(what = c("Strengths of the twelve Pokémon alone", "… with the teammate terms", "… with the matchup terms too (the number on the left)"),
                    p = plogis(cumsum(b[c("strength", "teammates", "matchups")])))
    n_w <- sum(m$terms$block == "teammates" & abs(m$terms$contribution) > 0); n_x <- sum(m$pairings$in_model)
    n_mirror <- sum(m$pairings$a == m$pairings$b)          # a species against itself: no term by construction
    terms_text <- paste0(n_w, " of the 30 pairs of teammates and ", n_x, " of the 36 pairings have a term of their own",
      if (n_mirror == 1) "; 1 pairing is a mirror (the same Pokémon on both sides), which favours neither side"
      else if (n_mirror > 1) paste0("; ", n_mirror, " pairings are mirrors (the same Pokémon on both sides), which favour neither side"),
      if (30 - n_w + 36 - n_x - n_mirror > 0) ". The rest were seen too rarely and count as zero." else ".")
    layout_columns(col_widths = c(5, 7),
      card(card_body(
        div(class = "text-muted", "Your chance of winning, from the sheets"),
        div(class = "big-number", style = paste0("color:", if (m$p >= 0.5) "#4682B4" else "#FF8C00"), pct(m$p)),
        div(class = "bar my-2", div(style = paste0("width:", round(100 * m$p, 1), "%"))),
        p(verdict(m$p, m$lo, m$hi)),
        p(class = "text-muted small", paste0(level(), " interval: ", pct(m$lo), " to ", pct(m$hi), ". It reflects how well the data pin down the model's terms, not the luck of a single game. The model has no first-player term, so the number is the same from either seat.")))),
      card(card_body(
        div(class = "text-muted", "The three parts of the model, added one at a time"),
        tags$table(class = "table table-sm mb-1", tags$tbody(lapply(seq_len(nrow(steps)), function(i)
          tags$tr(tags$td(steps$what[i]), tags$td(strong(pct(steps$p[i]))))))),
        p(class = "small mb-1", strong("Terms in play: "), terms_text),
        notes_div(m$notes))))
  })
  output$pl_pairings <- renderPlot(res = RES, plot_pairings(M()$pairings, M()$team_a, M()$team_b))
  output$pl_blocks <- renderPlot(res = RES, plot_contrib(M()$blocks |> mutate(label = unname(BLOCK_LABEL[block])), "label", top = 3, wrap = 22))
  output$pl_ratings <- renderPlot(res = RES, plot_ratings(M()$ratings))
  output$pl_columns <- renderPlot(res = RES, plot_contrib(M()$terms, "label", top = 12, title = "Largest single terms"))

  # ---- build
  observeEvent(input$go_picks, {
    withProgress(message = "Trying every candidate…", value = 0.5, rv$picks <- engine_ask(E()$picks(input$team_a, input$team_b)))
  })
  observeEvent(input$go_build, {
    withProgress(message = "Searching for complete teams…", value = 0.5, rv$build <- engine_ask(E()$build(input$team_a, input$team_b)))
  })
  PK <- reactive(need_engine(rv$picks, "Put up to five Pokémon in 'Your team' on the left and press 'Suggest the next pick'."))
  BD <- reactive(need_engine(rv$build, "Press 'Complete the team' to fill every open slot at once."))
  against_text <- function(opponent) {
    if (!length(opponent)) "the field"
    else if (length(opponent) == 6) paste0("the opposing team (", paste(opponent, collapse = ", "), ")")
    else paste0(paste(opponent, collapse = ", "), " with their open slots filled from the field")
  }
  output$picks_head <- renderUI({
    k <- rv$picks; if (is.null(k)) return(NULL)
    if (!is.null(k$error)) return(div(class = "text-danger mt-2", k$error))
    if (NROW(k$picks) == 0) return(div(class = "text-danger mt-2", "No Pokémon in the model has shared a team sheet with every one of these."))
    b <- k$picks[1, ]
    div(class = "mt-2",
      p(strong("Best next pick: "), b$species, paste0(" (", pp(lo_to_pts(b$score)), " over a typical pick; ", level(), " interval ", pp(lo_to_pts(b$lower)), " to ", pp(lo_to_pts(b$upper)),
        "; among the five best in ", pct(b$prob_top, 0), " of the model's plausible versions", times_with(b$seen_with_team, "your Pokémon"), ")."),
        paste0(" For ", if (length(k$team)) paste(k$team, collapse = ", ") else "an empty team", " against ", against_text(k$opponent), ".")),
      notes_div(k$notes))
  })
  output$pl_picks <- renderPlot(res = RES, { validate(need(NROW(PK()$picks) > 0, "")); plot_picks(PK()$picks) })
  output$tb_picks <- renderDT({
    validate(need(NROW(PK()$picks) > 0, ""))
    t <- PK()$picks |> transmute("Pokémon" = species, Score = pts(score), Low = pts(lower), High = pts(upper), `Top 5` = prob_top,
                                 Strength = pts(strength), Teammates = pts(synergy), Matchups = pts(matchup), `Finished team wins` = win_prob,
                                 `On teams` = usage, `Seen with your team` = seen_with_team, `Seen against theirs` = seen_against)
    if (all(is.na(t$`Seen with your team`))) t$`Seen with your team` <- NULL
    if (all(is.na(t$`Seen against theirs`))) t$`Seen against theirs` <- NULL
    datatable(t, rownames = FALSE, options = list(pageLength = 10, dom = "ftp")) |>
      formatRound(c("Score", "Low", "High", "Strength", "Teammates", "Matchups"), 1) |> formatPercentage(c("Top 5", "Finished team wins"), 1) |>
      formatPercentage("On teams", 2)               # rare candidates would all read 0.0% at one decimal
  })
  output$build_head <- renderUI({
    b <- rv$build; if (is.null(b)) return(NULL)
    if (!is.null(b$error)) return(card(card_body(class = "text-danger", b$error)))
    t <- b$teams[1, ]
    card(card_body(p(class = "mb-1", strong("Highest rated complete team: "), paste0(t$team, ": ", pct(t$p), " against ", against_text(b$opponent), " (", level(), " interval ", pct(t$lo), " to ", pct(t$hi), ").")),
                   notes_div(b$notes)))
  })
  output$pl_built <- renderPlot(res = RES, plot_built(BD()$teams))
  output$tb_built <- renderDT({
    t <- BD()$teams |> transmute(Added = added, `Win probability` = p, Low = lo, High = hi, `Least seen pair` = least_seen_pair)
    datatable(t, rownames = FALSE, selection = "single", options = list(pageLength = 10, dom = "tp", scrollX = TRUE)) |> formatPercentage(c("Win probability", "Low", "High"), 1)
  })
  observeEvent(input$use_built, { i <- input$tb_built_rows_selected; req(i, rv$build$teams); updateTextAreaInput(session, "team_a", value = rv$build$teams$paste[i]) })

  # ---- my team
  observeEvent(input$go_threats, {
    if (!nzchar(trimws(input$team_a))) { rv$threats <- list(error = "Paste your team on the left first."); return() }
    withProgress(message = "Playing the field…", value = 0.5, rv$threats <- engine_ask(E()$threats(input$team_a)))
  })
  observeEvent(input$go_improve, {
    if (!nzchar(trimws(input$team_a))) { rv$improve <- list(error = "Paste your team on the left first."); return() }
    withProgress(message = "Trying one change at a time…", value = 0.5, rv$improve <- engine_ask(E()$improve(input$team_a)))
  })
  TH <- reactive(need_engine(rv$threats, "Paste your team on the left and press 'Run against the field'."))
  IM <- reactive(need_engine(rv$improve, "Paste your team on the left and press 'Look for improvements'."))
  output$threat_head <- renderUI({
    t <- rv$threats; if (is.null(t)) return(NULL)
    if (!is.null(t$error)) return(div(class = "text-danger mt-2", t$error))
    worst <- t$teams |> slice_min(p, n = 1, with_ties = FALSE)
    div(class = "mt-3", div(class = "big-number", style = "color:#4682B4", pct(t$overall)),
        p(paste0("average win probability against the field (", level(), " interval ", pct(t$lo), " to ", pct(t$hi), "). Toughest common matchup: "), strong(worst$team), paste0(" (", pct(worst$p), ").")),
        notes_div(t$notes))
  })
  output$improve_head <- renderUI({
    v <- rv$improve; if (is.null(v)) return(NULL)
    if (!is.null(v$error)) return(div(class = "text-danger mt-2", v$error))
    if (nrow(v$variants) == 0) return(div(class = "mt-3", "No Pokémon in the model has shared a team sheet with five of yours, so there is nothing to try."))
    b <- v$variants[1, ]
    div(class = "mt-3", p("Current team: ", strong(pct(v$current$p)), paste0(" against the ", v$field, " most played teams. Best single change: "),
                          strong(paste0(b$out, " → ", b$`in`)), paste0(" (", pp(b$gain), times_with(b$seen_with_team, "the other five"), ").")), notes_div(v$notes))
  })
  output$pl_threat_hist <- renderPlot(res = RES, plot_threat_hist(TH()$teams, TH()$overall))
  output$pl_threat_mons <- renderPlot(res = RES, plot_threat_mons(TH()$by_pokemon, TH()$overall))
  output$tb_threats <- renderDT({
    t <- TH()$teams |> arrange(p) |> transmute(`Field rank` = rank, Team = team, Games = games, `Your win probability` = p)
    datatable(t, rownames = FALSE, options = list(pageLength = 10, dom = "ftp")) |> formatPercentage("Your win probability", 1)
  })
  output$pl_improve <- renderPlot(res = RES, plot_improve(IM()$variants))
  output$tb_improve <- renderDT({
    v <- IM()$variants |> transmute(Out = out, In = `in`, Gain = 100 * gain, `Worst tenth` = 100 * worst_gain, `P(better)` = prob_better, `Seen with team` = seen_with_team)
    datatable(v, rownames = FALSE, options = list(pageLength = 8, dom = "ftp")) |> formatRound(c("Gain", "Worst tenth"), 1) |> formatPercentage("P(better)", 0)
  })

  # ---- Pokémon
  SP <- reactive({ req(input$species); D()$species |> filter(species == input$species) })
  output$species_head <- renderUI({
    s <- SP(); req(nrow(s) == 1)
    tagList(h3(s$species),
      tags$table(class = "table table-sm mt-3", tags$tbody(
        tags$tr(tags$td("On teams"), tags$td(strong(pct(s$usage)), span(class = "text-muted", paste0("  (", scales::comma(s$slots), " team sheets)")))),
        tags$tr(tags$td("Win rate of its teams"), tags$td(strong(pct(s$win)), span(class = "text-muted", paste0("  (", pct(s$win_lo), " to ", pct(s$win_hi), ")")))),
        tags$tr(tags$td("Rating (its own strength)"), tags$td(strong(pp(lo_to_pts(s$rating))), span(class = "text-muted", paste0("  (", pp(lo_to_pts(s$rating_lo)), " to ", pp(lo_to_pts(s$rating_hi)), ")")))),
        tags$tr(tags$td("Value as a first pick"), tags$td(strong(pp(lo_to_pts(s$value))), span(class = "text-muted", paste0("  (", pp(lo_to_pts(s$value_lo)), " to ", pp(lo_to_pts(s$value_hi)), ")")))),
        tags$tr(tags$td("Among the five best first picks"), tags$td(strong(pct(s$prob_top5, 0)), span(class = "text-muted", "  of the model's plausible versions"))))),
      p(class = "text-muted small", "Rating is per team slot, in win probability points from an even game, with 0 the average Pokémon in the model. Value as a first pick adds its teammate and matchup terms, averaged over the teams it would end up on and face; 0 is a typical pick. Brackets are ", level(), " intervals."))
  })
  output$pl_teammates <- renderPlot(res = RES, plot_teammates(D()$partners |> filter(a == input$species)))
  output$pl_partners <- renderPlot(res = RES, plot_partners(D()$partners |> filter(a == input$species)))
  output$pl_matchups <- renderPlot(res = RES, plot_matchups(D()$matchups |> filter(a == input$species)))
  output$tb_species_teams <- renderDT({
    t <- D()$teams |> filter(str_detect(paste0("|", key, "|"), fixed(paste0("|", input$species, "|")))) |> team_table()
    datatable(t, rownames = FALSE, options = list(pageLength = 6, dom = "tp", language = list(
      emptyTable = paste0("None of the ", nrow(D()$teams), " most played teams includes ", input$species, ".")))) |> team_format()
  })
  team_table <- function(t) t |> transmute(Rank = rank, Team = team, Games = games, `Win rate` = win, `Against the field` = field_win)
  team_format <- function(d) formatPercentage(d, c("Win rate", "Against the field"), 1)

  # ---- teams
  output$tb_teams <- renderDT(datatable(team_table(D()$teams), rownames = FALSE, selection = "single",
                                        options = list(pageLength = 12, dom = "ftp")) |> team_format())
  output$team_detail <- renderUI({
    i <- input$tb_teams_rows_selected; req(length(i) == 1)
    t <- D()$teams[i, ]
    card(card_header(paste0("#", t$rank, "  ", t$team)),
         p(paste0(scales::comma(t$games), " of the games the model was fitted on, won ", pct(t$win), " (", pct(t$win_lo), " to ", pct(t$win_hi), "). ",
                  "It is ", pct(t$share), " of all team sheets.")),
         tags$pre(style = "font-size:0.8rem", t$paste),
         div(actionButton("use_a", "Use as my team", class = "btn-outline-primary btn-sm"),
             actionButton("use_b", "Use as the opponent", class = "btn-outline-secondary btn-sm")))
  })
  # through the picker, so that it names the team now in the box
  observeEvent(input$use_a, { i <- input$tb_teams_rows_selected; req(i); updateSelectizeInput(session, "pick_a", selected = as.character(D()$teams$rank[i])) })
  observeEvent(input$use_b, { i <- input$tb_teams_rows_selected; req(i); updateSelectizeInput(session, "pick_b", selected = as.character(D()$teams$rank[i])) })

  # ---- meta
  tier_plot <- reactive({
    s <- D()$species |>
      mutate(pts = pts(rating), text = paste0(species, "<br>on ", pct(usage), " of teams<br>win rate ", pct(win),
                                              "<br>rating ", pp(lo_to_pts(rating)), " (", pp(lo_to_pts(rating_lo)), " to ", pp(lo_to_pts(rating_hi)), ")"))
    # the most used first, then the extremes; a name that would overlap one already placed is left to the hover text
    lab <- bind_rows(slice_max(s, usage, n = 28), slice_max(s, pts, n = 8), slice_min(s, pts, n = 5)) |> distinct()
    lab <- lab[keep_labels(log10(lab$usage), lab$pts, lab$species, seq_len(nrow(lab)),
                           width_px = 750 * diff(range(log10(lab$usage))) / diff(range(log10(s$usage))),
                           height_px = 380 * diff(range(lab$pts)) / diff(range(s$pts))), ]
    ggplot(s, aes(usage, pts, text = text)) + geom_hline(yintercept = 0, colour = "grey60") +
      geom_vline(xintercept = median(s$usage), colour = "grey80", linetype = "dashed") +
      geom_point(aes(colour = pts > 0, size = usage), alpha = 0.85) +
      geom_text(data = lab, aes(label = species), size = 3, vjust = -1.2, colour = "grey25") +
      scale_x_log10(labels = scales::percent) + sign_colour() + scale_size_continuous(guide = "none", range = c(2, 9)) +
      labs(x = "share of teams (log scale)", y = "rating (win probability points per slot)") + theme(legend.position = "none")
  })
  map_plot <- reactive({
    m <- D()$map_species; validate(need(!is.null(m), "No map for this regulation."))
    m <- m |> mutate(pts = pts(rating), text = paste0(species, "<br>on ", pct(usage), " of teams<br>rating ", pp(lo_to_pts(rating))))
    lab <- m |> arrange(desc(usage))
    lab <- lab[keep_labels(lab$x, lab$y, lab$species, seq_len(nrow(lab)), width_px = 750, height_px = 430), ]
    ggplot(m, aes(x, y, text = text)) + geom_point(aes(size = usage, colour = pts), alpha = 0.9) +
      geom_text(data = lab, aes(label = species), size = 2.9, vjust = -1.1, colour = "grey25") +
      scale_colour_gradient2(low = ORANGE, mid = "grey80", high = BLUE, midpoint = 0, name = "rating\n(points)") + scale_size_continuous(guide = "none", range = c(2, 10)) +
      scale_x_continuous(expand = expansion(mult = 0.08)) + scale_y_continuous(expand = expansion(mult = 0.06)) + theme_void()
  })
  if (HAS_PLOTLY) {
    output$pl_tier <- plotly::renderPlotly(plotly::ggplotly(tier_plot(), tooltip = "text"))
    output$pl_map <- plotly::renderPlotly(plotly::ggplotly(map_plot(), tooltip = "text"))
  } else {
    output$pl_tier_static <- renderPlot(res = RES, tier_plot() + ggrepel::geom_text_repel(aes(label = species), size = 3, max.overlaps = 15))
    output$pl_map_static <- renderPlot(res = RES, map_plot() + ggrepel::geom_text_repel(aes(label = species), size = 3, max.overlaps = 20))
  }
  pair_table <- reactive(if (identical(input$pair_kind, "matchups")) D()$matchups else D()$partners)
  output$pl_heat <- renderPlot(res = RES, {
    top <- (D()$species |> slice_max(usage, n = 18, with_ties = FALSE))$species
    plot_pair_heat(pair_table(), top, input$pair_kind)
  })
  output$tb_pairs <- renderDT({
    matchups <- identical(input$pair_kind, "matchups")
    t <- pair_table() |> filter(if (matchups) pair_term > 0 else a < b) |> arrange(desc(abs(pair_term))) |>
      transmute("Pokémon" = a, !!(if (matchups) "Against" else "With") := b, Points = pts(pair_term), Low = pts(lo), High = pts(hi),
                !!(if (matchups) "Meetings" else "Together") := if (matchups) meetings else together)
    datatable(t, rownames = FALSE, class = "display table-sm", options = list(pageLength = 12, dom = "ftp", scrollX = TRUE)) |> formatRound(c("Points", "Low", "High"), 1)
  })

  # ---- about
  # the slope regression's intercept: an advantage for the player listed first, which the model leaves out
  seat_text <- function(s) {
    r <- s[s$term == "first-player advantage", ]
    if (nrow(r) != 1) return("")
    f <- function(x) sprintf("%+.3f", x)
    paste0(" The regression's intercept, the advantage in log-odds of the player listed first, is ", f(r$estimate), " (95% interval ", f(r$lower_95), " to ", f(r$upper_95), ")",
           if (r$lower_95 < 0 && r$upper_95 > 0) ", consistent with no advantage for either seat." else ".")
  }
  # labels of data built before 2026-11-27, which read like a running total ("+ matchups" is strength + matchup parts)
  part_label <- function(x) dplyr::recode(x, `species strength` = "strength part",
                                          `+ teammate synergy` = "strength + teammate parts", `+ matchups` = "strength + matchup parts", `all three` = "all three parts")
  output$about <- renderUI({
    m <- D()$meta; ll <- D()$block_log_loss; s <- D()$block_slopes
    tagList(
      layout_columns(col_widths = c(7, 5),
        card(card_header("What this is"),
          p("An independent-study project on predicting competitive Pokémon doubles (VGC) from open team sheets. This app puts its paired-comparison model in front of players."),
          p(if (all_games_fit(m))
              paste0("Data: ", scales::comma(m$games), " ", reg_label(m$regulation), " games from Pokémon Showdown with two complete open team sheets. The app's model was fitted on all of them, with the penalties that the validation split (",
                     scales::comma(m$paper_valid_games), " games) chose for the paper's fit. The checks on this page are the paper's: its fit on the ", scales::comma(m$paper_train_games),
                     " earlier games, scored once on the ", scales::comma(m$check_n), " most recent games before this refit was made.")
            else
              paste0("Data: ", scales::comma(m$games), " ", reg_label(m$regulation), " games from Pokémon Showdown with two complete open team sheets. The model was fitted on the training split (",
                     scales::comma(m$train_games), " games) and its penalties were chosen on the validation split (", scales::comma(m$valid_games), " games).")),
          tags$ul(
            tags$li(strong("The model: "), paste0("the log-odds that a team wins are the sum of its six species' strengths, plus a term for each pair of teammates, minus the same for the other team, plus a term for each of the 36 pairings across the two teams. ",
                    m$species, " Pokémon have a strength of their own (", m$usage_floor, if (all_games_fit(m)) "+ team sheets" else "+ training team sheets", "); the rest share one. ", scales::comma(m$teammate_terms), " pairs of teammates and ",
                    scales::comma(m$matchup_terms), " pairings have a term (", m$pair_cutoff, "+ games); all other pairs count as zero. Fitted by ridge-penalised logistic regression (bt/model/model.qmd).")),
            tags$li(strong("How well it predicts: "), paste0("right ", pct(m$accuracy), " of the time on the ", check_label(m), " games (log-loss ", formatC(m$logloss, format = "f", digits = 3),
                    "; a coin flip is 0.693; the strengths alone give ", formatC(m$logloss_strength, format = "f", digits = 3), "). Nine in ten predictions fall between ", pct(m$p05, 0), " and ", pct(m$p95, 0),
                    if (all_games_fit(m)) ". These figures are for the paper's fit on games it had not seen; the app's refit has seen those games too."
                    else ". The penalties were chosen on these same games, so the figures flatter the model a little.")),
            tags$li(strong("Build and My team: "), "a pick is never scored on a half-finished team, because six-against-six results cannot identify that. Open slots are filled many times with Pokémon drawn by usage, the next pick faces team sheets drawn from all ", if (all_games_fit(m)) "" else "training ", "games, and the finished games are averaged. Complete teams, single changes and 'against the field' use the ", m$n_field,
                    paste0(" most played teams (", pct(m$field_share, 0), if (all_games_fit(m)) " of team sheets" else " of training team sheets", "), weighted by games.")),
            tags$li(strong("Intervals: "), paste0(round(100 * m$level), "% intervals from ", scales::comma(m$n_draws), " draws of the coefficients around the ridge estimate (a Laplace approximation, with the penalty acting as the prior). They describe uncertainty in the model's terms, not the luck of a game, and they do not cover what the model leaves out.")),
            tags$li(strong("Pokémon and Meta: "), "ratings and pair terms describe the teams that carried a Pokémon on the ladder; they are associations, not experiments. Strong players pick strong things.")),
          p(class = "text-muted", "The model sees species only: no items, moves, tera types, spreads or players. Suggestions are restricted to Pokémon that have shared a team sheet with every teammate, and the best of many noisy candidates is overrated on average."),
          p(class = "text-muted small mb-0", paste0("App data built ", m$built, "."))),
        card(card_header("Are the probabilities honest?"), plotOutput("pl_cal", height = "330px"),
             card_footer(class = "text-muted small", paste0(cap1(check_label(m)), " games in ten equal groups by predicted probability: points on the line mean that a 60% prediction wins 60% of the time. Each game is read from the side of the player that Showdown lists first; the model gives the same answer from either side.")))),
      layout_columns(col_widths = c(7, 5),
        card(card_header("Does each part of the model earn its place?"), plotOutput("pl_slopes", height = "220px"),
             card_footer(class = "text-muted small", paste0("A logistic regression of the ", check_label(m), " results on the three parts of the prediction. A slope near 1 means the part can be taken at face value; near 0, that it adds nothing new. Lines are 95% intervals.",
                                                             seat_text(s)))),
        card(card_header(paste0(cap1(check_label(m)), " log-loss of each combination of parts")),
             tags$table(class = "table table-sm", tags$tbody(lapply(seq_len(nrow(ll)), function(i)
               tags$tr(tags$td(cap1(part_label(ll$model[i]))), tags$td(strong(formatC(ll$valid_log_loss[i], format = "f", digits = 4))))))),
             card_footer(class = "text-muted small", "Lower is better. Each row keeps only the listed parts of the full model's prediction; the parts are not refitted."))))
  })
  output$pl_cal <- renderPlot(res = RES, plot_calibration(D()$calibration))
  output$pl_slopes <- renderPlot(res = RES, plot_slopes(D()$block_slopes, check_label(D()$meta)))
}

shinyApp(ui, server)
