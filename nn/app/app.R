# VGC team sheets: what the models from this project say about a matchup, a team, a Pokémon and the metagame.
#
#   shiny::runApp("nn/app")          # from the repository root (RStudio: open nn/app/app.R and press Run App)
#
# The Pokémon, Teams and Meta pages read small tables in nn/app/data/<regulation>/ (python -m vgcnn appdata).
# The Matchup, Team preview, My team and Replay pages ask the prediction engine (python -m vgcnn serve),
# which the app starts by itself when python and the saved models are available.  See nn/app/README.md.

source("R/helpers.R", local = TRUE, encoding = "UTF-8")
source("R/plots.R", local = TRUE, encoding = "UTF-8")

REGS <- regulations()
if (length(REGS) == 0) stop("no data in nn/app/data/: run `python -m vgcnn appdata --regulation 2026regf --out nn/outputs/2026regf`")
DEFAULT_REG <- if ("2026regf" %in% REGS) "2026regf" else REGS[1]
HAS_PLOTLY <- requireNamespace("plotly", quietly = TRUE)
onStop(engine_stop)

# team pickers: every match scores the same, so a search keeps the teams in order of games played
PICK_OPTS <- list(placeholder = "pick a popular team, or paste below",
                  score = I("function(search) { var s = this.getScoreFunction(search); return function(item) { return s(item) > 0 ? 1 : 0; }; }"))
card_plot <- function(title, id, height = "380px", note = NULL)
  card(card_header(title), plotOutput(id, height = height), if (!is.null(note)) card_footer(class = "text-muted small", note), full_screen = TRUE)
need_engine <- function(x, hint = "Paste the teams on the left and press the button.") {
  validate(need(!is.null(x), hint))
  validate(need(is.null(x$error), ""))                       # the message is shown once, at the top of the page
  x
}
`%||%` <- function(a, b) if (is.null(a)) b else a

ui <- page_navbar(
  title = "VGC team sheets", id = "nav", fillable = FALSE,
  theme = bs_theme(version = 5, primary = "#4682B4", secondary = "#FF8C00", base_font = font_collection("system-ui", "Segoe UI", "Helvetica", "Arial", "sans-serif")),
  header = tags$head(tags$style(HTML("
    .big-number { font-size: 3.2rem; font-weight: 600; line-height: 1; }
    textarea.form-control { font-family: ui-monospace, Consolas, monospace; font-size: 0.78rem; }
    .bar { height: 14px; border-radius: 7px; background: #FF8C00; overflow: hidden; }
    .bar > div { height: 100%; background: #4682B4; }
    .card-footer { background: transparent; }")),
    # a newly opened page starts at its top, not where the last one was scrolled to
    tags$script(HTML("$(document).on('shown.bs.tab', function() { var el = document.querySelector('.tab-pane.active'); while (el) { el.scrollTop = 0; el = el.parentElement; } window.scrollTo(0, 0); });"))),
  sidebar = sidebar(
    width = 330, title = NULL,
    if (length(REGS) > 1) selectInput("reg", "Regulation", setNames(REGS, reg_label(REGS)), DEFAULT_REG),
    selectizeInput("pick_a", "Your team", choices = NULL, options = PICK_OPTS),
    textAreaInput("team_a", NULL, rows = 9, placeholder = "Paste a Showdown export (teambuilder > Import/Export)"),
    selectizeInput("pick_b", "Opponent", choices = NULL, options = PICK_OPTS),
    textAreaInput("team_b", NULL, rows = 9, placeholder = "Paste the opponent's open team sheet"),
    accordion(open = FALSE, accordion_panel("Options",
      radioButtons("format", "Format", c("Best of three ladder" = "bo3", "Best of one ladder" = "bo1"), inline = FALSE),
      fluidRow(column(6, numericInput("elo_a", "Your Elo", NA, min = 900, max = 2200)),
               column(6, numericInput("elo_b", "Their Elo", NA, min = 900, max = 2200))),
      helpText("Elo is optional. With both filled in, the matchup page adds a second number that accounts for the players."))),
    actionButton("go", "Analyse matchup", class = "btn-primary"),
    uiOutput("engine_status")
  ),

  nav_panel("Matchup",
    uiOutput("matchup_head"),
    layout_columns(col_widths = c(7, 5),
      card_plot("Every pairing (your team in rows)", "pl_pairings", "560px",
                "% of HP your Pokémon's best move deals / % it takes back (damage calculator, most common spreads, no weather). Filled triangle: yours moves first; hollow: theirs does."),
      card(card_header("Why"), plotOutput("pl_blocks", height = "210px"), plotOutput("pl_summaries", height = "340px"),
           card_footer(class = "text-muted small", "From the regression member of the model, both seats averaged. Bars add up (in log-odds) to its prediction."))),
    layout_columns(col_widths = c(6, 6),
      card_plot("The Pokémon themselves", "pl_ratings", "330px",
                "What each Pokémon with its set adds beyond the matchup terms, according to the network member."),
      card_plot("Specific sets and species-against-species terms", "pl_columns", "330px",
                "The largest single terms of the regression member for this pairing."))),

  nav_panel("Team preview",
    uiOutput("preview_head"),
    layout_columns(col_widths = c(6, 6),
      card_plot("What they are likely to bring", "pl_bring_b", "330px"),
      card_plot("How they are likely to lead", "pl_leads_b", "330px")),
    layout_columns(col_widths = c(5, 7),
      card_plot("Which two to lead", "pl_lead_advice", "620px",
                "Circle: against their likely leads. Triangle: against their best reply to it. From a model fitted on the leads of every game (always visible, so unbiased): which species lead, and how the two leads match up against theirs in damage, speed and counters."),
      card_plot("Your lead (rows) against their most likely leads (columns)", "pl_lead_table", "620px", "Win probability points relative to an average lead choice on both sides.")),
    layout_columns(col_widths = c(6, 6),
      card_plot("Which of yours match up best into their likely four", "pl_backline", "330px",
                "Bars: the network's learned pairing value. Label: average damage dealt minus taken against their likely four, and the share of them it outspeeds. A matchup score, not a fitted effect on winning: the brought four are only revealed when they come in, so their effect on the result cannot be estimated without bias."),
      card_plot("What players with your team usually do", "pl_bring_a", "330px")),
    card_plot("Does the lead advice hold up?", "pl_lead_check", "300px",
              "Held-out games: each player's actual lead was ranked among their fifteen options by the advisor (against the opponent's predicted leads, not their actual ones), and their results compared with what the sheets alone predicted.")),

  nav_panel("My team",
    layout_columns(col_widths = c(6, 6),
      card(card_header("Against the field"),
           p("Your team against the most played teams of the recent period, each weighted by how often it is played."),
           actionButton("go_threats", "Run against the field", class = "btn-primary", width = "260px"), uiOutput("threat_head")),
      card(card_header("One change at a time"),
           p("Each slot swapped for a popular Pokémon, and each of your Pokémon given its other common sets, scored against the 60 most played teams. Takes up to a minute."),
           actionButton("go_improve", "Look for improvements", class = "btn-primary", width = "260px"), uiOutput("improve_head"))),
    layout_columns(col_widths = c(6, 6),
      card_plot("How your matchups are spread", "pl_threat_hist", "300px"),
      card_plot("Opposing Pokémon your matchups depend on", "pl_threat_mons", "420px")),
    card(card_header("Field teams, worst matchup first"), DTOutput("tb_threats", fill = FALSE)),
    layout_columns(col_widths = c(6, 6),
      card_plot("Best single changes", "pl_improve", "480px",
                "Suggestions come from sets that people actually play; a large gain from an unusual change deserves suspicion, since the model is least reliable away from common teams."),
      card(card_header("All changes tried"), DTOutput("tb_improve", fill = FALSE)))),

  nav_panel("Pokémon",
    layout_columns(col_widths = c(4, 8),
      card(selectizeInput("species", "Pokémon", choices = NULL), uiOutput("species_head")),
      card(card_header("Common sets"), DTOutput("tb_sets", fill = FALSE),
           card_footer(class = "text-muted small", "Rating: what the set adds beyond matchups in the network member (win probability points; 0 = an average team slot). Win rate is shrunk toward the Pokémon's own."))),
    layout_columns(col_widths = c(6, 6),
      card(card_header("What each choice is worth"),
           radioButtons("opt_field", NULL, c("Item" = "item", "Tera type" = "tera", "Move" = "move", "Ability" = "ability"), inline = TRUE),
           plotOutput("pl_options", height = "400px"),
           card_footer(class = "text-muted small", "In brackets: share of its sets with the option. From the regression member: the option's own term plus its combination with the species. An association among people who chose it, not an experiment.")),
      card_plot("Partners", "pl_partners", "450px", "Among its 40 most common teammates, the ones it is paired with most above chance.")),
    layout_columns(col_widths = c(6, 6),
      card_plot("Best and worst opposing Pokémon", "pl_matchups", "450px",
                "The regression member's species-against-species term. Label: its side's raw win rate and the number of meetings."),
      card_plot("Over the season", "pl_usage_one", "450px")),
    card(card_header("Most played teams with it"), DTOutput("tb_species_teams", fill = FALSE))),

  nav_panel("Teams",
    card(card_header("Most played teams"), DTOutput("tb_teams", fill = FALSE),
         card_footer(class = "text-muted small", "A team is six species; the sheet shown is its most common one. 'Against the field' is the model's win probability for that sheet against the most played recent teams, both seats averaged. Click a row for the sheet.")),
    uiOutput("team_detail")),

  nav_panel("Meta",
    card(card_header("Strength and usage"),
         if (HAS_PLOTLY) plotly::plotlyOutput("pl_tier", height = "520px") else plotOutput("pl_tier_static", height = "520px"),
         card_footer(class = "text-muted small", "Rating: model 1's additive rating of the species (win probability points per team slot, 0 = average), with a 90% bootstrap interval in the hover text. Pokémon with 2,000+ team slots.")),
    layout_columns(col_widths = c(7, 5),
      card(card_header("Archetype against archetype"),
           radioButtons("arch_col", NULL, c("Observed win rate" = "win", "Predicted from the sheets (recent games)" = "predicted_recent"), inline = TRUE),
           plotOutput("pl_arch", height = "470px"),
           card_footer(class = "text-muted small", "Row's win rate (%) against column. Archetype = the weather a team sets, if any, and its speed control. Cells with under 200 games are left blank.")),
      card(card_header("Archetypes"), DTOutput("tb_arch", fill = FALSE))),
    layout_columns(col_widths = c(6, 6),
      card_plot("Rising and falling", "pl_movers", "400px"),
      card_plot("Lead pairs that do better or worse than their teams", "pl_lead_pairs", "520px",
                "Pairs led together 500+ times. Leads are always visible, so this is not affected by the reveal problem.")),
    card(card_header("Who is used with whom"),
         if (HAS_PLOTLY) plotly::plotlyOutput("pl_map", height = "560px") else plotOutput("pl_map_static", height = "560px"),
         card_footer(class = "text-muted small", "Each point is a Pokémon; those that share teams sit close together (t-SNE of co-occurrence). Size = usage, colour = rating."))),

  nav_panel("Replay",
    card(card_header("Win probability turn by turn"),
         p("Paste the address of a Showdown replay with open team sheets (or the replay's log). The turn model reads the state at the start of each turn: who is on the field, HP, status, boosts, weather, Tailwind and so on."),
         textInput("replay_url", NULL, placeholder = "https://replay.pokemonshowdown.com/gen9vgc2026regfbo3-...", width = "100%"),
         textAreaInput("replay_log", NULL, rows = 3, placeholder = "...or paste the log text here", width = "100%"),
         actionButton("go_replay", "Analyse replay", class = "btn-primary", width = "200px")),
    uiOutput("replay_head"),
    card(plotOutput("pl_replay", height = "430px"), DTOutput("tb_replay", fill = FALSE))),

  nav_panel("About", uiOutput("about"))
)

server <- function(input, output, session) {
  reg <- reactive(input$reg %||% DEFAULT_REG)
  D <- reactive(load_reg(reg()))
  rv <- reactiveValues(matchup = NULL, threats = NULL, improve = NULL, replay = NULL, engine = "checking")

  # ---- engine status (the app starts it when it can)
  observe({
    rv$engine <- engine_start(reg())
  })
  health <- reactivePoll(4000, session, function() Sys.time(), engine_health)
  output$engine_status <- renderUI({
    h <- health()
    if (!is.null(h)) return(div(class = "small text-success mt-2", paste0("Engine ready (", reg_label(h$regulation), ")")))
    if (identical(rv$engine, "starting") && !engine_alive())
      return(div(class = "small text-danger mt-2", paste0("The prediction engine stopped. ", engine_log_tail(), " The Pokémon, Teams and Meta pages work without it.")))
    msg <- switch(rv$engine, starting = "Starting the prediction engine… (about 15 seconds; up to a minute or two the first time)", running = "Engine ready",
                  paste0("Live predictions are off: ", rv$engine, ". The Pokémon, Teams and Meta pages work without it."))
    div(class = "small text-muted mt-2", msg)
  })

  # ---- team pickers
  observeEvent(D(), {
    t <- D()$teams
    ch <- setNames(t$rank, paste0("#", t$rank, "  ", t$team, "  (", scales::comma(t$games), " games)"))
    # in the browser, so that a search keeps the teams in order of games played
    updateSelectizeInput(session, "pick_a", choices = c("", ch), selected = "", server = FALSE)
    updateSelectizeInput(session, "pick_b", choices = c("", ch), selected = "", server = FALSE)
    sp <- D()$species |> filter(slots >= 1000) |> arrange(species)
    updateSelectizeInput(session, "species", choices = setNames(sp$species_id, sp$species),
                         selected = (D()$species |> slice_max(slots, n = 1))$species_id, server = TRUE)
  })
  paste_of <- function(rank) { t <- D()$teams; t$paste[match(as.integer(rank), t$rank)] }
  observeEvent(input$pick_a, if (nzchar(input$pick_a %||% "")) updateTextAreaInput(session, "team_a", value = paste_of(input$pick_a)))
  observeEvent(input$pick_b, if (nzchar(input$pick_b %||% "")) updateTextAreaInput(session, "team_b", value = paste_of(input$pick_b)))
  fmt <- reactive({
    g <- D()$meta$side_groups
    w <- if (identical(input$format, "bo1")) g[grepl("/ladder$", g) & !grepl("bo3", g)][1] else g[grepl("bo3/ladder$", g)][1]
    if (is.na(w)) NULL else w
  })

  # ---- matchup
  observeEvent(input$go, {
    if (!nzchar(trimws(input$team_a)) || !nzchar(trimws(input$team_b))) {
      rv$matchup <- list(error = "Both teams are needed: paste them on the left, or pick two popular teams."); return()
    }
    withProgress(message = "Asking the models…", value = 0.5, {
      rv$matchup <- engine_post("/matchup", list(a = input$team_a, b = input$team_b, format = fmt(),
                                                 elo_a = if (is.na(input$elo_a)) NULL else input$elo_a,
                                                 elo_b = if (is.na(input$elo_b)) NULL else input$elo_b))
    })
  })
  M <- reactive(need_engine(rv$matchup))
  output$matchup_head <- renderUI({
    m <- rv$matchup
    if (is.null(m)) return(card(card_body(
      h4("How likely is your team to beat theirs?"),
      p("Paste two team sheets on the left (or pick two popular teams) and press ", strong("Analyse matchup"), "."),
      p(class = "text-muted", "The number comes from the final model of this project: a regression, boosted trees and a neural network that read both open team sheets, combined. It knows nothing about the players unless you add their Elo. From the sheets alone it is right about ",
        pct(D()$meta$accuracy, 0), " of the time on held-out games, so most pairings come out between 40% and 60%."))))
    if (!is.null(m$error)) return(card(card_body(class = "text-danger", m$error)))
    mem <- m$members
    layout_columns(col_widths = c(5, 7),
      card(card_body(
        div(class = "text-muted", "Your chance of winning, from the sheets"),
        div(class = "big-number", style = paste0("color:", if (m$p >= 0.5) "#4682B4" else "#FF8C00"), pct(m$p)),
        div(class = "bar my-2", div(style = paste0("width:", round(100 * m$p, 1), "%"))),
        p(verdict(m$p)),
        if (!is.null(m$p_with_elo)) p(strong(pct(m$p_with_elo)), " once the two Elo ratings are taken into account."),
        p(class = "text-muted small", paste0("Moving first in the pairing order shifts it between ", pct(min(m$p_seat_a, m$p_seat_b)), " and ",
                                             pct(max(m$p_seat_a, m$p_seat_b)), " (player 1 or 2); the number above averages the two.")))),
      card(card_body(
        div(class = "text-muted", "The three members of the model"),
        tags$table(class = "table table-sm mb-1", tags$tbody(lapply(seq_len(nrow(mem)), function(i)
          tags$tr(tags$td(c(ridge = "Regression (ridge)", trees = "Boosted trees", network = "Neural network")[[mem$member[i]]]),
                  tags$td(strong(pct(mem$p[i]))), tags$td(class = "text-muted", paste0("weight ", formatC(mem$weight[i], format = "f", digits = 2))))))),
        p(class = "small mb-1", strong("Field: "), paste0("weather ", m$field$weather, ", terrain ", m$field$terrain,
          " (whose setter is slower decides when both sides set one).")),
        if (length(m$notes)) div(class = "small text-warning", lapply(m$notes, function(n) div(n))))))
  })
  output$pl_pairings <- renderPlot(res = RES, plot_pairings(M()$pairings, M()$team_a, M()$team_b))
  output$pl_blocks <- renderPlot(res = RES, {
    b <- M()$ridge_blocks |> filter(block != "format") |> mutate(label = unname(BLOCK_LABEL[block]))
    plot_contrib(b, "label", top = 6)
  })
  output$pl_summaries <- renderPlot(res = RES, plot_contrib(M()$summaries |> mutate(label = summary_label(summary)), "label", top = 8,
                                                 title = "Largest matchup summaries"))
  output$pl_ratings <- renderPlot(res = RES, plot_ratings(M()$ratings))
  output$pl_columns <- renderPlot(res = RES, {
    cl <- M()$ridge_columns |> mutate(label = paste0(label, ifelse(value < 0 & block != "cross-team pairs", "  (theirs)", "")))
    plot_contrib(cl, "label", top = 12)
  })

  # ---- team preview
  PV <- reactive(M()$preview)
  output$preview_head <- renderUI({
    m <- rv$matchup
    if (is.null(m) || !is.null(m$error)) return(card(card_body(
      h4("Which four, and which two first?"),
      p("Paste both teams on the left and press ", strong("Analyse matchup"), ". This page then shows what the opponent is likely to bring and lead, and how each of your fifteen possible leads fares against that."),
      if (!is.null(m$error)) p(class = "text-danger", m$error))))
    adv <- m$preview$lead_advice
    if (is.null(adv)) return(NULL)
    best <- adv[1, ]; safe <- adv[which.max(adv$worst_case), ]
    theirs <- m$preview$leads |> filter(side == "B") |> slice_max(p, n = 1)
    card(card_body(
      p(strong("Suggested lead: "), best$pair, paste0(" (", pp(lo_to_pts(best$expected)), " against their likely leads)."),
        if (safe$pair != best$pair) paste0(" Safest against their best reply: ", safe$pair, "."),
        paste0(" Their single most likely lead is ", theirs$pair, " (", pct(theirs$p, 0), ").")),
      p(class = "text-muted small mb-0", "Players choose the predicted four exactly about ", pct(D()$meta$bring$exact, 0), " of the time and the predicted lead ",
        pct(D()$meta$bring$lead_exact, 0), " (always picking the most brought species gets ", pct(D()$meta$bring$baseline, 0), " and ", pct(D()$meta$bring$lead_baseline, 0),
        "), so read the bars as tendencies, not certainties.")))
  })
  output$pl_bring_b <- renderPlot(res = RES, plot_bring(PV()$members, "B", NULL))
  output$pl_bring_a <- renderPlot(res = RES, plot_bring(PV()$members, "A", NULL))
  output$pl_leads_b <- renderPlot(res = RES, plot_lead_pairs_pred(PV()$leads, "B", NULL))
  output$pl_lead_advice <- renderPlot(res = RES, { validate(need(!is.null(PV()$lead_advice), "No lead model saved for this regulation.")); plot_lead_advice(PV()$lead_advice) })
  output$pl_lead_table <- renderPlot(res = RES, { validate(need(!is.null(PV()$lead_table), "No lead model saved for this regulation.")); plot_lead_table(PV()$lead_table) })
  output$pl_backline <- renderPlot(res = RES, plot_backline(PV()$matchup_into_their_four))
  output$pl_lead_check <- renderPlot(res = RES, { validate(need(!is.null(D()$lead_check), "Not computed for this regulation yet.")); plot_lead_check(D()$lead_check) })

  # ---- my team
  observeEvent(input$go_threats, {
    if (!nzchar(trimws(input$team_a))) { rv$threats <- list(error = "Paste your team on the left first."); return() }
    withProgress(message = "Playing the field…", value = 0.5, rv$threats <- engine_post("/threats", list(a = input$team_a, format = fmt())))
  })
  observeEvent(input$go_improve, {
    if (!nzchar(trimws(input$team_a))) { rv$improve <- list(error = "Paste your team on the left first."); return() }
    withProgress(message = "Trying one change at a time… (up to a minute)", value = 0.5,
                 rv$improve <- engine_post("/improve", list(a = input$team_a, format = fmt())))
  })
  TH <- reactive(need_engine(rv$threats)); IM <- reactive(need_engine(rv$improve))
  output$threat_head <- renderUI({
    t <- rv$threats; if (is.null(t)) return(NULL)
    if (!is.null(t$error)) return(div(class = "text-danger mt-2", t$error))
    worst <- t$teams |> slice_min(p, n = 1)
    div(class = "mt-3", div(class = "big-number", style = "color:#4682B4", pct(t$overall)),
        p("average win probability against the field. Toughest common matchup: ", strong(worst$team), " (", pct(worst$p), ")."))
  })
  output$improve_head <- renderUI({
    v <- rv$improve; if (is.null(v)) return(NULL)
    if (!is.null(v$error)) return(div(class = "text-danger mt-2", v$error))
    b <- v$variants[1, ]
    div(class = "mt-3", p("Current team: ", strong(pct(v$current$p)), " against the ", v$field, " most played teams. Best single change: ",
                          strong(if (b$kind == "swap") paste0(b$out, " → ", b$`in`) else paste0(b$out, " with ", b$detail)), " (", pp(b$gain), ")."))
  })
  output$pl_threat_hist <- renderPlot(res = RES, plot_threat_hist(TH()$teams, TH()$overall))
  output$pl_threat_mons <- renderPlot(res = RES, plot_threat_mons(TH()$by_pokemon, TH()$overall))
  output$tb_threats <- renderDT({
    t <- TH()$teams |> arrange(p) |> transmute(`Field rank` = rank, Team = team, Archetype = archetype, Games = games, `Your win probability` = p)
    datatable(t, rownames = FALSE, options = list(pageLength = 10, dom = "ftp")) |> formatPercentage("Your win probability", 1)
  })
  output$pl_improve <- renderPlot(res = RES, plot_improve(IM()$variants))
  output$tb_improve <- renderDT({
    v <- IM()$variants |> transmute(Change = ifelse(kind == "swap", "Pokémon", "Set"), Out = out, In = `in`, Set = detail, Gain = 100 * gain, `Worst tenth` = 100 * worst_gain)
    datatable(v, rownames = FALSE, options = list(pageLength = 8, dom = "ftp")) |> formatRound(c("Gain", "Worst tenth"), 1)
  })

  # ---- Pokémon
  SP <- reactive({ req(input$species); D()$species |> filter(species_id == input$species) })
  output$species_head <- renderUI({
    s <- SP(); req(nrow(s) == 1)
    tagList(h3(s$species), type_chip(c(s$type1, s$type2)),
      tags$table(class = "table table-sm mt-3", tags$tbody(
        tags$tr(tags$td("On teams"), tags$td(strong(pct(s$usage)), span(class = "text-muted", paste0("  recently ", pct(s$usage_recent))))),
        tags$tr(tags$td("Win rate of its teams"), tags$td(strong(pct(s$win)), span(class = "text-muted", paste0("  (", pct(s$win_lo), " to ", pct(s$win_hi), ")")))),
        tags$tr(tags$td("Rating (model 1)"), tags$td(strong(pp(lo_to_pts(s$rating))), span(class = "text-muted", paste0("  (", pp(lo_to_pts(s$rating_lo)), " to ", pp(lo_to_pts(s$rating_hi)), ")")))),
        tags$tr(tags$td("Rating beyond matchups"), tags$td(strong(pp(lo_to_pts(s$rating_beyond))))),
        tags$tr(tags$td("Brought when on the team"), tags$td(strong(pct(s$bring_rate, 0)))),
        tags$tr(tags$td("Leads when on the team"), tags$td(strong(pct(s$lead_rate, 0)))),
        tags$tr(tags$td("Win rate when it leads"), tags$td(strong(pct(s$win_led)), span(class = "text-muted", paste0("  vs ", pct(s$win_not_led), " when it does not")))))),
      p(class = "text-muted small", "Ratings are per team slot, in win probability points from an even game. Brackets are 90% intervals."))
  })
  output$tb_sets <- renderDT({
    s <- D()$sets |> filter(species_id == input$species) |> arrange(desc(slots)) |>
      transmute(Item = item, Ability = ability, Moves = moves, Tera = tera, Share = share, `Win rate` = win_shrunk, Rating = 100 * lo_to_pts(rating))
    datatable(s, rownames = FALSE, options = list(pageLength = 6, dom = "tp")) |> formatPercentage(c("Share", "Win rate"), 1) |> formatRound("Rating", 1)
  })
  output$pl_options <- renderPlot(res = RES, plot_options(D()$options |> filter(species_id == input$species), input$opt_field))
  output$pl_partners <- renderPlot(res = RES, plot_partners(D()$partners |> filter(a == input$species)))
  output$pl_matchups <- renderPlot(res = RES, plot_matchups(D()$matchups |> filter(a == input$species)))
  output$pl_usage_one <- renderPlot(res = RES, plot_usage_one(D()$usage_time |> filter(species_id == input$species), SP()$species))
  output$tb_species_teams <- renderDT({
    t <- D()$teams |> filter(str_detect(paste0("|", key, "|"), fixed(paste0("|", input$species, "|")))) |> team_table()
    datatable(t, rownames = FALSE, options = list(pageLength = 6, dom = "tp")) |> team_format()
  })
  team_table <- function(t) {
    t <- t |> transmute(Rank = rank, Team = team, Archetype = archetype, Games = games, `Win rate` = win,
                        `Against the field` = if ("field_win" %in% names(t)) field_win else NA_real_, `Share now` = share_recent)
    if (all(is.na(t$`Against the field`))) t$`Against the field` <- NULL
    t
  }
  team_format <- function(d) {
    cols <- intersect(c("Win rate", "Against the field", "Share now"), names(d$x$data))
    formatPercentage(d, cols, 1)
  }

  # ---- teams
  output$tb_teams <- renderDT(datatable(team_table(D()$teams), rownames = FALSE, selection = "single",
                                        options = list(pageLength = 12, dom = "ftp")) |> team_format())
  output$team_detail <- renderUI({
    i <- input$tb_teams_rows_selected; req(length(i) == 1)
    t <- D()$teams[i, ]
    card(card_header(paste0("#", t$rank, "  ", t$team)),
         p(paste0(scales::comma(t$games), " games, won ", pct(t$win), " (", pct(t$win_lo), " to ", pct(t$win_hi), "). ",
                  "This exact sheet is ", pct(t$sheet_share, 0), " of them.")),
         tags$pre(style = "font-size:0.8rem", t$paste),
         div(actionButton("use_a", "Use as my team", class = "btn-outline-primary btn-sm"),
             actionButton("use_b", "Use as the opponent", class = "btn-outline-secondary btn-sm")))
  })
  observeEvent(input$use_a, { i <- input$tb_teams_rows_selected; req(i); updateTextAreaInput(session, "team_a", value = D()$teams$paste[i]) })
  observeEvent(input$use_b, { i <- input$tb_teams_rows_selected; req(i); updateTextAreaInput(session, "team_b", value = D()$teams$paste[i]) })

  # ---- meta
  tier_plot <- reactive({
    s <- D()$species |> filter(slots >= 2000, !is.na(rating)) |>
      mutate(pts = 100 * lo_to_pts(rating), text = paste0(species, "<br>on ", pct(usage), " of teams<br>win rate ", pct(win),
                                                           "<br>rating ", pp(lo_to_pts(rating)), " (", pp(lo_to_pts(rating_lo)), " to ", pp(lo_to_pts(rating_hi)), ")"))
    ggplot(s, aes(usage, pts, text = text)) + geom_hline(yintercept = 0, colour = "grey60") +
      geom_vline(xintercept = median(s$usage), colour = "grey80", linetype = "dashed") +
      geom_point(aes(colour = type1, size = usage), alpha = 0.85) +
      geom_text(data = bind_rows(slice_max(s, usage, n = 28), slice_max(s, pts, n = 8), slice_min(s, pts, n = 5)) |> distinct(),
                aes(label = species), size = 3, vjust = -1.2, colour = "grey25") +
      scale_x_log10(labels = scales::percent) + scale_colour_manual(values = TYPE_COL, name = NULL) + scale_size_continuous(guide = "none", range = c(2, 9)) +
      labs(x = "share of teams (log scale)", y = "rating (win probability points per slot)") + theme(legend.position = "none")
  })
  if (HAS_PLOTLY) {
    output$pl_tier <- plotly::renderPlotly(plotly::ggplotly(tier_plot(), tooltip = "text"))
    output$pl_map <- plotly::renderPlotly(plotly::ggplotly(map_plot(), tooltip = "text"))
  } else {
    output$pl_tier_static <- renderPlot(res = RES, tier_plot() + ggrepel::geom_text_repel(aes(label = species), size = 3, max.overlaps = 15))
    output$pl_map_static <- renderPlot(res = RES, map_plot() + ggrepel::geom_text_repel(aes(label = species), size = 3, max.overlaps = 20))
  }
  map_plot <- reactive({
    m <- D()$map_species; validate(need(!is.null(m), "No map for this regulation."))
    m <- m |> mutate(pts = 100 * lo_to_pts(rating), text = paste0(species, "<br>on ", pct(usage), " of teams<br>rating ", pp(lo_to_pts(rating))))
    ggplot(m, aes(x, y, text = text)) + geom_point(aes(size = usage, colour = pts), alpha = 0.9) +
      geom_text(data = slice_max(m, usage, n = 45), aes(label = species), size = 2.9, vjust = -1.1, colour = "grey25") +
      scale_colour_gradient2(low = ORANGE, mid = "grey80", high = BLUE, midpoint = 0, name = "rating") + scale_size_continuous(guide = "none", range = c(2, 10)) +
      theme_void()
  })
  output$pl_arch <- renderPlot(res = RES, plot_archetypes(D()$archetype_matrix, input$arch_col))
  output$tb_arch <- renderDT(datatable(D()$archetypes |> transmute(Archetype = archetype, `Share of teams` = share, `Share now` = share_recent, `Win rate` = win),
                                       rownames = FALSE, options = list(dom = "t", pageLength = 20)) |> formatPercentage(2:4, 1))
  output$pl_movers <- renderPlot(res = RES, plot_movers(D()$usage_time))
  output$pl_lead_pairs <- renderPlot(res = RES, plot_lead_pairs(D()$lead_pairs))

  # ---- replay
  observeEvent(input$go_replay, {
    log <- trimws(input$replay_log %||% ""); id <- "replay"
    if (!nzchar(log)) {
      u <- trimws(input$replay_url %||% "")
      if (!nzchar(u)) { rv$replay <- list(error = "Paste a replay address or a log."); return() }
      if (!grepl("^https?://", u)) u <- paste0("https://replay.pokemonshowdown.com/", u)
      u <- sub("[?#].*$", "", sub("\\.(log|json)$", "", u)); id <- basename(u)
      log <- tryCatch(httr2::request(paste0(u, ".log")) |> httr2::req_timeout(20) |> httr2::req_perform() |> httr2::resp_body_string(),
                      error = function(e) NULL)
      if (is.null(log)) { rv$replay <- list(error = "Could not download that replay. Check the address, or paste the log text instead."); return() }
    }
    withProgress(message = "Reading the replay…", value = 0.5, rv$replay <- engine_post("/replay", list(log = log, id = id)))
  })
  RP <- reactive(need_engine(rv$replay, "Paste a replay address or its log above and press Analyse replay."))
  output$replay_head <- renderUI({
    r <- rv$replay; if (is.null(r)) return(NULL)
    if (!is.null(r$error)) return(card(card_body(class = "text-danger", r$error)))
    big <- r$turns |> filter(turn > 0, turn < max(turn) | !(p %in% c(0, 1))) |> slice_max(abs(swing), n = 1, with_ties = FALSE)
    card(card_body(p(strong(r$p1), " against ", strong(r$p2), ". From the sheets alone ", r$p1, " had ", strong(pct(r$turns$p[1])), ". ",
                     if (!is.null(r$winner)) paste0(if (r$winner == "p1") r$p1 else r$p2, " won. "),
                     if (nrow(big) == 1) paste0("Largest swing before the end: ", pp(big$swing), " for ", r$p1, " going into turn ", big$turn,
                                                if (nzchar(big$what)) paste0(" (", big$what, ")"), ".")),
                   if (!isTRUE(r$in_regulation)) p(class = "text-warning small", "This replay is from another format than the model was fitted on; treat the curve as rough.")))
  })
  output$pl_replay <- renderPlot(res = RES, plot_replay(RP()$turns, RP()$p1, RP()$p2))
  output$tb_replay <- renderDT(datatable(RP()$turns |> transmute(Turn = turn, `P(player 1 wins)` = p, Change = 100 * swing, `What happened just before` = what),
                                         rownames = FALSE, options = list(dom = "tp", pageLength = 8)) |> formatPercentage(2, 1) |> formatRound("Change", 1))

  # ---- about
  output$about <- renderUI({
    m <- D()$meta
    tagList(
      layout_columns(col_widths = c(7, 5),
        card(card_header("What this is"),
          p("An independent-study project (Duke Statistical Science) on predicting competitive Pokémon doubles (VGC) from open team sheets. This app puts its models in front of players."),
          p(paste0("Data: ", scales::comma(m$games), " ", reg_label(m$regulation), " games from Pokémon Showdown with open team sheets (", m$from, " to ", m$to,
                   "), from the VGC-Bench replay collection. Models were fitted on the earliest 80% and checked on the latest 10%.")),
          tags$ul(
            tags$li(strong("Matchup: "), paste0("the final model reads both sheets (species, item, ability, moves, tera type) and is right ", pct(m$accuracy), " of the time on held-out games (log-loss ",
                    formatC(m$logloss, format = "f", digits = 3), "; a coin flip is 0.693). Knowing the players' Elo raises that to about ", pct(m$accuracy_players, 0), ". Nine in ten predictions fall between ",
                    pct(m$p05, 0), " and ", pct(m$p95, 0), ".")),
            tags$li(strong("Team preview: "), "which Pokémon are brought and led is predicted from both sheets. Lead advice comes from a model of the result given both leads, which are always visible. The brought four are only seen once they come in, and the side that reveals fewer usually won, so no claim is made about which four wins more."),
            tags$li(strong("Pokémon and Meta: "), "ratings are per team slot and describe the teams that carry a Pokémon; they are associations in ladder play, not experiments."),
            tags$li(strong("Replay: "), "a separate model of the state at the start of each turn (about 80% accurate by turn 7).")),
          p(class = "text-muted", "Team-building suggestions search among sets people actually use. A model that is 57% accurate cannot tell you what wins; it can tell you what the sheets of winning teams had in common.")),
        card(card_header("Are the probabilities honest?"), plotOutput("pl_cal", height = "330px"),
             card_footer(class = "text-muted small", "Held-out games grouped by the predicted probability: points on the line mean that a 60% prediction wins 60% of the time."))),
      card(card_header("Running the live pages"),
        p("The Matchup, Team preview, My team and Replay pages need the prediction engine, a small Python service. The app starts it by itself when it finds python and the saved models in ", code("nn/outputs/<regulation>/"), ". To start it by hand, from the repository root:"),
        tags$pre("python -m vgcnn serve --regulation 2026regf --out nn/outputs/2026regf"),
        p(class = "text-muted small mb-0", "Set VGC_PYTHON to the python to use, VGC_ENGINE_URL if the engine runs elsewhere, VGC_ENGINE_AUTOSTART=0 to stop the app from starting it.")))
  })
  output$pl_cal <- renderPlot(res = RES, plot_calibration(D()$calibration))
}

shinyApp(ui, server)
