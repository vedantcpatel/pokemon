# Changes to the app

## 2026-11-27: review before the Figure 8 screenshot

Every page was driven in a headless browser on the Regulation F data built on 13 November 2026, at 1280, 1500
and 1600 px wide, before and after these changes. Each change below fixes something seen there or in the code.
The engine's numbers are unchanged; one engine function now also returns a name list (item 6).

### Wrong or misleading statements

1. **Mirror pairings.** A Pokémon on both teams (Incineroar against Incineroar) was drawn as a dot and counted
   among the pairings "seen too rarely", although it can never have a matchup term: the matchup terms are
   skew-symmetric, so a mirror has none (manuscript, model definition: "$\Delta$ is skew-symmetric"; the engine
   drops `ua == vb`). Such a cell now shows `=`, the card's note explains it, and "Terms in play" counts mirrors
   separately. Team #1 against team #9 has five.
2. **The About page's log-loss table** labelled its rows "species strength, + teammate synergy, + matchups, all
   three", which reads as a running total. The third row is strength + matchup parts without the teammate part
   (`build_data.R`), so on the 13 November data the table seemed to say that adding the matchup terms made
   predictions worse (0.6852 to 0.6901). The rows now use the paper's names (strength part; strength + teammate
   parts; strength + matchup parts; all three parts), and a note says that the parts are not refitted.
   `build_data.R` writes the new names; the app also relabels data built before this change.
3. **The calibration chart** sized its points by the number of games in each group. The groups are deciles
   (3,556 or 3,555 games), so a one-game difference showed as the largest against the smallest point. The points
   are now one size. The axes said "player 1"; they now say "predicted chance of winning" and the note says that
   each game is read from the side of the player Showdown lists first, as the manuscript's "Orientation"
   paragraph does.
4. **The Meta heat map's note** said that every blank cell was a pair seen too rarely; the diagonal is blank too.
5. **The team pickers** kept naming a team after the box under them had been edited, cleared or filled from the
   Build or Teams page, so the sidebar could name one team while another was scored. A picker now returns to its
   placeholder once its box no longer holds the picked team, and "Use as my team / the opponent" on the Teams
   page sets the picker to that team.
6. **"Highest rated complete team: … against the opponent"** now names the opponent and, for a partial one,
   says that its open slots are filled from the field, as the "Best next pick" line already did.

### Information added where a claim needed it

7. The "Best next pick" and "Best single change" lines now say how often the suggested Pokémon has shared a team
   sheet with each member of the team ("at least once", "at least 159 times"), the "Seen with your team"
   column put into words. The table's note already says that a high score from a handful of sheets deserves
   suspicion; the headline now shows the count next to the claim.
8. The block-slope card now reports the regression's intercept, the advantage of the player listed first, with
   its interval. It backs the Matchup page's statement that the number is the same from either seat
   (test games: −0.003, 95% interval −0.024 to +0.018).
9. "On teams" in the candidates table has two decimals: at one decimal every rare candidate read 0.0%.
10. "Largest pair terms" explains Low and High; the map's colour legend gives its unit (points).
11. On the Pokémon page, a Pokémon on none of the 300 most played teams now gets that sentence instead of
    "No data available in table".

### Layout and legibility

12. Result cards (Matchup, Build, My team) stay hidden until there is a result. Before, a first visit showed
    five to seven large empty cards repeating "Paste the teams on the left and press the button".
13. Matchup: the "Why" card held a "largest teammate terms" chart that repeated most of the "Largest single
    terms" card beside it. "Why" now holds the three parts and the largest single terms; the strengths chart
    runs full width below.
14. Below 1400 px of window width, the two side-by-side pairs of cards on Matchup and Meta (a grid of names
    beside a chart or table) now sit one above the other. At 1280 px the opponent's names ran into each other
    and the pair-terms table hid two of its columns. bslib before 0.6.0 has no `breakpoints()`; there the
    cards stay side by side as before.
15. The opponent's names in the pairing grid are slanted, so long names in narrow columns no longer overlap.
16. Meta: the strength-and-usage chart and the map label a name only where it does not overlap one already
    placed (most used first); the rest are in the hover text, as the notes now say. The dashed line (the median
    usage) is explained. The map no longer clips names at its edge.
17. Axis titles cut off at 1500 px were shortened ("points beyond the two strengths", "points against teams
    with it, vs. your average"), and long bar labels on the Matchup page wrap.
18. Warnings under a result (a name not in the model, scored as a rare Pokémon) used Bootstrap's `text-warning`
    (#ffc107), a contrast of 1.6:1 on white, below the 4.5:1 that WCAG 2.1 asks of text. They now use
    `text-warning-emphasis` (rendered as #644a10 in the test browser, 8.3:1).
19. A space before full stops after bold text ("Analyse matchup .") is gone.
20. About: the "Rebuilding the app's data" card (shell commands and script settings) is gone from the public
    page; the commands are in this README, and the build date is now one line under "What this is".

### Not changed, and why

* **No filter for rarely seen candidates.** On the 13 November data, Golem (104 team sheets) tops several
  suggestions. That data was fitted with a strength penalty of 0.0001 (its `meta.json`); the paper's fit
  selected 0.001 (`selected_penalties.csv`), and in the paper's outputs Golem ranks 82nd of 334 as a first pick
  (`roster_first_picks.csv`). The rebuild uses the paper's penalties, so the suggestions are worth rechecking
  after it, before anything is added.
* Model, engine computations, defaults (support filter, field, draws) and page names are as the paper
  describes them.
