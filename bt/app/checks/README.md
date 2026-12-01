# Checks for the app (bt/app)

Simulated games with planted effects, a fit of `model.qmd`'s ridge stage on them, and tests of the engine and
the app. Scripts expect a scratch copy of the repository in its layout before the move to `bt/` (`pokemon.Rproj`,
`analysis/`, `app_bt/`): the commands below build one, with the app copied in as `app_bt/`. In a folder without
`bt/`, `build_data.R` and the model files use those old places.

```bash
R=/tmp/bt_sim; mkdir -p $R/analysis; touch $R/pokemon.Rproj; cp -r bt/app $R/app_bt     # from the repository root
Rscript bt/app/checks/simulate_meta_games.R $R 60000 11 0.25 0.35     # games with repeated teams and rare species
# fit: run model.qmd's code up to (not including) the Firth fit, from $R/analysis  (the steps of the roster tool's checks/run_scenario.sh)
(cd $R && Rscript app_bt/build_data.R)
(cd $R/analysis && Rscript ../app_bt/checks/engine_checks.R [purled roster.qmd])   # engine = the fit; engine = roster.qmd
(cd $R/analysis && Rscript ../app_bt/checks/truth_check.R)                         # pick scores against planted truth
(cd $R/analysis && Rscript ../app_bt/checks/rules_check.R)                         # restricted rule, awkward pastes
(cd $R/app_bt && Rscript -e 'shiny::runApp(".", port = 8791)' &)                   # then, with node and playwright:
node bt/app/checks/drive_app.js http://127.0.0.1:8791 /tmp/shots                   # every page, screenshots, failed outputs
```

`drive_app.js` uses the simulator's species names (`Mon04`, ...), so it only fits the simulated data.
`drive_app_regf.js` does the same on the Regulation F data, with real species names and popular teams.
On the machine where these were written it reported no failed outputs; the only browser errors were a missing
DataTables stylesheet and a plotly helper script, both from that machine's system copies of DT and plotly.
