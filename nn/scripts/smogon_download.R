# Download Smogon's monthly usage statistics ("chaos" JSON) for the four regulations and the
# Scarlet/Violet dex page of every species in nn/data/reference/smogon_dex_slugs.txt, then pull the
# written analyses out of the dex pages into dex_strategies.json.  About 15 minutes and 1 GB.
#
#   Rscript nn/scripts/smogon_download.R <folder>
#
# The matchup study reads <folder>/chaos/ and the relations in nn/data/reference/smogon_text_relations.csv
# (labelled from dex_strategies.json; see nn/src/vgcnn/dex_text.py).
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1] else "nn/smogon"
dir.create(file.path(out, "chaos"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(out, "dex"), showWarnings = FALSE, recursive = TRUE)
log <- file(file.path(out, "download_log.txt"), open = "a")
say <- function(...) { cat(..., "\n", file = log); flush(log) }
get <- function(url, dest) {
  if (file.exists(dest) && file.size(dest) > 1000) return(invisible(TRUE))
  ok <- tryCatch({ download.file(url, dest, mode = "wb", quiet = TRUE); TRUE },
                 error = function(e) { say("FAIL", url, conditionMessage(e)); FALSE })
  if (ok) say("ok", url, file.size(dest))
  Sys.sleep(1)
  invisible(ok)
}
months <- list("gen9vgc2026regf" = c("2025-11", "2025-12", "2026-01", "2026-02", "2026-03"),
               "gen9vgc2025regg" = c("2024-12", "2025-01", "2025-02", "2025-03", "2025-04"),
               "gen9vgc2025regh" = c("2025-08", "2025-09", "2025-10", "2025-11"),
               "gen9vgc2025regi" = c("2025-04", "2025-05", "2025-06", "2025-07", "2025-08"))
for (fmt in names(months)) for (m in months[[fmt]]) for (f in c(fmt, paste0(fmt, "bo3"))) for (cut in c("0", "1500"))
  get(sprintf("https://www.smogon.com/stats/%s/chaos/%s-%s.json", m, f, cut),
      file.path(out, "chaos", sprintf("%s_%s-%s.json", m, f, cut)))
here <- tryCatch(dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))), error = function(e) "nn/scripts")
slugs <- readLines(file.path(here, "..", "data", "reference", "smogon_dex_slugs.txt"))
for (s in slugs) get(sprintf("https://www.smogon.com/dex/sv/pokemon/%s/", s), file.path(out, "dex", paste0(s, ".html")))

strategies <- list()
for (f in list.files(file.path(out, "dex"), pattern = "\\.html$", full.names = TRUE)) {
  h <- paste(readLines(f, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  m <- regmatches(h, regexpr("dexSettings = \\{.*?\\}\\s*</script>", h, perl = TRUE))
  if (!length(m)) next
  d <- jsonlite::fromJSON(sub("\\s*</script>$", "", sub("^dexSettings = ", "", m)), simplifyVector = FALSE)
  for (r in d$injectRpcs) if (grepl("dump-pokemon", r[[1]])) strategies[[sub("\\.html$", "", basename(f))]] <- r[[2]]$strategies
}
writeLines(jsonlite::toJSON(strategies, auto_unbox = TRUE, null = "null"), file.path(out, "dex_strategies.json"), useBytes = TRUE)
say("done:", length(strategies), "dex pages")
close(log)
