# regulation_f_eligibility.R: which species names in the modelled games Regulation F allows, by the official rules.
#
# Run from the package root:  Rscript scripts/regulation_f_eligibility.R
# Reads   data/paper/species_usage.csv (names on training sheets) and data/paper/review/pooled_names.csv (pooled names
#         in every part of the split), and the three reference tables in scripts/reference/.
# Writes  data/paper/regulation_f_eligibility.csv, one row per name, and prints the names Regulation F does not allow
#         in the form that scripts/review_checks.R expects.
#
# The rule (The Pokémon Company, "Announcing Regulation Set F for Ranked Battles!", sv-news.pokemon.co.jp/en/page/166.html,
# the regulation that official VGC competitions used through March 2026 according to sv-news.pokemon.co.jp/en/page/382.html):
# eligible are Paldea Pokédex No. 001-398, Kitakami Pokédex No. 001-200, Blueberry Pokédex No. 001-239, 241 and 242,
# and the Pokémon on the page's "Other Eligible Pokémon" list (reference/regf_other_eligible.csv, copied from the page).
# Regional Pokédex numbers are from PokeAPI's data (reference/regional_dex_pokeapi.csv; github.com/PokeAPI/pokeapi,
# data/v2/csv, read 2026-11-26). In those data the excluded numbers are Paldea 399-400 Koraidon and Miraidon and
# Blueberry 240 and 243 Terapagos and Pecharunt; the Blueberry ones agree with PokémonDB's list (pokemondb.net, read
# 2026-11-26). No second list could be read as far as Paldea 399-400 (the pages came back cut short).
#
# The rule names regional forms only on the "Other Eligible" list and does not say which forms a Pokédex entry covers.
# A regional or special form of a species that is in one of the three Pokédexes but is not on that list (for example
# Alolan Ninetales or Galarian Slowking) is counted as eligible, following the general rule of the official VGC rules
# document, section 1.4 (play.pokemon.com/en-us/resources/documents/play-pokemon-vg-rules-formats, revision of
# 31 August 2024, read 2026-11-26): "Any regional Pokémon form that meets the above criteria and regulations may be used."
# That revision describes Regulation H, not F, so such names are marked form_not_named, and followup_checks.R refits the
# model without the games that list one.

suppressPackageStartupMessages(library(tidyverse))
ref <- "scripts/reference"
dex <- read_csv(file.path(ref, "regional_dex_pokeapi.csv"), show_col_types = FALSE) |>
  filter((pokedex == "Paldea" & number <= 398) | (pokedex == "Kitakami" & number <= 200) |
           (pokedex == "Blueberry" & !number %in% c(240, 243)))
species_ref <- read_csv(file.path(ref, "species_pokeapi.csv"), show_col_types = FALSE)
other <- read_csv(file.path(ref, "regf_other_eligible.csv"), show_col_types = FALSE)

usage <- read_csv("data/paper/species_usage.csv", show_col_types = FALSE)
pooled <- read_csv("data/paper/review/pooled_names.csv", show_col_types = FALSE)
names_all <- tibble(species = union(usage$species, pooled$species)) |>
  left_join(select(usage, species, training_slots), by = "species") |>
  left_join(transmute(pooled, species, pooled_train = train, pooled_valid = valid, pooled_test = test), by = "species") |>
  mutate(across(c(training_slots, pooled_train, pooled_valid, pooled_test), ~ replace_na(.x, 0)))

# Showdown names -> PokeAPI species identifiers: lower case, accents and punctuation dropped, spaces to hyphens; a form
# suffix ("-Alola", "-Therian", ...) is dropped by trying shorter hyphenated prefixes.
ident <- function(x) {
  x <- stringi::stri_trans_general(x, "Latin-ASCII")            # does not depend on the locale, unlike iconv
  x <- tolower(gsub(" ", "-", x)); gsub("[.':]", "", x)
}
base_of <- function(id) vapply(id, function(i) {
  if (i %in% species_ref$species) return(i)
  p <- strsplit(i, "-", fixed = TRUE)[[1]]
  for (k in rev(seq_len(length(p) - 1))) { b <- paste(p[seq_len(k)], collapse = "-"); if (b %in% species_ref$species) return(b) }
  NA_character_
}, character(1))
# Names are compared after Unicode normalization (NFC), so that "Flabébé" written with combining accents matches.
# Names that are not species names although a prefix matches one (checked by hand: Showdown writes "Porygon2").
not_species <- c("Porygon-2")
regional <- "-(Alola|Galar|Hisui|Bloodmoon)$"

elig <- names_all |>
  mutate(nfc = stringi::stri_trans_nfc(species), id = ident(nfc), base = base_of(id),
         base = if_else(species %in% not_species | grepl("[^A-Za-z0-9 .':\\x{2019}\\x{e9}\\x{c9}-]", nfc, perl = TRUE) | grepl("^[^A-Za-z]", nfc), NA_character_, base)) |>
  left_join(dex |> group_by(species) |> summarise(dex_entries = paste(paste(pokedex, number), collapse = "; ")), by = c("base" = "species")) |>
  mutate(on_other_list = species %in% other$showdown_name,
         base_on_other_list = base %in% ident(sub("-(Alola|Galar|Hisui|Therian|Rapid-Strike)$", "", other$showdown_name)),
         status = case_when(is.na(base) ~ "not a species name",
                            on_other_list ~ "eligible (Other Eligible list)",
                            !is.na(dex_entries) ~ "eligible (regional dex)",
                            TRUE ~ "not eligible"),
         form_not_named = status == "eligible (regional dex)" & grepl(regional, species) & base != "pikachu") |>   # Pikachu-Alola is a cap
  select(species, base, dex_entries, on_other_list, status, form_not_named, training_slots, pooled_train, pooled_valid, pooled_test) |>
  arrange(status, desc(training_slots + pooled_valid + pooled_test))
# a name whose species is on the Other list only in another form (e.g. a Hisuian form listed, the regular one not) and is
# in no Pokédex would be "not eligible" above; report any such name so it can be checked by hand
odd <- elig |> filter(status == "not eligible", base %in% ident(sub("-.*$", "", other$showdown_name)))
if (nrow(odd)) { message("check by hand (species on the Other list in another form):"); print(odd) }
write_csv(elig, "data/paper/regulation_f_eligibility.csv")
print(count(elig, status))
ne <- elig$species[elig$status == "not eligible"]
cat("\nineligible <- c(", paste0('"', sort(ne), '"', collapse = ", "), ")\n", sep = "")
cat("\nnot species names:", paste(elig$species[elig$status == "not a species name"], collapse = " | "), "\n")
cat("\nforms not named by the rules but counted eligible:", paste(elig$species[elig$form_not_named], collapse = ", "), "\n")
