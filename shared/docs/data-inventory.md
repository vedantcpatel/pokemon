# Data inventory — what can be extracted from the VGC battle logs

Every field below is produced by `vgcparse` (`python -m vgcparse extract`). "Presence" figures
come from the 84,471 battles / 1,013,652 team-sheet rows parsed on 2 Sept 2026 (the 10 files
under 400 MB: Reg D 2023, Reg F/G/H 2024 + Bo3s, Reg I 2025, Reg J Bo3 2025, Reg I 2026).

Legend: **O** = fully observed for every battle; **P** = partially observed (only when something
happened / only for Pokémon that were brought); **D** = derived by the parser from observed lines.

## 1. Battle level (`battles.parquet`, one row per battle)

| field | example | presence | notes |
|---|---|---|---|
| `battle_id` | `gen9vgc2025regi-2412253058` | O | Showdown replay id; unique |
| `format_id` | `gen9vgc2025regi` | O | from the id; `…bo3` = best-of-3 ladder |
| `format_name` | `[Gen 9] VGC 2025 Reg I` | O | `\|tier\|` line |
| `is_bo3_format` | `False` | D | |
| `series_id`, `series_length`, `game_number` | `game-bestof3-gen9vgc2025regjbo3-2413660843`, 3, 2 | P | 99.8 % of Bo3-format games; 46 % of Bo1-format games too (tournament rooms run Bo3 inside the Bo1 tier). Series of length 5/7/9 exist (271/29/71 games) |
| `next_battle_id` | `gen9vgc2024regfbo3-2117010723` | P | present when the series continued (78 % of game 1s) |
| `gen`, `gametype` | 9, `doubles` | O | always |
| `rated_kind` | `ladder` / `tournament` / `unrated` | O | `\|rated\|` empty → ladder (has Elo); "Tournament battle" → room tour; absent → unrated. 8,336 / 29,517 / 46,618 in the sample; ladder games only from Reg H 2024 onward |
| `rules` / `nonstandard_rules` | `[Species Clause, Item Clause]` / `[Tera Type Preview]` | O | ~1 % of games carry extra tournament rules (Terastal Clause, Inverse Mod, Scalemons…) — filter these |
| `teamsize`, `n_to_bring` | 6, 4 | O | one game has `teampreview 3` |
| `p1_selected`, `p2_selected` | 4, 4 | P | 2025+ logs restate `\|teamsize\|` after preview = number chosen (observed even when not all were revealed) |
| `p1_brought`, `p2_brought` | 4, 3 | O | Pokémon actually seen on the field: 84.8 % of sides show 4, 11.7 % show 3, 3.5 % show 2 |
| `timer_on` | `True` | O | 58 % |
| `ots_agreed_p1/p2` | `True` | O | text line "X has agreed to open team sheets"; both present in 57 % (the `showteam` line itself is present in 100 %) |
| `upload_ts`, `start_ts`, `battle_start_ts`, `end_ts` | 1743364710, … | O | Unix s. start = first `\|t:\|` (room created), battle_start = `\|t:\|` before `\|start\|`, end = last `\|t:\|`. Upload is a median 29 s after the end |
| `duration_s`, `preview_duration_s` | 302, 55 | D | median game 271 s; median team-preview 55 s |
| `n_turns` | 7 | O | median 7, p90 11, max 140 |
| `winner_side`, `winner_name`, `tie` | `p1`, `camala64`, `False` | O | 1 tie in 84k |
| `result_type`, `forfeit_by` | `forfeit`, `ted7106061408` | O | ko 76 % / forfeit 23 % / timeout 0.7 % / tie |
| `p1_alive_end`, `p2_alive_end` | 2, 0 | D | of the revealed Pokémon |
| `n_lines`, `n_chat_lines` | 204, 5 | O | chat volume (`\|c\|`) |
| `has_showteam_p1/p2`, `n_warnings` | True, 0 | O | |

Date coverage (first `\|t:\|`): Dec 2023 → Jun 2026 overall; per format e.g. Reg F 2024 Dec 2023–May 2024,
Reg H 2024 Aug 2024–Jan 2025, Reg I 2025 Apr 2025–Jun 2026 (tournament rooms keep old formats alive).

## 2. Player level (`players.parquet`, two rows per battle)

| field | example | presence | notes |
|---|---|---|---|
| `name`, `avatar` | `ted7106061408`, `2` | O | usernames are stable → repeat players can be linked across games/series |
| `rating_before` | 1119 | P | only `rated_kind == ladder` (100 % of those, 0 % otherwise). Sample quantiles 5/25/50/75/95 %: 1052 / 1131 / 1225 / 1352 / 1520 |
| `rating_after`, `rating_delta` | 1150, +31 | P | 98.8 % of rated games (from the `\|raw\|` rating line); delta ±22 typical |
| `won` | `True` | O | |
| `preview_order` | `[Glimmora, Dragonite, …]` | O | 6 species as shown at preview (forms masked as `Urshifu-*`) |
| `lead_slots`, `brought_slots` | `[1,5]`, `[1,5,6,2]` | O / P | sheet slots; brought is in order of appearance |
| `n_brought`, `n_fainted`, `n_alive_end` | 4, 4, 0 | O/D | |
| `n_move_actions`, `n_switch_actions`, `n_protects` | 9, 1, 3 | O | voluntary switches ≈ 1.3 per player per game; Protects ≈ 1.25 |
| `n_terastallized`, `tera_turn` | 1, 2 | P | 0/1 per game |
| `total_damage_dealt`, `total_damage_taken`, `kos` | 400.0, 406.0, 4 | D | in % of target HP |
| `forfeited`, `timed_out`, `n_chat_lines` | False, False, 5 | O | |

## 3. Pokémon level (`pokemon.parquet`, 12 rows per battle = every sheet member)

Open Team Sheets make the *sheet* fully observed for all 12; the *battle* fields are only observed
for the ~64 % of sheet members that were brought.

| field | example | presence | notes |
|---|---|---|---|
| `side`, `member_slot` | `p1`, 3 | O | slot 1–6 in sheet order (= preview order) |
| `species`, `species_id`, `base_species` | `Urshifu-Rapid-Strike`, `urshifurapidstrike`, `Urshifu` | O | 950 distinct form strings, 783 base species in the sample |
| `preview_species` | `Urshifu-*` | O | as the opponent saw it at preview |
| `item` | `ChoiceBand` | O (99.9 %) | packed spelling; 214 distinct |
| `ability` | `UnseenFist` | O | 285 distinct |
| `move1..move4`, `moves`, `move_ids` | `SurgingStrikes`, … | O (move4 99.7 %) | **the full moveset is observed** (OTS) — 693 distinct moves |
| `tera_type` | `Water` | O (99.8 %) | sheet value; matches the type actually used in 100 % of 138,864 terastallizations |
| `gender`, `level` | `F`, 50 | O | gender null for genderless species (33 %); level 50 except 456 level-5 gimmicks |
| `nature`, `evs`, `ivs` | null | **never** | Showdown hides them under OTS (0 of 1.01 M rows) |
| `nickname`, `has_nickname` | `Mugen`, True | P (brought) | 19 % of brought Pokémon carry a real rename |
| `shiny`, `level_seen` | True, 50 | P (brought) | |
| `brought`, `brought_order`, `lead` | True, 3, False | O | brought 63.6 % of rows; exactly 2 leads per side always |
| `terastallized`, `tera_type_used`, `tera_turn` | True, `Fairy`, 2 | P | 21.6 % of brought Pokémon terastallize |
| `fainted`, `faint_turn`, `final_hp`, `final_status` | True, 5, 0.0, `psn` | P (brought) | |
| `final_species`, `form_changes` | `Terapagos-Stellar`, `[Terapagos-Terastal@1, Terapagos-Stellar@2]` | P | Terapagos, Ogerpon-Tera, Palafin-Hero, Mimikyu-Busted |
| `turns_active`, `switch_ins`, `switch_outs` | 4, 1, 0 | P | |
| `n_move_attempts`, `n_cant`, `moves_used`, `n_distinct_moves_used` | 3, 0, `[iciclecrash, sacredsword, suckerpunch]`, 3 | P | mean 1.76 distinct moves used per brought Pokémon; only 5 % use all four — so *revealed-by-use* is very partial, but it does not matter because the sheet gives all four |
| `moves_called`, `moves_used_not_on_sheet` | `[thunderbolt]` (Metronome), `[bodypress]` (Ditto) | P | |
| `protects`, `protects_succeeded`, `redirects` | 1, 1, 0 | P | |
| `damage_dealt`, `damage_taken_direct`, `damage_taken_indirect`, `healing_received` | 168.0, 63.0, 37.0, 0.0 | P/D | % HP units; direct = from a move, indirect = poison/recoil/weather/items |
| `kos`, `crits_landed`, `crits_taken` | 1, 2, 0 | P/D | |
| `n_boosts`, `n_unboosts`, `statuses_received` | 2, 1, `[psn@2]` | P | |
| `item_ended`, `item_ended_turn`, `item_changed_to` | `Focus Sash`, 2, null | P | consumption / Knock Off / Trick |
| `ability_activations`, `ability_seen` | 1, `Sword of Ruin` | P | |
| `paradox_boost_stat` | `spe` | P | which stat Protosynthesis/Quark Drive raised — the only spread evidence (6 % of brought) |
| `volatiles` | `[substitute, encore]` | P | distinct `-start` effects received |
| `won` | True | O | |

## 4. Turn level

`moves.parquet` — one row per move attempt (or `cant`), ≈22 per battle:
turn, `seq`, **`order_in_turn`** (execution order — the speed signal), `priority` (static table),
attacker (side, slot, member, species), `move`/`move_id`, `target_ident`/side/member, `spread_targets`,
`n_targets_hit`, `damage_dealt` (% summed over targets), `ko`, `crit`, `supereffective`, `resisted`,
`immune`, `missed`, `failed`, `protected_against`, `hit_count`, `recoil`, `drain`, `from`/`of`
(Metronome, Dancer, lockedmove…), flags `is_protect`/`is_redirect`/`is_pivot`, `cant`/`cant_move`
(flinch 39 k, sleep 31 k, paralysis 6 k, Taunt 3.8 k, Armor Tail 2.2 k…), `terastallized_before`.
Speed-order inference: within a turn, among moves of equal priority, earlier `order_in_turn` ⇒ faster
(barring Trick Room, which is in `turns`, and Quick Claw/Custap). Sanity: Trick Room moves last 98 %.

`switches.parquet` — one row per switch-in (≈10 per battle): turn, side, slot, member, species,
`reason` ∈ {lead, switch, replace_fainted, pivot:uturn/voltswitch/partingshot/flipturn/batonpass/shedtail/
chillyreception/teleport, eject:ejectbutton/ejectpack, drag}, what came out, HP/status on entry.

`turns.parquet` — one row per battle-turn, state **at the start of the turn** (≈7 per battle):
`turn_ts` (decision time: median 31 s between turns), `weather` (Sun 14 %, Rain 13 %, Snow 3 %,
Sand 2 % of turns), `terrain` (Grassy 16 %, Electric 10 %, Psychic 8 %), `trick_room` (15 % of turns),
`gravity`, `pseudo_weather`, per side: `side_conditions` (tailwind, reflect, lightscreen, auroraveil,
spikes, toxicspikes, stealthrock…), `tailwind`, `alive`, `unrevealed`; per active slot (p1a, p1b, p2a,
p2b): member slot, species (current form), HP %, status, tera type, stat boosts (JSON).

`events.parquet` (optional, `--no-events` to skip) — every protocol line with tag, first four args
and kwargs JSON, so anything not tabulated above (Perish Song counters, Substitute, Encore, ability
messages, `-hint`, `-anim`, …) is still queryable.

## 5. Observed vs. partially revealed — summary for modelling

Fully observed for every one of the 12 sheet members: species/form, item, ability, four moves, tera
type, level, gender. Never observed: nature, EVs, IVs (and therefore exact stats; Paradox boosts and
speed-order comparisons are the only indirect evidence). Observed only for brought Pokémon (64 %):
nickname, shininess, everything that happened in battle. Partially observed per battle: which 4 were
chosen (revealed 4 in 85 % of sides; `p1_selected` states the count in 2025+ logs), Elo (ladder games
only, 10 % of this sample but the majority of the 800 k Bo3-ladder games in the large files), the
final state when a player forfeits (23 % of games end by forfeit — the board state is recorded).
