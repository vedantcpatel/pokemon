// Move, ability and species facts the matchup features need, from Showdown's data.
//   node nn/calc/dex_tables.mjs out.json
import fs from 'fs';
import {Dex} from '@pkmn/dex';
const d = Dex.forGen(9);
const moves = {};
for (const m of d.moves.all()) {
  moves[m.id] = {name: m.name, type: m.type, category: m.category, basePower: m.basePower, target: m.target,
    priority: m.priority, flags: Object.keys(m.flags || {}), boosts: m.boosts || null,
    selfBoost: (m.self && m.self.boosts) || null, status: m.status || null, weather: m.weather || null,
    terrain: m.terrain || null, pseudoWeather: m.pseudoWeather || null, sideCondition: m.sideCondition || null};
}
const species = {};
for (const s of d.species.all()) {
  species[s.id] = {name: s.name, types: s.types, baseStats: s.baseStats, abilities: Object.values(s.abilities)};
}
const types = {};
for (const t of d.types.all()) types[t.name] = t.damageTaken;
fs.writeFileSync(process.argv[2], JSON.stringify({moves, species, types}));
console.error(Object.keys(moves).length, 'moves', Object.keys(species).length, 'species');
