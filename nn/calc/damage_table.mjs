// Damage of every attacker unit (species, item, ability, move, spread) against every defender unit
// (species, item, ability, spread) at level 50 in a doubles field with no weather, terrain or boosts.
//
//   node nn/calc/damage_table.mjs units.json out_prefix
//
// units.json: {"attackers": [{species, item, ability, move, nature, evs}], "defenders": [{species, item,
// ability, nature, evs}]} with Showdown ids.  Writes out_prefix.f32 (attackers x defenders float32,
// mean of the lowest and highest roll as a share of the defender's HP; NaN where the calc fails) and
// out_prefix.json (each defender's HP and speed, and each attacker's speed and move details).
import fs from 'fs';
import {calculate, Generations, Pokemon, Move, Field} from '@smogon/calc';
import {Dex} from '@pkmn/dex';

const gen = Generations.get(9);
const field = new Field({gameType: 'Doubles'});
const [, , inPath, outPrefix] = process.argv;
const units = JSON.parse(fs.readFileSync(inPath, 'utf8'));
const name = (table, id) => (id ? (Dex[table].get(id).name || undefined) : undefined);

function mon(u) {
  const species = name('species', u.species);
  if (!species) return null;
  try {
    return new Pokemon(gen, species, {
      level: 50, item: name('items', u.item), ability: name('abilities', u.ability),
      nature: u.nature || 'Serious', evs: u.evs || {}, ivs: u.ivs || {},
    });
  } catch (e) { return null; }
}

function speed(p, u) {
  if (!p) return NaN;
  let s = p.rawStats.spe;
  if (u.item === 'choicescarf') s = Math.floor(s * 1.5);
  if (u.item === 'ironball') s = Math.floor(s * 0.5);
  if (u.item === 'boosterenergy' && (u.ability === 'protosynthesis' || u.ability === 'quarkdrive')) {
    const st = p.rawStats;
    if (st.spe >= Math.max(st.atk, st.def, st.spa, st.spd)) s = Math.floor(s * 1.5);
  }
  return s;
}

const defs = units.defenders.map(mon);
const atks = units.attackers.map(mon);
const nA = atks.length, nD = defs.length;
const out = new Float32Array(nA * nD).fill(NaN);
const t0 = Date.now();
for (let i = 0; i < nA; i++) {
  const a = atks[i];
  const mname = name('moves', units.attackers[i].move);
  if (!a || !mname) continue;
  const mv = new Move(gen, mname);
  for (let j = 0; j < nD; j++) {
    const d = defs[j];
    if (!d) continue;
    try {
      const r = calculate(gen, a, d, mv, field);
      const [lo, hi] = r.range();
      out[i * nD + j] = (lo + hi) / 2 / d.maxHP();
    } catch (e) { /* leave NaN */ }
  }
  if (i % 500 === 0) console.error(`${i}/${nA} attackers, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
fs.writeFileSync(outPrefix + '.f32', Buffer.from(out.buffer));
const info = {
  defenders: units.defenders.map((u, j) => ({hp: defs[j] ? defs[j].maxHP() : null, spe: speed(defs[j], u),
    types: defs[j] ? defs[j].types : null})),
  attackers: units.attackers.map((u, i) => {
    const m = Dex.moves.get(u.move);
    return {spe: speed(atks[i], u), category: m.category, type: m.type, target: m.target, priority: m.priority,
      basePower: m.basePower};
  }),
};
fs.writeFileSync(outPrefix + '.json', JSON.stringify(info));
console.error(`done: ${nA} x ${nD} in ${((Date.now() - t0) / 1000).toFixed(0)}s`);
