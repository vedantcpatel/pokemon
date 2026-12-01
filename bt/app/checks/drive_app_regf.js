// Drives every page of the app on the Regulation F data (real species names), saves a full-page screenshot of
// each and lists failed outputs and browser errors. Start the app first (shiny::runApp("bt/app", port = 8791)), then
//   node bt/app/checks/drive_app_regf.js http://127.0.0.1:8791 <folder for screenshots> [width] [height]
const { chromium } = require('playwright');
const [, , url, outDir, width] = process.argv;
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: parseInt(width || '1500'), height: parseInt(process.argv[5] || '1000') } });
  const problems = [];
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') problems.push('console ' + m.type() + ': ' + m.text()); });
  page.on('pageerror', e => problems.push('pageerror: ' + e.message));
  page.on('response', r => { if (r.status() >= 400) problems.push('http ' + r.status() + ': ' + r.url()); });
  const idle = async () => { await page.waitForTimeout(700); await page.waitForFunction(() => !document.documentElement.classList.contains('shiny-busy'), null, { timeout: 300000 }); await page.waitForTimeout(1200); };
  const shot = async name => {
    await idle();
    const errs = await page.$$eval('.shiny-output-error:not(.shiny-output-error-validation)', els => els.filter(e => e.offsetParent !== null).map(e => e.id + ': ' + e.textContent.trim()));
    errs.forEach(e => problems.push(name + ' -> ' + e));
    const notes = await page.$$eval('.shiny-output-error-validation', els => els.filter(e => e.offsetParent !== null && e.textContent.trim()).map(e => e.id + ': ' + e.textContent.trim()));
    if (notes.length) console.log(name, 'validation messages:', JSON.stringify(notes));
    await page.screenshot({ path: `${outDir}/${name}.png`, fullPage: true });
    console.log('saved', name);
  };
  const nav = async label => { await page.click(`.navbar .nav-link:text-is("${label}")`); };
  const pick = async (id, value) => { await page.evaluate(([id, value]) => document.getElementById(id).selectize.setValue(value), [id, value]); await idle(); };
  const t0 = Date.now(); const lap = s => console.log(s, ((Date.now() - t0) / 1000).toFixed(1) + 's');

  await page.goto(url); await idle();
  await shot('01_matchup_empty');
  await page.click('#go'); await shot('02_matchup_no_teams');
  await pick('pick_a', '1'); await pick('pick_b', '2');
  await page.click('#go'); await shot('03_matchup'); lap('matchup');

  await nav('Build');
  await shot('04_build_empty');
  await page.click('#go_picks'); await shot('05_build_full_team_message');
  await page.fill('#team_a', 'Flutter Mane\nIncineroar\nRillaboom'); await page.fill('#team_b', ''); await idle();
  console.log('pickers after editing the boxes:', JSON.stringify(await page.evaluate(() => [document.getElementById('pick_a').selectize.getValue(), document.getElementById('pick_b').selectize.getValue()])));
  await page.click('#go_picks'); await idle(); lap('picks'); await page.click('#go_build'); await shot('06_build_vs_field'); lap('build');
  await page.fill('#team_b', 'Indeedee-F\nTorkoal\nUrsaluna');
  await page.click('#go_picks'); await idle(); await page.click('#go_build'); await shot('07_build_counter_pick'); lap('counter');
  await page.click('#tb_built tbody tr:first-child'); await page.click('#use_built'); await idle();
  console.log('team_a after "use":', JSON.stringify(await page.inputValue('#team_a')));
  await page.fill('#team_a', ''); await page.fill('#team_b', ''); await page.click('#go_picks'); await shot('08_build_first_pick'); lap('first pick');

  await nav('My team');
  await shot('09_myteam_empty');
  await page.click('#go_threats'); await shot('10_myteam_no_team');
  await pick('pick_a', '3');
  await page.click('#go_threats'); await idle(); lap('threats'); await page.click('#go_improve'); await shot('11_myteam'); lap('improve');
  await page.fill('#team_a', 'Zapdos-Galar @ Choice Scarf\nAbility: Defiant\n- Brave Bird\nFlutter Mane\nIncineroar\nRillaboom\nUrshifu-Rapid\nRaichu-Alola');
  await page.click('#go_threats'); await idle(); await page.click('#go_improve'); await shot('12_myteam_unknown_name');

  await nav('Pokémon'); await shot('13_pokemon');
  await page.evaluate(() => document.getElementById('species').selectize.setValue('Abomasnow')); await shot('14_pokemon_rare');
  await nav('Teams'); await idle(); await page.click('#tb_teams tbody tr:nth-child(2)'); await shot('15_teams');
  await page.click('#use_b'); await idle(); console.log('team_b after "use":', JSON.stringify(await page.inputValue('#team_b')), 'picker:', await page.evaluate(() => document.getElementById('pick_b').selectize.getValue()));
  await nav('Meta'); await shot('16_meta');
  await page.click('input[name="pair_kind"][value="matchups"]'); await shot('17_meta_matchups');
  await nav('About'); await shot('18_about');
  console.log(problems.length ? 'PROBLEMS:\n' + [...new Set(problems)].join('\n') : 'no failed outputs, no browser errors');
  await browser.close();
})();
