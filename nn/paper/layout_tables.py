#!/usr/bin/env python3
"""Fixed-size layouts for the tables of the main article.

Usage:  python3 layout_tables.py <tables_dir>

Reads the generated table bodies <tables_dir>/tab_*.tex and writes <tables_dir>/lay_*.tex, which the
sections \\input at \\small without any \\resizebox:

    tab_data      -> lay_data          (as generated)
    tab_results   -> lay_results       (as generated)
    tab_diff      -> lay_diff          (model label split over the value row and the interval row)
    tab_penalty4  -> lay_penalty4      (two stacked panels)
    tab_members   -> lay_members       (as generated)
    tab_series4   -> lay_series4       (change from the sheets-only model on the line beneath the score)
    tab_popular   -> lay_popular       (two header rows; log-loss moved before accuracy)
    tab_newreg    -> lay_newreg        (games, then a panel of log-loss and a panel of accuracy)
                     lay_newreg_diff   (paired differences, standard error on the line beneath)

No number is typed in this file.  Every data cell is copied from the source by row and column POSITION
(never by matching label text), the shape of the source (number of header rows, data rows and cells per
row) and the form of every data cell are asserted, and after writing, the multiset of numeric tokens of
the lay_ file(s) is asserted equal to that of the source tab_ file.

Row labels and column headers are supplied here and contain no digits.  The only labels that carry numbers
are regulation names ("2026 F"), which are copied from the source cell in the same position, and the
appearance bins of tab_popular ("1--19"), whose numbers are extracted from the source label cell.  Where a
regulation name is repeated (the two tables made from tab_newreg, the two panels of lay_penalty4), the
check allows exactly that repetition and nothing else.
"""
import re
import sys
from collections import Counter
from pathlib import Path

NUM = re.compile(r'[+-]?\d[\d,{}]*\.?\d*')        # numeric token, as in the brief
UNUM = re.compile(r'\d[\d,{}]*\.?\d*')            # unsigned, for numbers inside a source label
REG = re.compile(r'\d{4} [A-Z]')                  # a regulation name

# forms a data cell may take (asserted for every cell that is copied)
F_INT = re.compile(r'\d{1,3}(\{,\}\d{3})*')                               # 21{,}965
F_DEC = re.compile(r'\d+\.\d+')                                           # 0.6770
F_SGN = re.compile(r'\$[+-]?\d+\.\d+\$')                                  # $-0.0058$ ($0.0000$ allowed)
F_INTERVAL = re.compile(r'\[\$[+-]\d+\.\d+\$, \$[+-]\d+\.\d+\$\]')        # [$-0.0072$, $-0.0046$]
F_DEC_PAREN = re.compile(r'(\d+\.\d+) \((\d+\.\d+)\)')                    # 0.6930 (51.1)
F_DEC_PSGN = re.compile(r'(\d+\.\d+) \((\$[+-]\d+\.\d+\$)\)')             # 0.6535 ($-0.0205$)
F_SGN_PAREN = re.compile(r'(\$[+-]?\d+\.\d+\$) \((\d+\.\d+)\)')           # $-0.0099$ (0.0035)


# ---------------------------------------------------------------------------------------------- parsing
def parse(path, n_head, n_rows, n_cols):
    """Rows of a generated tabular as lists of stripped cells: (header rows, data rows).

    Rules, \\cmidrule and \\addlinespace are dropped.  The numbers of header rows, of data rows and of
    cells per data row are asserted.
    """
    text = Path(path).read_text()
    m = re.search(r'\\begin\{tabular\}\{[^\n]*\}\n(.*?)\\end\{tabular\}', text, re.S)
    assert m, f'{path}: no tabular'
    body = m.group(1)
    assert body.count(r'\toprule') == 1 and body.count(r'\bottomrule') == 1, path
    body = re.sub(r'\\(toprule|midrule|bottomrule)\b', ' ', body)
    body = re.sub(r'\\cmidrule(\([^)]*\))?\{[^}]*\}', ' ', body)
    body = re.sub(r'\\addlinespace(\[[^\]]*\])?', ' ', body)
    rows = [[c.strip() for c in re.split(r'(?<!\\)&', chunk)]
            for chunk in body.split('\\\\') if chunk.strip()]
    name = Path(path).name
    assert len(rows) == n_head + n_rows, f'{name}: {len(rows)} rows, expected {n_head}+{n_rows}'
    head, data = rows[:n_head], rows[n_head:]
    for k, r in enumerate(data):
        assert len(r) == n_cols, f'{name}: data row {k} has {len(r)} cells, expected {n_cols}'
    return head, data


def cell(form, text, where):
    """Assert that a source cell has the expected form; return the match."""
    m = form.fullmatch(text)
    assert m, f'{where}: cell {text!r} does not have the expected form {form.pattern}'
    return m


def cells(form, row, where):
    for c in row:
        cell(form, c, where)
    return row


def regs(cells_, where):
    """Regulation names copied from the source (header cells or row labels), form asserted."""
    for c in cells_:
        assert REG.fullmatch(c), f'{where}: {c!r} is not a regulation name'
    return list(cells_)


def own(text):
    """A label or header written in this file: it must not contain a digit."""
    assert not re.search(r'\d', text), f'label {text!r} must not contain typed digits'
    return text


def line(*cs):
    return ' & '.join(cs) + r' \\'


def tabular(colspec, lines, tabcolsep=None):
    out = []
    if tabcolsep:
        out.append(r'\setlength{\tabcolsep}{%s}' % tabcolsep)
    out.append(r'\begin{tabular}{%s}' % colspec)
    out += lines
    out.append(r'\end{tabular}')
    return '\n'.join(out) + '\n'


# ------------------------------------------------------------------------------------- numeric-token check
STRUCT = [
    r'\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}',      # column specification
    r'\\cmidrule(?:\([^)]*\))?\{[^}]*\}',                # \cmidrule(lr){3-5}
    r'\\multicolumn\{\d+\}\{[^}]*\}',                    # \multicolumn{3}{c}  (the text argument stays)
    r'\\setlength\{\\tabcolsep\}\{[^}]*\}',
    r'\\addlinespace(?:\[[^\]]*\])?',
    r'\\\\\[[^\]]*\]',                                   # \\[2pt]
    r'\\hspace\*?\{[^}]*\}',
]


def tokens(text):
    """Multiset of numeric tokens of a table body, ignoring purely structural arguments."""
    for pat in STRUCT:
        text = re.sub(pat, ' ', text)
    text = text.replace('{,}', ',')
    return Counter(NUM.findall(text))


def check(src_path, out_paths, repeated=()):
    """Numeric tokens of the lay_ file(s) == those of the source (+ the regulation headers in `repeated`)."""
    want = tokens(Path(src_path).read_text())
    for name in repeated:
        want += tokens(name)
    got = Counter()
    for p in out_paths:
        got += tokens(Path(p).read_text())
    if want != got:
        raise AssertionError(f'{[Path(p).name for p in out_paths]}: numeric tokens differ from '
                             f'{Path(src_path).name}: missing {dict(want - got)}, extra {dict(got - want)}')
    return sum(got.values())


# ------------------------------------------------------------------------------------------------ tables
def lay_data(d):
    """Table 1: games and vocabulary by regulation (layout as generated)."""
    src = d / 'tab_data.tex'
    _, rows = parse(src, 2, 4, 9)
    L = [r'\toprule',
         line('', r'\multicolumn{4}{c}{%s}' % own('Games'), r'\multicolumn{4}{c}{%s}' % own('Vocabulary')),
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         line(*[own(h) for h in ('Regulation', 'Total', 'Training', 'Validation', 'Test',
                                 'Species', 'Items', 'Abilities', 'Moves')]),
         r'\midrule']
    for k, r in enumerate(rows):
        L.append(line(regs(r[:1], f'tab_data row {k}')[0], *cells(F_INT, r[1:], f'tab_data row {k}')))
    L.append(r'\bottomrule')
    out = d / 'lay_data.tex'
    out.write_text(tabular('lrrrrrrrr', L))
    return src, [out], ()


MODELS = ['First-listed rate', 'Team memorization', 'Bradley--Terry on species', 'Elo only (rated games)', 'Additive network',
          'Final model, sheets only', 'Final model, sheets and players',
          'Matchup-only, sheets only', 'Matchup-only, sheets and players']


def lay_results(d):
    """Table 2: test log-loss (accuracy) of the reference points and main models (layout as generated)."""
    src = d / 'tab_results.tex'
    head, rows = parse(src, 1, 9, 5)
    assert len(head[0]) == 5
    L = [r'\toprule', line(own('Model'), *regs(head[0][1:], 'tab_results header')), r'\midrule']
    for k, (lab, r) in enumerate(zip(MODELS, rows)):
        if k in (4, 5, 7):
            L.append(r'\addlinespace')
        L.append(line(own(lab), *cells(F_DEC_PAREN, r[1:], f'tab_results row {k}')))
    L.append(r'\bottomrule')
    out = d / 'lay_results.tex'
    out.write_text(tabular('lcccc', L))
    return src, [out], ()


def lay_diff(d):
    """Table 3: differences from the additive network; the label is split over the value and interval rows."""
    src = d / 'tab_diff.tex'
    head, rows = parse(src, 1, 8, 5)
    assert len(head[0]) == 5
    labels = [('Final model,', 'sheets only'), ('Final model,', 'sheets and players'),
              ('Matchup-only,', 'sheets only'), ('Matchup-only,', 'sheets and players')]
    L = [r'\toprule', line(own('Model'), *regs(head[0][1:], 'tab_diff header')), r'\midrule']
    for k, (a, b) in enumerate(labels):
        val, itv = rows[2 * k], rows[2 * k + 1]
        if k:
            L.append(r'\addlinespace')
        L.append(line(own(a), *cells(F_SGN, val[1:], f'tab_diff row {2 * k}')))
        L.append(line(own(b), *cells(F_INTERVAL, itv[1:], f'tab_diff row {2 * k + 1}')))
    L.append(r'\bottomrule')
    out = d / 'lay_diff.tex'
    out.write_text(tabular('lcccc', L, tabcolsep='4.5pt'))
    return src, [out], ()


def lay_penalty4(d):
    """Table 4: the ridge member under alternative penalties, as two stacked panels."""
    src = d / 'tab_penalty4.tex'
    _, rows = parse(src, 2, 4, 9)
    names = [regs(r[:1], f'tab_penalty4 row {k}')[0] for k, r in enumerate(rows)]
    L = [r'\toprule',
         r'\multicolumn{5}{l}{%s} \\' % own('(a) Test log-loss of the ridge member'),
         r'\addlinespace',
         line(*[own(h) for h in ('Regulation', 'As fitted', 'Best $C$', 'At best $C$',
                                 'Block-specific')]),
         r'\midrule']
    for k, r in enumerate(rows):
        where = f'tab_penalty4 row {k}'
        cell(F_DEC, r[1], where), cell(F_DEC, r[2], where), cell(F_DEC, r[3], where), cell(F_DEC, r[4], where)
        L.append(line(names[k], r[1], r[2], r[3], r[4]))
    L += [r'\midrule',
          r'\multicolumn{5}{l}{%s} \\' % own('(b) Change in test log-loss on removing a block and refitting '
                                             '(standard error)'),
          r'\addlinespace',
          line('', r'\multicolumn{2}{c}{%s}' % own('Shared penalty'),
               r'\multicolumn{2}{c}{%s}' % own('Block-specific penalties')),
          r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
          line(*[own(h) for h in ('Regulation', 'Pair blocks', 'Summaries', 'Pair blocks', 'Summaries')]),
          r'\midrule']
    for k, r in enumerate(rows):
        L.append(line(names[k], *cells(F_SGN_PAREN, r[5:9], f'tab_penalty4 row {k}')))
    L.append(r'\bottomrule')
    out = d / 'lay_penalty4.tex'
    out.write_text(tabular('lcccc', L))
    # the regulation names label the rows of both panels
    return src, [out], names


def lay_members(d):
    """Table 5: members, combinations and stack weights (layout as generated)."""
    src = d / 'tab_members.tex'
    _, rows = parse(src, 2, 4, 9)
    L = [r'\toprule',
         line('', r'\multicolumn{3}{c}{%s}' % own('Members'), r'\multicolumn{2}{c}{%s}' % own('Combination'),
              r'\multicolumn{3}{c}{%s}' % own('Stack weights')),
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}',
         line(*[own(h) for h in ('Regulation', 'Ridge', 'Trees', 'Network', 'Stack', 'Average',
                                 'Ridge', 'Trees', 'Network')]),
         r'\midrule']
    for k, r in enumerate(rows):
        L.append(line(regs(r[:1], f'tab_members row {k}')[0], *cells(F_DEC, r[1:], f'tab_members row {k}')))
    L.append(r'\bottomrule')
    out = d / 'lay_members.tex'
    out.write_text(tabular('lcccccccc', L))
    return src, [out], ()


def lay_series4(d):
    """Table 6: three sets of player information; the change from the sheets-only model goes beneath."""
    src = d / 'tab_series4.tex'
    head, rows = parse(src, 1, 9, 5)
    assert len(head[0]) == 5
    L = [r'\toprule', line('', *regs(head[0][1:], 'tab_series4 header')), r'\midrule']
    for k, lab in enumerate(['With all player information', 'Without the series score',
                             'Known before the series']):
        ms = [cell(F_DEC_PSGN, c, f'tab_series4 row {k}') for c in rows[k][1:]]
        L.append(line(own(lab), *[m.group(1) for m in ms]))
        L.append(line('', *['(%s)' % m.group(2) for m in ms]))
        L.append(r'\addlinespace')
    L.append(line(own(r'Share of the gain known before the series (\%)'),
                  *cells(F_INT, rows[3][1:], 'tab_series4 row 3')))
    L.append(r'\midrule')
    L.append(line(own('Recorded second games in the test set'),
                  *cells(F_INT, rows[4][1:], 'tab_series4 row 4')))
    for k, lab in enumerate([r'won by the winner of the first game (\%)',
                             r'predicted for that player, sheets only (\%)',
                             r'predicted, known before the series (\%)',
                             r'predicted, all player information (\%)'], start=5):
        L.append(line(r'\quad ' + own(lab), *cells(F_DEC, rows[k][1:], f'tab_series4 row {k}')))
    L.append(r'\bottomrule')
    out = d / 'lay_series4.tex'
    out.write_text(tabular('lcccc', L))
    return src, [out], ()


def lay_popular(d):
    """Table 7: accuracy by how often the two teams were seen; two header rows.

    Source columns: label, test games, accuracy (SE), log-loss, predicted for the favorite, predicted minus
    accuracy (SE).  The log-loss is moved before the accuracy, so that the accuracy, the predicted
    probability and their difference stand side by side.
    """
    src = d / 'tab_popular.tex'
    _, rows = parse(src, 1, 6, 6)
    # row labels: the bins' numbers are taken from the source label in the same position
    # (rows 3 to 5 continue the label of row 2, "Rarer team seen ...", as in the generated table)
    templates = [('Neither team seen', 0),
                 ('One team seen, the other never', 0),
                 ('Rarer team seen %s--%s times', 2),
                 (r'\quad %s--%s times', 2),
                 (r'\quad %s--%s times', 2),
                 (r'\quad %s times or more', 1)]
    labels = []
    for k, (tpl, n) in enumerate(templates):
        nums = UNUM.findall(rows[k][0])
        assert len(nums) == n, f'tab_popular row {k}: label {rows[k][0]!r} has {len(nums)} numbers, expected {n}'
        labels.append(own(tpl) % tuple(nums))
    L = [r'\toprule',
         line(*[own(h) for h in ('Training appearances', 'Test', '', 'Accuracy,', 'Predicted for',
                                 'Predicted minus')]),
         line(*[own(h) for h in ('of the two teams', 'games', 'Log-loss', r'\% (SE)', r'the favorite (\%)',
                                 'accuracy (SE)')]),
         r'\midrule']
    for k, r in enumerate(rows):
        where = f'tab_popular row {k}'
        cell(F_INT, r[1], where), cell(F_DEC_PAREN, r[2], where), cell(F_DEC, r[3], where)
        cell(F_DEC, r[4], where), cell(F_SGN_PAREN, r[5], where)
        L.append(line(labels[k], r[1], r[3], r[2], r[4], r[5]))
    L.append(r'\bottomrule')
    out = d / 'lay_popular.tex'
    out.write_text(tabular('lrcccc', L))
    return src, [out], ()


def lay_newreg(d):
    """Table 8 of the generated files becomes two tables: scores (lay_newreg) and differences (lay_newreg_diff).

    Source: a header row, 2 rows of counts, 6 rows of 'log-loss (accuracy)' and 7 rows of
    'difference (standard error)', each with 7 data columns (5 regulations and 2 pooled columns).
    """
    src = d / 'tab_newreg.tex'
    head, rows = parse(src, 1, 15, 8)
    assert len(head[0]) == 8
    names = regs(head[0][1:6], 'tab_newreg header')
    header = [line(*[''] * 6, own('Pooled'), own('Pooled')),
              line('', *names, own('four'), own('five'))]
    spec = 'l' + 'c' * 7

    # --- scores
    models = ['First-listed rate', 'Bradley--Terry on species', 'Additive network', 'Final model, sheets only',
              'Matchup-only, sheets only', 'Final model, sheets and players']
    L = [r'\toprule', *header, r'\midrule',
         line(own('Games'), *cells(F_INT, rows[0][1:], 'tab_newreg row 0')),
         line(own('Test games'), *cells(F_INT, rows[1][1:], 'tab_newreg row 1')),
         r'\midrule']
    score = [[cell(F_DEC_PAREN, c, f'tab_newreg row {k}') for c in rows[k][1:]] for k in range(2, 8)]
    for g, title in ((1, 'Test log-loss'), (2, r'Accuracy (\%)')):
        if g == 2:
            L.append(r'\addlinespace')
        L.append(r'\multicolumn{8}{l}{%s} \\' % own(title))
        for lab, ms in zip(models, score):
            L.append(line(r'\quad ' + own(lab), *[m.group(g) for m in ms]))
    L.append(r'\bottomrule')
    out1 = d / 'lay_newreg.tex'
    out1.write_text(tabular(spec, L, tabcolsep='5.5pt'))

    # --- paired differences, standard error beneath
    diffs = [('Final minus', 'additive network'),
             ('With players', 'minus final'),
             ('Pre-series players', 'minus final'),
             ('Matchup-only minus', 'additive network'),
             ('Final minus member', 'best on test games'),
             ('Final minus member', 'best on validation games'),
             ('Final minus', 'equal-weight average')]
    L = [r'\toprule', *header, r'\midrule']
    for k, (a, b) in enumerate(diffs, start=8):
        ms = [cell(F_SGN_PAREN, c, f'tab_newreg row {k}') for c in rows[k][1:]]
        if k > 8:
            L.append(r'\addlinespace')
        L.append(line(own(a), *[m.group(1) for m in ms]))
        L.append(line(r'\quad ' + own(b), *['(%s)' % m.group(2) for m in ms]))
    L.append(r'\bottomrule')
    out2 = d / 'lay_newreg_diff.tex'
    out2.write_text(tabular(spec, L, tabcolsep='5pt'))
    # the five regulation names head the columns of both tables
    return src, [out1, out2], names


LAYOUTS = [lay_data, lay_results, lay_diff, lay_penalty4, lay_members, lay_series4, lay_popular, lay_newreg]


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    d = Path(argv[1])
    for f in LAYOUTS:
        src, outs, repeated = f(d)
        n = check(src, outs, repeated)
        for o in outs:
            text = o.read_text()
            for bad in (r'\resizebox', r'\scalebox', r'\tiny', r'\scriptsize'):
                assert bad not in text, f'{o.name}: {bad}'
        print(f'{src.name:18s} -> {", ".join(o.name for o in outs):34s} {n:4d} numeric tokens match')


if __name__ == '__main__':
    main(sys.argv)
