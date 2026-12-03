#!/usr/bin/env python3
"""Fixed-size layouts for the tables of the Supplementary Material.

Usage:  python3 layout_tables_supp.py <tables_dir>

Reads the generated table bodies <tables_dir>/tab_*.tex and writes <tables_dir>/lays_*.tex, which the
supplement's sections \\input at \\small without any \\resizebox.  No number is typed in this file: every
data cell is copied from the source by row and column position, the source's shape (column specification,
number of rows, number of cells per row) is asserted, and after writing, the multiset of numeric tokens of
each lays_ file is asserted equal to that of its source.

Row labels and headers are supplied here.  Where a label contains a number (a regulation name such as
"2026 F", "54 summaries", a rank such as "2nd--3rd", "(30,710)"), the digits are taken from the source
label cell: a label given as SRC is copied verbatim, and a label with {0}, {1} placeholders is filled with
the unsigned numeric tokens of the source label cell, in order.

Tables of the supplement that already fit the text width at \\small (ladder, btprior, summaries, bring,
knockouts) are \\input directly from their tab_ files and are not handled here.
"""
import re
import sys
from collections import Counter
from pathlib import Path

NUM = re.compile(r'[+-]?\d[\d,{}]*\.?\d*')        # numeric token, as in the brief
UNUM = re.compile(r'\d[\d,{}]*\.?\d*')            # unsigned, for filling label templates
SRC = object()                                    # "copy the source label cell verbatim"
GAP = object()                                    # "\addlinespace here" marker in a row list


# ---------------------------------------------------------------------------------------------- parsing
def parse(path):
    """Return (colspec, rows) of a generated tabular.

    rows are the data rows (everything after the first \\midrule), each a list of stripped cells; rules
    and \\addlinespace are dropped.  The header is not parsed (it may contain \\\\ inside \\shortstack);
    this script writes its own.
    """
    text = Path(path).read_text()
    m = re.search(r'\\begin\{tabular\}', text)
    assert m, f'{path}: no tabular'
    # column specification: balanced braces after \begin{tabular}
    i = m.end()
    assert text[i] == '{'
    depth, j = 0, i
    while True:
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            depth -= 1
            if depth == 0:
                break
        j += 1
    colspec = text[i + 1:j]
    body = text[j + 1:text.index(r'\end{tabular}')]
    assert body.count(r'\toprule') == 1 and body.count(r'\bottomrule') == 1, path
    head, sep, data = body.partition(r'\midrule')
    assert sep, f'{path}: no \\midrule'
    data = data.replace(r'\bottomrule', '')
    data = re.sub(r'\\(midrule|addlinespace)(\[[^\]]*\])?', '', data)
    data = re.sub(r'\\cmidrule(\([^)]*\))?\{[^}]*\}', '', data)
    rows = []
    for chunk in data.split('\\\\'):
        if not chunk.strip():
            continue
        rows.append([c.strip() for c in chunk.split('&')])
    return colspec, rows


def expect(name, colspec, rows, want_spec, want_rows, want_cols):
    assert colspec == want_spec, f'{name}: column spec {colspec!r}, expected {want_spec!r}'
    assert len(rows) == want_rows, f'{name}: {len(rows)} data rows, expected {want_rows}'
    for k, r in enumerate(rows):
        assert len(r) == want_cols, f'{name}: row {k} has {len(r)} cells, expected {want_cols}'


def label(spec, src_cell):
    """Row label: SRC copies the source cell; a string with {0}.. is filled from the source cell's numbers."""
    if spec is SRC:
        return src_cell
    if '{0}' in spec:
        nums = UNUM.findall(src_cell)
        out = spec.format(*nums)
        assert len(nums) == len(re.findall(r'\{\d\}', spec)), (spec, src_cell)
        return out
    assert not re.search(r'\d', spec), f'label {spec!r} must not contain typed digits'
    return spec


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


def check(src_path, out_path):
    a, b = tokens(Path(src_path).read_text()), tokens(Path(out_path).read_text())
    if a != b:
        raise AssertionError(f'{out_path.name}: numeric tokens differ from {src_path.name}: '
                             f'missing {dict(a - b)}, extra {dict(b - a)}')
    return sum(a.values())


# ----------------------------------------------------------------------------------------------- writing
def emit(colspec, header_lines, body_lines, tabcolsep=None):
    out = []
    if tabcolsep:
        out.append(r'\setlength{\tabcolsep}{%s}' % tabcolsep)
    out.append(r'\begin{tabular}{%s}' % colspec)
    out.append(r'\toprule')
    out += header_lines
    out.append(r'\midrule')
    out += body_lines
    out.append(r'\bottomrule')
    out.append(r'\end{tabular}')
    return '\n'.join(out) + '\n'


def simple_rows(rows, labels):
    """One output line per source row: own label, then the source's data cells in their order."""
    labels_only = [x for x in labels if x is not GAP]
    assert len(labels_only) == len(rows)
    out, k = [], 0
    for lab in labels:
        if lab is GAP:
            out.append(r'\addlinespace')
            continue
        r = rows[k]
        out.append(' & '.join([label(lab, r[0])] + r[1:]) + r' \\')
        k += 1
    return out


def st(*lines, align='c'):
    """Multi-line column header."""
    opt = '' if align == 'c' else '[%s]' % align
    return r'\shortstack%s{%s}' % (opt, r'\\'.join(lines))


# ------------------------------------------------------------------------------------------------ layouts
def lay_blocks(colspec, rows):
    expect('blocks', colspec, rows, 'lrccc', 6, 5)
    header = [' & '.join(['Block', 'Columns', st('SD of', 'contribution'), st('Log-loss', 'without it'),
                          st('Change', r'{}[95\% interval]')]) + r' \\']
    labels = ['Sheet tokens', 'Format', 'Set combinations', 'Same-team pairs', 'Cross-team pairs',
              'Matchup summaries']
    return emit('lrccc', header, simple_rows(rows, labels))


def lay_sources(colspec, rows):
    expect('sources', colspec, rows, 'lcc', 11, 3)
    header = [' & '.join(['Columns in the regression', st('Test', 'log-loss'),
                          st('Change from tokens only', r'{}[95\% interval]')]) + r' \\']
    labels = ['Sheet tokens only',
              '+ usage statistics',
              '+ expected four (bring model)',
              '+ strategy rules, across teams',
              '+ strategy rules, within a team',
              "+ damage calculator, game's field",
              '+ damage calculator, neutral field (without the speed edge)',
              '+ expected leads (bring model)',
              '+ speed edge alone',
              '+ written analyses',
              '+ all {0} summaries']
    return emit('lcc', header, simple_rows(rows, labels))


def lay_position(colspec, rows):
    expect('position', colspec, rows, 'lcccc', 5, 5)
    # regulation names are copied from the source header by position
    header = [' & '.join(['Position of the game'] + REG['position']) + r' \\']
    ncol = 5
    body = []
    body.append(' & '.join(['Best-of-one games'] + rows[0][1:]) + r' \\')
    body.append(r'\addlinespace')
    body.append(r'\multicolumn{%d}{l}{Best-of-three series} \\' % ncol)
    for lab, r in zip([r'\quad first game', r'\quad second game', r'\quad third game or later'], rows[1:4]):
        body.append(' & '.join([lab] + r[1:]) + r' \\')
    body.append(r'\addlinespace')
    body.append(' & '.join(['All test games'] + rows[4][1:]) + r' \\')
    return emit('lcccc', header, body)


def lay_handoff(colspec, rows):
    expect('handoff', colspec, rows, 'lrccc', 10, 5)
    header = [' & '.join(['Part of the ridge member', 'Columns', st('SD of contribution', '(points)'),
                          st('Offset slope', '(SE)'), st('Joint coefficient', '(SE)')]) + r' \\']
    labels = ['Usage statistics',
              'Expected four (bring model)',
              'Strategy rules, across teams',
              'Strategy rules, within a team',
              "Damage calculator, game's field",
              'Damage calculator, neutral field',
              'Expected leads (bring model)',
              'Speed edge',
              'Written analyses',
              GAP,
              'All other columns ({0})']
    assert rows[9][1:4] == ['', '', ''], 'handoff: last row should have three empty cells'
    return emit('lrccc', header, simple_rows(rows, labels))


def lay_joint4(colspec, rows):
    expect('joint4', colspec, rows, 'lcccccccc', 4, 9)
    # spanners in the first header row; every column header in the second, bottom-aligned
    header = [
        ' & '.join(['', '', r'\multicolumn{3}{c}{Joint coefficients (SE)}', '',
                    r'\multicolumn{3}{c}{Test log-loss}']) + r' \\',
        r'\cmidrule(lr){3-5}\cmidrule(lr){7-9}',
        ' & '.join(['Regulation', st('Calibration', 'slope on', 'test (SE)'),
                    st('Other', 'columns'), st(HEADNUM['joint4'][0], 'summaries'), st('Difference', 'in SE'),
                    st('Slope', 'fitted on', 'validation'),
                    st('As', 'fitted'), 'Recalibrated', 'Stack']) + r' \\',
    ]
    return emit('lcccccccc', header, simple_rows(rows, [SRC] * 4), tabcolsep='4pt')


def split_interval(cell):
    """'value [lo, hi]' -> (value, '[lo, hi]');  a cell without an interval -> (cell, None)."""
    m = re.fullmatch(r'(\S+)\s+(\[.*\])', cell)
    if not m:
        assert '[' not in cell, cell
        return cell, None
    assert m.group(1) + ' ' + m.group(2) == cell
    return m.group(1), m.group(2)


def lay_netparts(colspec, rows):
    expect('netparts', colspec, rows, 'lccccc', 4, 6)
    header = [' & '.join(['Part of the network', st('SD', '(log-odds)'), st('Agreement', 'between', 'seeds'),
                          st('Offset', 'slope', '(SE)'), st('Joint', 'coefficient', '(SE)'),
                          st('Change in log-loss', 'if removed', r'{}[90\% interval]')]) + r' \\']
    labels = ['Ratings and first-listed term', 'Matchup summaries (linear)', 'Same-team function $h$',
              'Pairing function $g$']
    body = []
    for k, (lab, r) in enumerate(zip(labels, rows)):
        value, interval = split_interval(r[5])
        if k:
            body.append(r'\addlinespace[3pt]')
        body.append(' & '.join([label(lab, r[0])] + r[1:5] + [value]) + r' \\')
        if interval is not None:        # the interval goes on its own line beneath the value
            body.append(' & ' * 5 + interval + r' \\')
    return emit('lccccc', header, body, tabcolsep='4.5pt')


def lay_leadcheck(colspec, rows):
    expect('leadcheck', colspec, rows, 'lcc', 5, 3)
    header = [' & '.join([st("Advisor's rank of the", 'lead actually chosen', align='l'),
                          st('Share of', r'sides (\%)'),
                          st("Win rate minus sheets'", 'prediction, points (SE)')]) + r' \\']
    labels = ['First choice', '{0}nd--{1}rd', '{0}th--{1}th', '{0}th--{1}th', '{0}th--{1}th']
    return emit('lcc', header, simple_rows(rows, labels))


LAYOUTS = {
    'blocks': lay_blocks,
    'sources': lay_sources,
    'position': lay_position,
    'handoff': lay_handoff,
    'joint4': lay_joint4,
    'netparts': lay_netparts,
    'leadcheck': lay_leadcheck,
}

REG = {}       # regulation names copied from a source header row, by table
HEADNUM = {}   # unsigned numeric tokens of a source's header, by table


def source_header(path):
    text = Path(path).read_text()
    head = text[text.index(r'\toprule') + len(r'\toprule'):text.index(r'\midrule')]
    return head


def main(tables_dir):
    d = Path(tables_dir)
    found = sorted(p.name for p in d.glob('tab_*.tex'))
    total = 0
    for name, fn in LAYOUTS.items():
        src = d / f'tab_{name}.tex'
        assert src.name in found, f'{src} is missing'
        head = source_header(src)
        if name == 'position':
            # single header row: label, then four regulation names
            cells = [c.strip() for c in head.replace('\\\\', '').split('&')]
            assert len(cells) == 5, cells
            REG[name] = cells[1:]
        if name == 'joint4':
            # the only digits of the header, outside structural arguments, are those of "54 summaries"
            h = head
            for pat in STRUCT:
                h = re.sub(pat, ' ', h)
            HEADNUM[name] = UNUM.findall(h)
            assert len(HEADNUM[name]) == 1, HEADNUM[name]
        colspec, rows = parse(src)
        out = d / f'lays_{name}.tex'
        out.write_text(fn(colspec, rows))
        n = check(src, out)
        total += n
        print(f'lays_{name}.tex: {len(rows)} data rows, {n} numeric tokens match tab_{name}.tex')
    print(f'{len(LAYOUTS)} layouts written, {total} numeric tokens verified')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
