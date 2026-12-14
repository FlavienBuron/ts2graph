"""Parser of the booktabs tables of the thesis (tables/*.tex and the tabulars typed into the chapter files).

A table becomes one or more parts (a part starts again where a row with a different column layout follows a rule,
as in the lower part of Table O.12). A part has header rows (the rows above the first \\midrule), leaf column labels
(the header texts above each column, joined), and body rows: data rows and group rows (a row with one cell that spans
the whole table, such as "AirQ"). Every cell keeps its HTML, its plain text, its numeric value and its bold flag.
"""
import csv
import io
import re

from latex import command_args, convert, read_group, strip_comments

MARKS = "†‡*"
NUM_RE = re.compile(r"^[+\-−]?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?$")


class Cell:
    __slots__ = ("html", "text", "span", "align", "bold", "italic", "num", "filled", "raw")

    def __init__(self, raw, span=1, align=None, ctx=None):
        self.raw = raw
        self.span = span
        self.align = align
        s = raw.strip()
        while s.startswith("\\quad"):
            s = s[5:].strip()
        self.bold = bool(re.fullmatch(r"\\textbf\{.*\}", s, re.S)) and _balanced_wrap(s, "\\textbf")
        self.italic = bool(re.fullmatch(r"\\textit\{.*\}", s, re.S)) and _balanced_wrap(s, "\\textit")
        self.html = convert(s, ctx, "html")
        self.text = convert(s, ctx, "text")
        self.num = parse_number(self.text)
        self.filled = False

    def is_empty(self):
        return self.text.strip() == ""


def _balanced_wrap(s, cmd):
    try:
        _, end = read_group(s, len(cmd))
        return end == len(s)
    except ValueError:
        return False


def split_value(text):
    """'17.819 (1)' -> ('17.819', '1'); '0.548†' -> ('0.548', '†'); returns (main, bracket, mark)."""
    t = text.strip()
    bracket = None
    m = re.fullmatch(r"(.*?)\s*\(([^()]*)\)", t)
    if m and m.group(1):
        t, bracket = m.group(1).strip(), m.group(2).strip()
    mark = ""
    while t and t[-1] in MARKS:
        mark = t[-1] + mark
        t = t[:-1].rstrip()
    return t, bracket, mark


def parse_number(text):
    """Numeric value of a cell for sorting and for the CSV, or None. Accepts thousands separators, a Unicode or ASCII
    minus, a leading plus, a trailing percent sign, marks (†, ‡, *) and a bracketed second value (rank, k, percentile)."""
    main, _, _ = split_value(text)
    main = main.replace("\u2009", "").replace("\u00a0", "").strip()
    pct = main.endswith("%")
    if pct:
        main = main[:-1].strip()
    if not NUM_RE.match(main):
        return None
    v = main.replace(",", "").replace("−", "-").replace("+", "")
    try:
        return float(v)
    except ValueError:
        return None


def plain_number(text):
    """CSV form of a number: no thousands separators, ASCII minus, no plus sign, no percent sign."""
    main = text.strip()
    if main.endswith("%"):
        main = main[:-1].strip()
    return main.replace(",", "").replace("−", "-").lstrip("+")


# --------------------------------------------------------------------------------------------------------------
def parse_colspec(spec):
    cols = []
    i = 0
    while i < len(spec):
        c = spec[i]
        if c in "lcr":
            cols.append(c)
            i += 1
        elif c in "pmbX":
            cols.append("l")
            i += 1
            if i < len(spec) and spec[i] == "{":
                _, i = read_group(spec, i)
        elif c in "@!><":
            i += 1
            if i < len(spec) and spec[i] == "{":
                _, i = read_group(spec, i)
        elif c == "*":
            n, j = read_group(spec, i + 1)
            sub, i = read_group(spec, j)
            cols.extend(parse_colspec(sub) * int(n))
        elif c == "S":
            cols.append("r")
            i += 1
            if i < len(spec) and spec[i] == "[":
                _, i = read_group(spec, i, "[", "]")
        else:
            i += 1
    return cols


def extract_tabular(text):
    """Returns (colspec, body) of the first tabular environment in text."""
    m = re.search(r"\\begin\{(tabular\*?|tabularx)\}", text)
    if not m:
        return None, None
    p = m.end()
    if m.group(1) in ("tabular*", "tabularx"):
        _, p = read_group(text, p)
    p = _skip_ws(text, p)
    if p < len(text) and text[p] == "[":
        _, p = read_group(text, p, "[", "]")
    spec, p = read_group(text, _skip_ws(text, p))
    end = text.find("\\end{" + m.group(1) + "}", p)
    return spec, text[p:end]


def _skip_ws(t, p):
    while p < len(t) and t[p] in " \t\n":
        p += 1
    return p


def split_top(text, sep):
    """Splits text at sep where the brace depth is zero (sep is '&' or '\\\\')."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(text):
        c = text[i]
        if c == "\\":
            if sep == "\\\\" and text.startswith("\\\\", i) and depth == 0:
                parts.append("".join(cur))
                cur = []
                i += 2
                m = re.match(r"\s*\[[^\]]*\]", text[i:])
                if m:
                    i += m.end()
                continue
            cur.append(text[i: i + 2])
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        if c == sep and depth == 0 and sep == "&":
            parts.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


RULE_RE = re.compile(r"\s*(\\(toprule|midrule|bottomrule|hline)(\[[^\]]*\])?|\\cmidrule\s*(\([^)]*\))?\s*\{[^}]*\}"
                     r"|\\addlinespace(\[[^\]]*\])?|\\cline\{[^}]*\}|\\specialrule\{[^}]*\}\{[^}]*\}\{[^}]*\}"
                     r"|\\noalign\{[^}]*\}|\\rowcolor(\[[^\]]*\])?\{[^}]*\})")


class Row:
    __slots__ = ("cells", "kind", "level", "rule_before", "space_before", "groups")

    def __init__(self, cells, kind="data"):
        self.cells = cells
        self.kind = kind          # data, group, subhead
        self.level = 1
        self.rule_before = False
        self.space_before = False
        self.groups = ()


class Part:
    def __init__(self, ncols, aligns):
        self.ncols = ncols
        self.aligns = aligns
        self.header = []          # list of rows (lists of Cell)
        self.rows = []            # Row objects (data and group rows)
        self.columns = []         # leaf labels: dict(html, text)
        self.group_names = []     # CSV names of the group columns

    def data_rows(self):
        return [r for r in self.rows if r.kind == "data"]


class Table:
    def __init__(self, parts, source=""):
        self.parts = parts
        self.source = source

    def all_cells(self):
        for part in self.parts:
            for row in part.header:
                yield from row
            for r in part.rows:
                yield from r.cells


def parse_table(text, ctx=None, source=""):
    """Parses the first tabular of text (a table file or a float body) into a Table."""
    text = strip_comments(text)
    spec, body = extract_tabular(text)
    if spec is None:
        raise ValueError(f"no tabular in {source}")
    aligns = parse_colspec(spec)
    ncols = len(aligns)
    raw_rows = []
    pending_rules, pending_space = [], False
    for chunk in split_top(body, "\\\\"):
        rest = chunk
        while True:
            m = RULE_RE.match(rest)
            if not m:
                break
            word = m.group(0).strip()
            if word.startswith("\\addlinespace"):
                pending_space = True
            elif word.startswith("\\cmidrule") or word.startswith("\\cline"):
                pending_rules.append("cmid")
            else:
                pending_rules.append(re.match(r"\\(\w+)", word).group(1))
            rest = rest[m.end():]
        if not rest.strip():
            continue
        cells = []
        for raw in split_top(rest, "&"):
            s = raw.strip()
            if s.startswith("\\multicolumn"):
                _, (n_span, col_spec, inner), _ = command_args(s, len("\\multicolumn"), 3, 0)
                al = parse_colspec(col_spec)
                cells.append(Cell(inner, span=int(n_span), align=al[0] if al else None, ctx=ctx))
            else:
                cells.append(Cell(s, ctx=ctx))
        raw_rows.append((cells, pending_rules, pending_space))
        pending_rules, pending_space = [], False

    # header: rows before the first \midrule (or the first row)
    first_mid = next((k for k, (_, rules, _) in enumerate(raw_rows) if "midrule" in rules or "hline" in rules and k > 0), None)
    if first_mid is None:
        first_mid = 1
    part = Part(ncols, aligns)
    parts = [part]
    part.header = [c for c, _, _ in raw_rows[:first_mid]]
    body_rows = raw_rows[first_mid:]
    k = 0
    while k < len(body_rows):
        cells, rules, space = body_rows[k]
        spans = [c.span for c in cells]
        if len(cells) == 1 and cells[0].span >= ncols:
            row = Row(cells, "group")
        elif any(s > 1 for s in spans) and k + 1 < len(body_rows) and \
                [c.span for c in body_rows[k + 1][0]] == spans and ("midrule" in rules or k == 0):
            # a new part with its own header row
            part = Part(ncols, aligns)
            parts.append(part)
            part.header = [cells]
            k += 1
            continue
        else:
            row = Row(cells, "data")
        row.rule_before = bool(rules) and k > 0
        row.space_before = space
        part.rows.append(row)
        k += 1

    for p in parts:
        _collapse_spans(p)
        _group_levels(p)
        _leaf_columns(p)
        _fill_down(p)
    return Table(parts, source)


def _collapse_spans(part):
    """In a part whose rows all share one column layout with spans (lower part of Table O.12), each span becomes one
    column."""
    rows = part.header + [r.cells for r in part.rows if r.kind == "data"]
    if not rows:
        return
    pattern = [c.span for c in rows[0]]
    if all(s == 1 for s in pattern) or any([c.span for c in r] != pattern for r in rows):
        return
    for c in [c for r in rows for c in r]:
        c.span = 1
    part.ncols = len(pattern)
    part.aligns = ["l"] + ["c"] * (len(pattern) - 1)


def _group_levels(part):
    """Group rows directly followed by another group row are sections (level 0); the others are groups (level 1).
    Every data row receives the titles of the section and the group it belongs to."""
    section, group = None, None
    rows = part.rows
    for idx, r in enumerate(rows):
        if r.kind != "group":
            continue
        nxt = rows[idx + 1] if idx + 1 < len(rows) else None
        r.level = 0 if (nxt is not None and nxt.kind == "group") else 1
    has_section = any(r.kind == "group" and r.level == 0 for r in rows)
    for r in rows:
        if r.kind == "group":
            if r.level == 0:
                section, group = r.cells[0].text, None
            else:
                group = r.cells[0].text
        else:
            r.groups = ((section,) if has_section else ()) + ((group,) if any(x.kind == "group" and x.level == 1 for x in rows) else ())
    names = []
    if has_section:
        names.append("Part")
    if any(x.kind == "group" and x.level == 1 for x in rows):
        titles = {x.cells[0].text for x in rows if x.kind == "group" and x.level == 1}
        names.append("Dataset" if titles <= {"AirQ", "METR-LA"} else "Group")
    part.group_names = names


def _leaf_columns(part):
    """Label of every column: the header texts above it, joined with a space where they cover the same columns and
    with ' / ' where an upper text spans several columns."""
    n = part.ncols
    stacks = [[] for _ in range(n)]
    for row in part.header:
        col = 0
        for c in row:
            for j in range(col, min(col + c.span, n)):
                if not c.is_empty():
                    stacks[j].append((col, c.span, c))
            col += c.span
    cols = []
    for j in range(n):
        groups = []
        for start, span, c in stacks[j]:
            if groups and groups[-1][0] == (start, span):
                groups[-1][1].append(c)
            else:
                groups.append(((start, span), [c]))
        html_parts = [" ".join(c.html for c in cs) for _, cs in groups]
        text_parts = [" ".join(c.text for c in cs) for _, cs in groups]
        cols.append(dict(html=" / ".join(html_parts), text=" / ".join(text_parts)))
    if cols and not cols[0]["text"]:
        cols[0] = dict(html="", text="Row")
    part.columns = cols


def _fill_down(part):
    """Fills empty cells of the leading label columns (the first two) with the value above them, within a group, so
    that a sorted table and the CSV keep the labels. Filled cells are marked and shown muted."""
    data = [r for r in part.rows if r.kind == "data" and len(r.cells) == part.ncols]
    for j in range(min(2, part.ncols)):
        vals = [r.cells[j] for r in data]
        nonempty = [c for c in vals if not c.is_empty()]
        if not nonempty or any(c.num is not None for c in nonempty):
            continue
        if len(nonempty) == len(vals):
            continue
        last, last_groups = None, None
        for r in data:
            c = r.cells[j]
            if r.groups != last_groups:
                last = None
                last_groups = r.groups
            if c.is_empty() and last is not None:
                c.html, c.text, c.filled = last.html, last.text, True
            elif not c.is_empty():
                last = c


# --------------------------------------------------------------------------------------------------------------
def part_csv(part):
    """CSV of one part: the group columns, then one column per table column; a column whose values carry a bracketed
    second value gets a second column, a column with marks (†, *) a mark column, and a percent column loses its
    percent signs (the header then says %). Empty cells stand for '–' or for an empty cell of the table."""
    data = [r for r in part.rows if r.kind == "data"]
    n = part.ncols
    layout = []
    for j in range(n):
        texts = [r.cells[j].text if j < len(r.cells) else "" for r in data]
        nonempty = [t for t in texts if t.strip() and t.strip() not in ("–", "—", "-")]
        # a second column for the bracketed values (rank, k, percentile...) as soon as one numeric cell has one
        has_bracket = any(split_value(t)[1] is not None and parse_number(t) is not None for t in nonempty)
        has_mark = any(split_value(t)[2] and parse_number(t) is not None for t in nonempty)
        pct = bool(nonempty) and all(split_value(t)[0].endswith("%") for t in nonempty)
        layout.append((has_bracket, has_mark, pct))
    header = list(part.group_names)
    for j, (b, mk, pct) in enumerate(layout):
        name = part.columns[j]["text"] if j < len(part.columns) else f"Column {j + 1}"
        if pct and "%" not in name:
            name += " (%)"
        header.append(name)
        if b:
            header.append(name + " [in brackets]")
        if mk:
            header.append(name + " [mark]")
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(header)
    for r in data:
        row = [g or "" for g in r.groups]
        for j, (b, mk, pct) in enumerate(layout):
            t = r.cells[j].text.strip() if j < len(r.cells) else ""
            if t in ("–", "—", "--"):
                t = ""
            main, bracket, mark = split_value(t)
            if parse_number(t) is not None:
                # a number: plain form, percent sign kept unless the header says (%)
                main = plain_number(main) if (pct or not main.endswith("%")) else plain_number(main) + "%"
                if not b and bracket is not None:
                    main = f"{main} ({bracket})"
                if not mk and mark:
                    main += mark
            else:
                main, bracket, mark = t, None, ""
            row.append(main)
            if b:
                row.append(bracket if bracket is not None else "")
            if mk:
                row.append(mark)
        w.writerow(row)
    return out.getvalue()


def table_numbers(table):
    """All numbers of the body cells, in reading order (used by the checks)."""
    nums = []
    for part in table.parts:
        for r in part.rows:
            for c in r.cells:
                nums.extend(re.findall(r"\d+(?:\.\d+)?", c.text.replace(",", "")))
    return nums
