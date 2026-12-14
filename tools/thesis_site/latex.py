"""LaTeX helpers of the thesis site generator: reading the build (labels, citations), cutting floats out of the
chapter files, and converting LaTeX text (captions, table cells, the moved annex text) to HTML and to plain text.

Only the constructs that occur in the thesis are handled. An unknown command keeps its argument and is counted in
UNKNOWN, which the build report prints, so that a new construct shows up instead of disappearing silently.
"""
import html
import re
from collections import Counter
from pathlib import Path

UNKNOWN = Counter()

GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "ell": "ℓ",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ",
    "Psi": "Ψ", "Omega": "Ω",
}
MATH_SYMBOLS = {
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "pm": "±", "mp": "∓", "times": "×", "cdot": "·", "cap": "∩",
    "cup": "∪", "in": "∈", "notin": "∉", "to": "→", "rightarrow": "→", "leftarrow": "←", "infty": "∞",
    "approx": "≈", "neq": "≠", "ne": "≠", "sim": "∼", "dagger": "†", "ddagger": "‡", "lfloor": "⌊", "rfloor": "⌋",
    "lceil": "⌈", "rceil": "⌉", "ldots": "…", "dots": "…", "cdots": "⋯", "mid": "|", "vert": "|", "lvert": "|",
    "rvert": "|", "setminus": "∖", "subseteq": "⊆", "subset": "⊂", "emptyset": "∅", "sum": "∑", "prod": "∏",
    "prime": "′", "star": "⋆", "ast": "∗", "circ": "∘", "partial": "∂", "nabla": "∇", "forall": "∀", "exists": "∃",
    "max": "max", "min": "min", "log": "log", "exp": "exp", "arg": "arg", "argmin": "argmin", "argmax": "argmax",
    "%": "%", "{": "{", "}": "}", "_": "_", "&": "&", "#": "#", "$": "$",
}
MATH_SPACES = {"quad": " ", "qquad": "  ", ",": " ", ";": " ", ":": " ", "!": "", " ": " "}
RELATIONS = set("=<>") | {"≤", "≥", "≠", "≈", "∼", "∈", "→"}
BLACKBOARD = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ"}

TEXT_SYMBOLS = {
    "%": "%", "&": "&amp;", "_": "_", "#": "#", "$": "$", "{": "{", "}": "}", "ldots": "…", "dots": "…",
    "textendash": "–", "textemdash": "—", "S": "§", "textbackslash": "\\", "textasciitilde": "~",
    "bibrangedash": "–", "textpm": "±", "texttimes": "×", "textdegree": "°", "dag": "†", "ddag": "‡",
    "bibinitperiod": ".", "bibinitdelim": " ", "bibinithyphendelim": ".-", "bibnamedelima": " ", "bibnamedelimb": " ",
    "bibnamedelimc": " ", "bibnamedelimd": " ", "bibnamedelimi": " ", "bibdatedash": "–",
}
TEXT_SPACES = {",": " ", " ": " ", "quad": " ", "qquad": "  ", ";": " ", ":": " ", "!": "", "newline": " ",
               "linebreak": " ", "noindent": "", "centering": "", "small": "", "footnotesize": "", "scriptsize": "",
               "normalsize": "", "medskip": "", "smallskip": "", "bigskip": "", "par": " ", "relax": "",
               "phantomsection": "", "hfill": " ", "protect": "", "nobreak": "", "allowbreak": "", "xspace": "",
               "unskip": "", "ignorespaces": "", "/": "", "@": ""}
DROP_WITH_ARG = {"label", "phantom", "hphantom", "vphantom", "hspace", "vspace", "index", "addcontentsline",
                 "addlinespace", "cmidrule", "setlength", "rule", "nocite"}
KEEP_ARG = {"textrm", "textsf", "textnormal", "mbox", "text", "textup", "textmd", "ensuremath", "mathrm",
            "operatorname", "mathsf", "boldsymbol", "bm", "textsc", "MakeUppercase", "makebox", "fbox"}


# --------------------------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------------------------
def strip_comments(text):
    """Removes LaTeX comments (an unescaped % to the end of the line, with the line break when the line was only a
    comment)."""
    out = []
    for line in text.split("\n"):
        m = re.search(r"(?<!\\)%", line)
        if m:
            if line[: m.start()].strip() == "":
                continue
            line = line[: m.start()]
        out.append(line)
    return "\n".join(out)


def read_group(text, pos, open_ch="{", close_ch="}"):
    """Returns (content, end) of the balanced group that starts at text[pos] == open_ch."""
    if pos >= len(text) or text[pos] != open_ch:
        raise ValueError(f"expected {open_ch} at {pos}: {text[pos:pos + 40]!r}")
    depth, i = 0, pos
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return text[pos + 1: i], i + 1
        i += 1
    raise ValueError(f"unbalanced group at {pos}: {text[pos:pos + 60]!r}")


def skip_spaces(text, pos):
    while pos < len(text) and text[pos] in " \t\n":
        pos += 1
    return pos


def command_args(text, pos, n_mandatory, n_optional=1):
    """Reads up to n_optional [..] groups and then n_mandatory {..} groups from pos. Returns (optionals, args, end)."""
    optionals, args = [], []
    p = skip_spaces(text, pos)
    while n_optional and p < len(text) and text[p] == "[":
        content, p = read_group(text, p, "[", "]")
        optionals.append(content)
        n_optional -= 1
        p = skip_spaces(text, p)
    for _ in range(n_mandatory):
        p = skip_spaces(text, p)
        if p < len(text) and text[p] == "{":
            content, p = read_group(text, p)
        elif p < len(text) and text[p] == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", text[p:])
            content, p = m.group(0), p + m.end()
        elif p < len(text):
            content, p = text[p], p + 1
        else:
            content = ""
        args.append(content)
    return optionals, args, p


def read_labels(root):
    """Reads \\newlabel entries of main.aux and of every chapter .aux: label -> dict(number, page, title, anchor)."""
    root = Path(root)
    labels = {}
    files = [root / "main.aux"] + sorted((root / "chapters").glob("*.aux"))
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("\\newlabel{"):
                continue
            try:
                name, p = read_group(line, len("\\newlabel"))
                body, _ = read_group(line, p)
                fields, q = [], 0
                while q < len(body):
                    q = skip_spaces(body, q)
                    if q >= len(body) or body[q] != "{":
                        break
                    content, q = read_group(body, q)
                    fields.append(content)
            except ValueError:
                continue
            if name.endswith("@cref") or len(fields) < 2:
                continue
            labels[name] = dict(number=fields[0], page=fields[1], title=fields[2] if len(fields) > 2 else "",
                                anchor=fields[3] if len(fields) > 3 else "")
    return labels


def read_citations(root):
    """Citation numbers of the numeric (IEEE) style: the position of each entry in the sorted list of main.bbl,
    with a short description of the entry for the tooltip."""
    bbl = Path(root) / "main.bbl"
    cites = {}
    if not bbl.exists():
        return cites
    text = bbl.read_text(encoding="utf-8", errors="replace")
    start = text.find("\\datalist[entry]")
    end = text.find("\\enddatalist", start)
    block = text[start:end] if start >= 0 else text
    entries = re.split(r"\\entry\{", block)[1:]
    for i, e in enumerate(entries, 1):
        key = e[: e.index("}")]
        fam = re.findall(r"family=\{([^}]*)\}", e)
        title = re.search(r"\\field\{title\}\{(.*)\}\s*$", e, re.M)
        year = re.search(r"\\field\{year\}\{(\d+)\}", e)
        who = fam[0] + (" et al." if len(fam) > 2 else (" and " + fam[1] if len(fam) == 2 else "")) if fam else ""
        desc = ", ".join(x for x in [who, plain_text(title.group(1)) if title else "", year.group(1) if year else ""] if x)
        cites[key] = dict(number=i, desc=desc)
    return cites


def read_bib_entry(root, key):
    """Fields of one entry of the .bib files of the thesis (for a key that the compiled thesis no longer cites, so that
    main.bbl lacks it): dict of lower-case field names, or None."""
    for bib in sorted(Path(root).glob("*.bib")):
        text = bib.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"@\w+\{" + re.escape(key) + r"\s*,", text)
        if not m:
            continue
        depth, i = 1, m.end()
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[m.end(): i - 1]
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            p = fm.end()
            if p < len(body) and body[p] == "{":
                val, _ = read_group(body, p)
            else:
                val = re.match(r"[^,\n]*", body[p:]).group(0)
            fields.setdefault(fm.group(1).lower(), val.strip())
        return fields
    return None


def add_bib_fallbacks(root, cites, keys):
    """Adds to cites the keys missing from main.bbl, labelled by author and year ('Watts and Strogatz, 1998')."""
    for key in keys:
        if key in cites:
            continue
        f = read_bib_entry(root, key)
        if not f:
            continue
        authors = [a.strip() for a in f.get("author", "").split(" and ") if a.strip()]
        fams = [a.split(",")[0].strip() if "," in a else a.split()[-1] for a in authors]
        who = fams[0] + (" et al." if len(fams) > 2 else (" and " + fams[1] if len(fams) == 2 else "")) if fams else key
        label = f"{who}, {f.get('year', '')}".strip(", ")
        desc = ", ".join(x for x in [who, plain_text(f.get("title", "")), f.get("year", "")] if x)
        cites[key] = dict(number=None, label=label, desc=desc, bib=f)


def find_environments(text, env):
    """Yields (start, end, body) of every \\begin{env} ... \\end{env} (also env*) at any depth, without nesting."""
    pat = re.compile(r"\\begin\{" + env + r"\*?\}")
    pos = 0
    while True:
        m = pat.search(text, pos)
        if not m:
            return
        end_pat = re.compile(r"\\end\{" + env + r"\*?\}")
        e = end_pat.search(text, m.end())
        if not e:
            return
        yield m.start(), e.end(), text[m.end(): e.start()]
        pos = e.end()


def find_command(text, name, n_mandatory=1, n_optional=1):
    """Returns (optionals, args) of the first \\name in text, or None."""
    m = re.search(r"\\" + name + r"(?![A-Za-z])", text)
    if not m:
        return None
    optionals, args, _ = command_args(text, m.end(), n_mandatory, n_optional)
    return optionals, args


# --------------------------------------------------------------------------------------------------------------
# conversion
# --------------------------------------------------------------------------------------------------------------
class Context:
    """What the converter needs to resolve references: labels of the build, citation numbers, the item links of the
    site (label -> 'page.html#anchor'), aliases (labels of the moved floats -> their online labels), the PDF address."""

    def __init__(self, labels=None, cites=None, links=None, aliases=None, pdf_url=None, online_url=None):
        self.labels = labels or {}
        self.cites = cites or {}
        self.links = links or {}
        self.aliases = aliases or {}
        self.pdf_url = pdf_url
        self.online_url = online_url or ""
        self.unresolved = Counter()

    def ref(self, label):
        label = label.strip()
        label = self.aliases.get(label, label)
        info = self.labels.get(label)
        number = info["number"] if info else None
        if number is None:
            self.unresolved[label] += 1
            return "??", None
        # sub-figure labels carry only the letter; not used by the site items
        href = self.links.get(label)
        if href is None and self.pdf_url and info.get("anchor"):
            href = f"{self.pdf_url}#{info['anchor']}"
        return number, href


def _esc(s):
    return html.escape(s, quote=False)


def math_to(s, ctx=None, mode="html"):
    """Converts the content of a math environment to HTML (italic variables, sub- and superscripts) or plain text."""
    tokens = re.findall(r"\\[A-Za-z]+|\\.|[A-Za-z]|\d+(?:\.\d+)?|\s+|.", s, re.S)
    out, i = [], 0

    def emit_group(toks_text):
        return math_to(toks_text, ctx, mode)

    def next_arg(i):
        """Argument of ^, _ or a command: a {group} or a single token. Returns (text, next index)."""
        while i < len(tokens) and tokens[i].isspace():
            i += 1
        if i >= len(tokens):
            return "", i
        if tokens[i] == "{":
            depth, j = 0, i
            while j < len(tokens):
                if tokens[j] == "{":
                    depth += 1
                elif tokens[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            return "".join(tokens[i + 1: j]), j + 1
        return tokens[i], i + 1

    prev_operand = False
    while i < len(tokens):
        t = tokens[i]
        if t.isspace():
            i += 1
            continue
        if t in ("^", "_"):
            arg, i = next_arg(i + 1)
            inner = emit_group(arg)
            if mode == "html":
                tag = "sup" if t == "^" else "sub"
                out.append(f"<{tag}>{inner}</{tag}>")
            else:
                if t == "^":
                    out.append(inner)
                else:
                    out.append(inner if len(inner) <= 1 else "_" + inner)
            prev_operand = True
            continue
        if t == "{":
            arg, i = next_arg(i)
            out.append(emit_group(arg))
            prev_operand = True
            continue
        if t == "}":
            i += 1
            continue
        if t.startswith("\\"):
            name = t[1:]
            if name in GREEK:
                out.append(f"<i>{GREEK[name]}</i>" if mode == "html" and name[0].islower() and name != "ell" else GREEK[name])
                prev_operand = True
                i += 1
            elif name in ("mathrm", "text", "textrm", "operatorname", "mathsf", "textit", "mathit", "textbf",
                          "mathbf", "boldsymbol", "bm", "emph"):
                arg, i = next_arg(i + 1)
                inner = convert(arg, ctx, mode) if name.startswith("text") or name == "emph" else _esc(arg) if mode == "html" else arg
                if name in ("mathrm", "operatorname", "mathsf"):
                    inner = _esc(re.sub(r"[{}]", "", arg)) if mode == "html" else re.sub(r"[{}]", "", arg)
                if mode == "html" and name in ("textbf", "mathbf", "boldsymbol", "bm"):
                    inner = f"<b>{inner}</b>"
                if mode == "html" and name in ("textit", "mathit", "emph"):
                    inner = f"<i>{inner}</i>"
                out.append(inner)
                prev_operand = True
            elif name == "mathbb":
                arg, i = next_arg(i + 1)
                out.append(BLACKBOARD.get(arg.strip(), arg))
                prev_operand = True
            elif name in ("frac", "tfrac", "dfrac"):
                a, i = next_arg(i + 1)
                b, i = next_arg(i)
                out.append(f"{emit_group(a)}/{emit_group(b)}")
                prev_operand = True
            elif name in ("left", "right", "big", "Big", "bigl", "bigr", "Bigl", "Bigr", "displaystyle", "limits"):
                i += 1
            elif name in ("hat", "bar", "tilde", "widehat", "overline", "vec"):
                arg, i = next_arg(i + 1)
                mark = {"hat": "\u0302", "widehat": "\u0302", "bar": "\u0304", "overline": "\u0304",
                        "tilde": "\u0303", "vec": "\u20d7"}[name]
                out.append(emit_group(arg) + mark)
                prev_operand = True
            elif name in MATH_SPACES:
                out.append(MATH_SPACES[name])
                i += 1
            elif name in MATH_SYMBOLS:
                sym = MATH_SYMBOLS[name]
                if sym in RELATIONS:
                    out.append(f" {sym} " if prev_operand else sym)
                    prev_operand = False
                elif sym in ("×", "∩", "∪") and prev_operand:
                    out.append(f" {sym} ")
                    prev_operand = False
                else:
                    out.append(_esc(sym) if mode == "html" else sym)
                    prev_operand = sym not in ("±", "×", "·", "∩", "∪")
                i += 1
            elif name in ("phantom", "hphantom", "vphantom"):
                _, i = next_arg(i + 1)
            elif name in ("label", "nonumber", "notag"):
                _, i = next_arg(i + 1) if name == "label" else ("", i + 1)
            else:
                UNKNOWN["math:" + name] += 1
                out.append(name)
                i += 1
            continue
        if re.fullmatch(r"[A-Za-z]", t):
            out.append(f"<i>{t}</i>" if mode == "html" else t)
            prev_operand = True
        elif t == "-":
            out.append("−")
            prev_operand = False
        elif t == "+":
            out.append("+")
            prev_operand = False
        elif t in "=<>":
            sym = t
            if mode == "html":
                sym = _esc(t)
            out.append(f" {sym} " if prev_operand else sym)
            prev_operand = False
        elif t == "~":
            out.append(" ")
        elif t == "'":
            out.append("′")
        else:
            out.append(_esc(t) if mode == "html" else t)
            prev_operand = bool(re.fullmatch(r"[\d.]+|[)\]|]", t))
        i += 1
    res = "".join(out)
    res = re.sub(r" {2,}", " ", res)
    return res


def convert(s, ctx=None, mode="html"):
    """Converts LaTeX text to HTML (mode='html') or plain text (mode='text')."""
    ctx = ctx or Context()
    s = strip_comments(s) if "%" in s else s
    out = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+\*?|.)", s[i:])
            name = m.group(1)
            j = i + m.end()
            text, j = _command(name, s, j, ctx, mode)
            out.append(text)
            i = j
            continue
        if c == "$":
            display = s.startswith("$$", i)
            k = s.find("$$" if display else "$", i + (2 if display else 1))
            while k > 0 and s[k - 1] == "\\":
                k = s.find("$", k + 1)
            if k < 0:
                k = n
            out.append(math_to(s[i + (2 if display else 1): k], ctx, mode))
            i = k + (2 if display else 1)
            continue
        if c == "{" or c == "}":
            i += 1
            continue
        if c == "~":
            out.append("\u00a0" if mode == "html" else " ")
            i += 1
            continue
        if s.startswith("---", i):
            out.append("—")
            i += 3
            continue
        if s.startswith("--", i):
            out.append("–")
            i += 2
            continue
        if s.startswith("``", i):
            out.append("“")
            i += 2
            continue
        if s.startswith("''", i):
            out.append("”")
            i += 2
            continue
        if c == "\n":
            out.append(" ")
            i += 1
            continue
        out.append(_esc(c) if mode == "html" else c)
        i += 1
    res = "".join(out)
    res = re.sub(r"[ \t]{2,}", " ", res)
    return res.strip()


def _link(text, href, mode):
    if mode != "html" or not href:
        return text
    return f'<a href="{html.escape(href)}">{text}</a>'


def _command(name, s, j, ctx, mode):
    """Converts one command whose name ends at s[j]. Returns (text, end)."""
    def args(nm, no=1):
        o, a, e = command_args(s, j, nm, no)
        return o, a, e

    if name in ("textbf", "textit", "emph", "texttt", "underline", "textsl"):
        _, a, e = args(1, 0)
        inner = convert(a[0], ctx, mode)
        if mode == "html":
            tag = {"textbf": "strong", "textit": "em", "emph": "em", "texttt": "code", "underline": "u",
                   "textsl": "em"}[name]
            return f"<{tag}>{inner}</{tag}>", e
        return inner, e
    if name == "textsuperscript":
        _, a, e = args(1, 0)
        inner = convert(a[0], ctx, mode)
        return (f"<sup>{inner}</sup>" if mode == "html" else inner), e
    if name in ("ref", "autoref", "cref", "Cref", "eqref", "pageref"):
        _, a, e = args(1, 0)
        parts = []
        for lab in a[0].split(","):
            number, href = ctx.ref(lab)
            if name == "eqref":
                number = f"({number})"
            parts.append(_link(_esc(number) if mode == "html" else number, href, mode))
        return ", ".join(parts), e
    if name in ("cite", "citep", "citet", "parencite", "textcite", "autocite"):
        o, a, e = args(1, 1)
        nums, descs = [], []
        for key in a[0].split(","):
            key = key.strip()
            info = ctx.cites.get(key)
            if info:
                nums.append(str(info.get("label", info["number"])))
                descs.append(info["desc"])
            else:
                ctx.unresolved["cite:" + key] += 1
                nums.append("?")
        inner = ", ".join(nums)
        if o:
            inner += ", " + convert(o[0], ctx, mode)
        if mode == "html":
            return f'<span class="cite" title="{html.escape("; ".join(descs))}">[{inner}]</span>', e
        return f"[{inner}]", e
    if name == "url":
        _, a, e = args(1, 0)
        url = a[0].strip()
        return (f'<a href="{html.escape(url)}">{_esc(url)}</a>' if mode == "html" else url), e
    if name == "href":
        _, a, e = args(2, 0)
        url = a[0].replace("\\onlineurl", ctx.online_url)
        return _link(convert(a[1], ctx, mode), url, mode), e
    if name == "onlineurl":
        return ctx.online_url, j
    if name == "expandafter":
        # \expandafter\url\expandafter{\onlineurl}
        m = re.match(r"\\url\\expandafter\{\\onlineurl\}", s[j:])
        if m:
            url = ctx.online_url
            return (f'<a href="{html.escape(url)}">{_esc(url)}</a>' if mode == "html" else url), j + m.end()
        return "", j
    if name == "onlineapp":
        return "online appendix", j
    if name == "onlinepage":
        _, a, e = args(2, 0)
        return _link(convert(a[1], ctx, mode), f"{a[0]}.html", mode), e
    if name in ("footnote", "footnotetext"):
        _, a, e = args(1, 1)
        return " (" + convert(a[0], ctx, mode) + ")", e
    if name in ("caption", "paragraph", "subsection", "section", "subsubsection", "chapter"):
        o, a, e = args(1, 1)
        return convert(a[0], ctx, mode), e
    if name in DROP_WITH_ARG:
        o, a, e = args(1 if name not in ("cmidrule",) else 1, 1)
        if name == "cmidrule":
            m = re.match(r"\s*(\([^)]*\))?\s*\{[^}]*\}", s[j:])
            return "", j + (m.end() if m else 0)
        if name == "addlinespace":
            m = re.match(r"\s*(\[[^\]]*\])?", s[j:])
            return "", j + (m.end() if m else 0)
        if name == "setlength":
            _, a, e = args(2, 0)
        return "", e
    if name in KEEP_ARG:
        _, a, e = args(1, 0)
        return convert(a[0], ctx, mode), e
    if name == "multicolumn":
        _, a, e = args(3, 0)
        return convert(a[2], ctx, mode), e
    if name == "multirow":
        o, a, e = args(3, 1)
        return convert(a[2], ctx, mode), e
    if name in TEXT_SYMBOLS:
        sym = TEXT_SYMBOLS[name]
        return (sym if mode == "html" else html.unescape(sym)), j
    if name in TEXT_SPACES:
        return TEXT_SPACES[name], j
    if name in GREEK:
        return GREEK[name], j
    if name in MATH_SYMBOLS:
        return MATH_SYMBOLS[name], j
    if name == "\\":
        m = re.match(r"\s*\[[^\]]*\]", s[j:])
        return " ", j + (m.end() if m else 0)
    if name in ("item",):
        return " ", j
    if name in ("begin", "end"):
        _, a, e = args(1, 0)
        if name == "begin" and a[0] in ("itemize", "enumerate"):
            m = re.match(r"\s*\[[^\]]*\]", s[e:])
            e += m.end() if m else 0
        return " ", e
    if name in ("toprule", "midrule", "bottomrule", "hline"):
        return "", j
    if name in ("lfloor", "rfloor"):
        return MATH_SYMBOLS[name], j
    if name in ("onlinetable", "onlinefigure"):
        _, a, e = args(2, 0)
        return convert(a[1], ctx, mode), e
    UNKNOWN[name] += 1
    return "", j


def plain_text(s, ctx=None):
    return convert(s, ctx, "text")


def html_text(s, ctx=None):
    return convert(s, ctx, "html")
