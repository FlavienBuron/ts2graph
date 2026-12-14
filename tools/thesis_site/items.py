"""The tables and figures of the thesis build: every float of the compiled chapters (with its number from the .aux
files) and every item of the online appendix (number from the .aux files, LaTeX source from
chapters/online-appendix-source.tex, which is not compiled)."""
import re
from pathlib import Path

from latex import command_args, find_environments, strip_comments

CHAPTER_ORDER = ["introduction", "related-work", "preliminaries", "graph-mapping", "experimental-setup", "results",
                 "conclusion", "annex-online", "annex-impl", "annex-construction", "annex-pred-perf", "annex-topo",
                 "annex-edge", "annex-rob", "annex-additional"]


class Item:
    def __init__(self, kind, label, number, source_file, body=None):
        self.kind = kind                # 'table' or 'figure'
        self.label = label              # label cited by the text (tab:..., fig:..., otab:..., ofig:...)
        self.number = number            # '6.1', 'A.3', 'O.12'
        self.source_file = source_file
        self.body = body                # LaTeX of the float (None for an item without a float)
        self.caption = ""               # LaTeX of the long caption
        self.short = ""                 # LaTeX of the short caption (list of tables/figures, index of the site)
        self.list_text = ""             # online items: the description printed in the list of the PDF
        self.inputs = []                # \input files (tables/..., figures/...)
        self.graphics = []              # \includegraphics files
        self.inline_tabular = False
        self.tikz = False
        self.online = label.startswith(("otab:", "ofig:"))
        self.origin = ""                # online items: 'moved', 'file' or 'DATA NEEDED'
        self.float_label = None         # online items: label of the float in the source file
        self.note = ""                  # online items without a float: the description of the source file

    @property
    def anchor(self):
        return f"{self.kind}-{self.number.lower().replace('.', '-')}"

    @property
    def title(self):
        return f"{'Table' if self.kind == 'table' else 'Figure'} {self.number}"

    def sort_key(self):
        part = self.number.split(".")
        head = part[0]
        order = (0, int(head)) if head.isdigit() else ((1, 0) if head == "A" else (2, 0))
        tail = [int(x) if x.isdigit() else 0 for x in re.findall(r"\d+", ".".join(part[1:]))]
        return (self.kind != "table", order, tail)


def _caption(body):
    m = re.search(r"\\caption(?![A-Za-z])", body)
    if not m:
        return "", ""
    opts, args, _ = command_args(body, m.end(), 1, 1)
    long = args[0]
    short = opts[0] if opts else long
    return long, short


def _fill(item, body):
    item.body = body
    item.caption, item.short = _caption(body)
    item.inputs = re.findall(r"\\input\{([^}]+)\}", body)
    item.graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
    item.inline_tabular = "\\begin{tabular" in body and not any(i.startswith("tables/") for i in item.inputs)
    item.tikz = "tikzpicture" in body or any(i.startswith("figures/") for i in item.inputs)


def chapter_items(root, labels):
    """Floats of the compiled chapters, with the number of their first label."""
    root = Path(root)
    items = []
    files = [root / "chapters" / f"{c}.tex" for c in CHAPTER_ORDER]
    files += [f for f in sorted((root / "chapters").glob("*.tex")) if f not in files and f.stem != "online-appendix-source"]
    for f in files:
        if not f.exists():
            continue
        text = strip_comments(f.read_text(encoding="utf-8"))
        for env in ("table", "figure"):
            for _, _, body in find_environments(text, env):
                labs = re.findall(r"\\label\{([^}]+)\}", body)
                if not labs:
                    continue
                # the label of the float is the last one after its \caption (subfigure labels come first)
                cap = re.search(r"\\caption(?![A-Za-z])", body)
                after = re.findall(r"\\label\{([^}]+)\}", body[cap.start():]) if cap else labs
                label = after[0] if after else labs[-1]
                info = labels.get(label)
                if not info:
                    continue
                item = Item(env, label, info["number"], f.stem)
                _fill(item, body)
                items.append(item)
    return items


def online_items(root, labels):
    """Items of the online appendix, in the order of the list of chapters/annex-online.tex, with their source floats."""
    root = Path(root)
    note = (root / "chapters" / "annex-online.tex").read_text(encoding="utf-8")
    listed = re.findall(r"\\online(table|figure)\{([^}]+)\}\{", note)
    src = (root / "chapters" / "online-appendix-source.tex").read_text(encoding="utf-8")
    # source blocks: "% Table O.1 = otab:sweep-mae-airq (moved; ...)" up to the next block or section rule
    marks = list(re.finditer(r"^% (Table|Figure) (O\.\d+) = (o(?:tab|fig):[\w-]+) \(([^)]*)\)\s*$", src, re.M))
    blocks = {}
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(src)
        rule = src.find("% ----------", m.end())
        if 0 <= rule < end:
            end = rule
        blocks[m.group(3)] = (m.group(4), src[m.end(): end])
    items = []
    for kind, label in listed:
        info = labels.get(label, {"number": "O.?"})
        item = Item(kind, label, info["number"], "online-appendix-source")
        # the description printed in the PDF list
        m = re.search(r"\\online" + kind + r"\{" + re.escape(label) + r"\}\{", note)
        _, args, _ = command_args(note, m.end() - 1, 1, 0)
        item.short = item.list_text = args[0]
        origin, block = blocks.get(label, ("", ""))
        item.origin = origin.split(";")[0].strip()
        floats = list(find_environments(block, kind))
        if floats:
            _fill(item, floats[0][2])
            fl = re.findall(r"\\label\{([^}]+)\}", floats[0][2])
            item.float_label = fl[-1] if fl else None
            if not item.short:
                item.short = item.caption
        else:
            item.note = "\n".join(line[1:].strip() for line in block.splitlines() if line.startswith("%"))
            item.caption = args[0]
        items.append(item)
    return items


def moved_text(root, start_marker, end_marker):
    """A passage of chapters/online-appendix-source.tex between two comment lines (the text moved out of the PDF)."""
    src = (Path(root) / "chapters" / "online-appendix-source.tex").read_text(encoding="utf-8")
    a = src.find(start_marker)
    b = src.find(end_marker, a)
    if a < 0 or b < 0:
        return None
    return src[src.find("\n", a) + 1: b]
