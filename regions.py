"""Regions of a source file, for function-level claims in CooperBench teams (agent.py --lock-grain function).

A region is a top-level function, a class, or a method ("Class.method"; Go: "Type.Method"; Rust: "Type.method" inside
an impl block), named as a claim target path::name. Everything outside them (imports, top-level statements, constants)
is path::<module>. A line belongs to the innermost region that contains it: a method's lines to the method, the rest of
a class body to the class.

Python files are parsed with ast (decorators included); when a file doesn't parse (an edit in progress), by indentation.
Go and Rust by their definition headers and brace matching. Any other file is one region, <module>.
"""
import ast
import re

MODULE = "<module>"


def regions(path, text):
    """[(name, first line, last line)] (1-based, inclusive), innermost regions after the ones containing them."""
    if path.endswith(".py"):
        try:
            return _python(text)
        except SyntaxError:
            return _python_indent(text)
    if path.endswith(".go"):
        return _braces(text, _GO)
    if path.endswith(".rs"):
        return _braces(text, _RUST)
    return []


def region_of(regs, line):
    """The innermost region containing this line, or <module>."""
    best = None
    for name, a, b in regs:
        if a <= line <= b and (best is None or b - a < best[2] - best[1]):
            best = (name, a, b)
    return best[0] if best else MODULE


def touched(path, text, a, b):
    """The regions lines a..b of the file fall in."""
    regs = regions(path, text)
    return {region_of(regs, line) for line in range(a, b + 1)} or {MODULE}


def lines_of(text, old):
    """(first, last) line of old's one occurrence in text; None if it isn't there exactly once."""
    if not old or text.count(old) != 1:
        return None
    start = text.index(old)
    first = text.count("\n", 0, start) + 1
    return first, first + old.count("\n") - (1 if old.endswith("\n") else 0)


def names(path, text):
    """Every region's name, in file order, with <module>."""
    return [MODULE] + [n for n, _, _ in sorted(regions(path, text), key=lambda r: r[1])]


# ---- Python ------------------------------------------------------------------------------------------------------
def _span(node):
    first = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
    return first, node.end_lineno


def _python(text):
    out = []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.name, *_span(node)))
        elif isinstance(node, ast.ClassDef):
            out.append((node.name, *_span(node)))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append((f"{node.name}.{item.name}", *_span(item)))
    return out


_PY_DEF = re.compile(r"^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)")


def _python_indent(text):
    """Top-level defs and classes, and the methods directly in a class body, by indentation (decorators included)."""
    lines = text.split("\n")

    def indent(s):
        return len(s) - len(s.lstrip())

    def blank(s):
        return not s.strip() or s.lstrip().startswith("#")

    def block_end(i, ind):
        end = i
        for j in range(i + 1, len(lines)):
            if blank(lines[j]):
                continue
            if indent(lines[j]) <= ind and not lines[j].lstrip().startswith((")", "]")):
                break
            end = j
        return end

    def decorated(i, ind, floor):
        while i > floor and lines[i - 1].lstrip().startswith("@") and indent(lines[i - 1]) == ind:
            i -= 1
        return i
    out, i = [], 0
    while i < len(lines):
        m = _PY_DEF.match(lines[i])
        if not (m and indent(lines[i]) == 0):
            i += 1
            continue
        end = block_end(i, 0)
        out.append((m.group(3), decorated(i, 0, 0) + 1, end + 1))
        if m.group(2) == "class":
            body = next((indent(lines[j]) for j in range(i + 1, end + 1) if not blank(lines[j])), None)
            for j in range(i + 1, end + 1):
                mm = _PY_DEF.match(lines[j])
                if mm and mm.group(2) == "def" and indent(lines[j]) == body:
                    out.append((f"{m.group(3)}.{mm.group(3)}", decorated(j, body, i + 1) + 1, block_end(j, body) + 1))
        i = end + 1
    return out


# ---- brace languages ---------------------------------------------------------------------------------------------
_GO = [(re.compile(r"^func\s+\(\s*\w*\s*\*?\s*(\w+)[^)]*\)\s*(\w+)"), lambda m, owner: f"{m.group(1)}.{m.group(2)}"),
       (re.compile(r"^func\s+(\w+)"), lambda m, owner: m.group(1)),
       (re.compile(r"^type\s+(\w+)\s+(?:struct|interface)\b"), lambda m, owner: m.group(1))]
_RUST_FN = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]*\"\s+)?fn\s+(\w+)")
_RUST = [(re.compile(r"^\s*impl\b(?:\s*<[^>]*>)?\s+(?:[\w:<>, ]+\s+for\s+)?(?:[\w:]+::)?(\w+)"), "impl"),
         (_RUST_FN, lambda m, owner: f"{owner}.{m.group(1)}" if owner else m.group(1)),
         (re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|union)\s+(\w+)"), lambda m, owner: m.group(1))]


def _strip(line):
    """The line without string literals and // comments, for counting braces."""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])'", "''", line)
    return line.split("//", 1)[0]


def _block_end(lines, i):
    """Last line (0-based) of the block that opens at or after line i: its braces balance; a ';' before any '{' ends a
    declaration without a body."""
    depth, opened = 0, False
    for j in range(i, len(lines)):
        s = _strip(lines[j])
        if not opened and ";" in s and "{" not in s.split(";", 1)[0]:
            return j
        for ch in s:
            if ch == "{":
                depth, opened = depth + 1, True
            elif ch == "}":
                depth -= 1
                if opened and depth == 0:
                    return j
    return len(lines) - 1


def _braces(text, patterns):
    lines = text.split("\n")
    out, i, impls = [], 0, []   # impls: (owner, last line)
    while i < len(lines):
        impls = [(o, e) for o, e in impls if e >= i]
        owner = impls[-1][0] if impls else None
        for rx, name in patterns:
            m = rx.match(lines[i])
            if not m:
                continue
            end = _block_end(lines, i)
            if name == "impl":
                impls.append((m.group(1), end))
                break
            # leading attributes and doc comments belong to the definition
            start = i
            while start > 0 and lines[start - 1].strip().startswith(("#[", "///", "//")):
                start -= 1
            out.append((name(m, owner), start + 1, end + 1))
            if not impls or end >= impls[-1][1]:
                i = end
            break
        i += 1
    return out
