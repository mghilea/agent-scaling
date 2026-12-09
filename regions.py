"""Regions of a source file, for function-level claims in CooperBench teams (agent.py --lock-grain function).

A region is a top-level function, a class, or a method ("Class.method"; Go: "Type.Method"; Rust: "Type.method" inside
an impl block), named as a claim target path::name. Everything outside them (imports, top-level statements, constants)
is path::<module>. A line belongs to the innermost region that contains it: a method's lines to the method, the rest of
a class body to the class.

Python files are parsed with ast (decorators included); when a file doesn't parse (an edit in progress), by indentation.
Go and Rust by their definition headers and brace matching; TypeScript and JavaScript the same way, for top-level
declarations (function, class, const/let/var, interface, type, enum) and the methods directly in a class body. Any other
file is one region, <module>.

changed(path, before, after) gives the regions an edit changes (the enforced function locks, --lock-grain function-only).

With imports=True (agent.py --shared-imports, user 2026-12-09) a file's import statements are a region of their own,
path::<imports>, and <module> is the rest of the code outside functions and classes: Python's top-level imports (and
top-level if/try blocks of nothing but imports, e.g. `if TYPE_CHECKING:`), Go's import declarations, Rust's top-level
use and extern crate, TypeScript's and JavaScript's import statements and re-exports (export ... from).
"""
import ast
import difflib
import re

MODULE = "<module>"
IMPORTS = "<imports>"


def regions(path, text, imports=False):
    """[(name, first line, last line)] (1-based, inclusive), innermost regions after the ones containing them; with
    imports, each import statement as an <imports> region."""
    out = _regions(path, text)
    return out + [(IMPORTS, a, b) for a, b in import_spans(path, text)] if imports else out


def _regions(path, text):
    if path.endswith(".py"):
        try:
            return _python(text)
        except SyntaxError:
            return _python_indent(text)
    if path.endswith(".go"):
        return _braces(text, _GO)
    if path.endswith(".rs"):
        return _braces(text, _RUST)
    if path.endswith(_TS_EXT):
        return _ts(text)
    return []


def region_of(regs, line):
    """The innermost region containing this line, or <module>."""
    best = None
    for name, a, b in regs:
        if a <= line <= b and (best is None or b - a < best[2] - best[1]):
            best = (name, a, b)
    return best[0] if best else MODULE


def touched(path, text, a, b, imports=False):
    """The regions lines a..b of the file fall in."""
    regs = regions(path, text, imports)
    return {region_of(regs, line) for line in range(a, b + 1)} or {MODULE}


def lines_of(text, old):
    """(first, last) line of old's one occurrence in text; None if it isn't there exactly once."""
    if not old or text.count(old) != 1:
        return None
    start = text.index(old)
    first = text.count("\n", 0, start) + 1
    return first, first + old.count("\n") - (1 if old.endswith("\n") else 0)


def changed(path, before, after, imports=False):
    """The regions an edit changes: those of the non-blank lines it removes or rewrites (where they were in the file
    before) and of the non-blank lines it adds (where they are in the file after). Lines it leaves as they were, like the
    text around an insertion, don't count, so adding a function between two others changes only the new one. before is
    None for a new file, after None for a deleted one. An edit of blank lines only changes the region it is in."""
    a = before.split("\n") if before is not None else []
    b = after.split("\n") if after is not None else []
    lo = 0   # the common first and last lines, left out of the diff
    while lo < min(len(a), len(b)) and a[lo] == b[lo]:
        lo += 1
    hi = 0
    while hi < min(len(a), len(b)) - lo and a[len(a) - 1 - hi] == b[len(b) - 1 - hi]:
        hi += 1
    ra = regions(path, before, imports) if before else []
    rb = regions(path, after, imports) if after else []
    out = set()
    sm = difflib.SequenceMatcher(None, a[lo:len(a) - hi], b[lo:len(b) - hi], autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        out |= {region_of(ra, lo + i + 1) for i in range(i1, i2) if a[lo + i].strip()}
        out |= {region_of(rb, lo + j + 1) for j in range(j1, j2) if b[lo + j].strip()}
    if not out and (a != b):  # blank lines only
        out.add(region_of(ra, lo + 1) if a else region_of(rb, lo + 1))
    return out


def names(path, text, imports=False):
    """Every region's name, in file order, with <module> (and <imports>)."""
    return [MODULE] + ([IMPORTS] if imports else []) + [n for n, _, _ in sorted(_regions(path, text), key=lambda r: r[1])]


# ---- import statements (imports=True) ----------------------------------------------------------------------------
def import_spans(path, text):
    """[(first line, last line)] of each top-level import statement (1-based, inclusive)."""
    if path.endswith(".py"):
        try:
            return _py_imports(text)
        except SyntaxError:
            return _py_imports_indent(text)
    if path.endswith(".go"):
        return _go_imports(text)
    if path.endswith(".rs"):
        return _rs_imports(text)
    if path.endswith(_TS_EXT):
        return _ts_imports(text)
    return []


def _py_only_imports(nodes):
    """Statements that only import (or set a flag): a block of them is an import block (if TYPE_CHECKING:, try/except
    ImportError)."""
    for n in nodes:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(n.value, ast.Constant):
            continue
        if isinstance(n, ast.If) and _py_only_imports(n.body + n.orelse):
            continue
        if isinstance(n, ast.Try) and _py_only_imports(n.body + n.orelse + n.finalbody +
                                                       [s for h in n.handlers for s in h.body]):
            continue
        return False
    return True


def _py_imports(text):
    out = []
    for n in ast.parse(text).body:
        if isinstance(n, (ast.Import, ast.ImportFrom)) or (
                isinstance(n, (ast.If, ast.Try)) and any(isinstance(x, (ast.Import, ast.ImportFrom)) for x in ast.walk(n))
                and _py_only_imports([n])):
            out.append((n.lineno, n.end_lineno))
    return out


def _py_imports_indent(text):
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        line = lines[i]
        if re.match(r"^(import\s|from\s+\S+\s+import\b)", line):
            j = i
            if "(" in line and ")" not in line:
                while j + 1 < len(lines) and ")" not in lines[j]:
                    j += 1
            while lines[j].rstrip().endswith("\\") and j + 1 < len(lines):
                j += 1
            out.append((i + 1, j + 1))
            i = j
        i += 1
    return out


def _go_imports(text):
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        if re.match(r"^import\s*\(", lines[i]):
            j = i
            while j + 1 < len(lines) and not lines[j].strip().startswith(")"):
                j += 1
            out.append((i + 1, j + 1))
            i = j
        elif re.match(r"^import\s", lines[i]):
            out.append((i + 1, i + 1))
        i += 1
    return out


def _rs_imports(text):
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        if re.match(r"^(?:pub(?:\([^)]*\))?\s+)?use\s|^extern\s+crate\s", lines[i]):
            j = i
            while j + 1 < len(lines) and not lines[j].split("//")[0].rstrip().endswith(";"):
                j += 1
            out.append((i + 1, j + 1))
            i = j
        i += 1
    return out


_TS_IMPORT = re.compile(r"^(?:import\b(?!\s*\()|export\s+(?:type\s+)?(?:\*|\{))")
_TS_FROM_END = re.compile(r"""\bfrom\s*['"][^'"]*['"]\s*;?\s*(?://.*)?$""")
_TS_BARE = re.compile(r"""^import\s*['"][^'"]*['"]\s*;?\s*(?://.*)?$""")
_TS_NEXT = re.compile(r"^(?:import|export|const|let|var|function|class|interface|type|enum|declare|async|@)\b")


def _ts_imports(text):
    """import statements (import x from 'y', import 'y', multi-line import { ... } from 'y') and re-exports (export * from
    'y', export { a } from 'y'); an export { a } without from is not one."""
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        if _TS_IMPORT.match(lines[i]):
            if _TS_BARE.match(lines[i]):
                out.append((i + 1, i + 1))
            else:
                j = i
                while j < len(lines) and not _TS_FROM_END.search(lines[j]) and (j == i or not _TS_NEXT.match(lines[j])):
                    j += 1
                if j < len(lines) and _TS_FROM_END.search(lines[j]):
                    out.append((i + 1, j + 1))
                    i = j
        i += 1
    return out


# ---- Python ------------------------------------------------------------------------------------------------------
def _span(node):
    first = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
    return first, node.end_lineno


def _python(text):
    lines = text.split("\n")

    def span(node):  # ast leaves out comments after a body's last statement: indented under the def, they are its
        first, last = _span(node)
        ind = len(lines[node.lineno - 1]) - len(lines[node.lineno - 1].lstrip())
        j = last
        while j < len(lines) and (not lines[j].strip() or (lines[j].lstrip().startswith("#")
                                                            and len(lines[j]) - len(lines[j].lstrip()) > ind)):
            if lines[j].strip():
                last = j + 1
            j += 1
        return first, last
    out = []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.name, *span(node)))
        elif isinstance(node, ast.ClassDef):
            out.append((node.name, *span(node)))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append((f"{node.name}.{item.name}", *span(item)))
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


# ---- TypeScript / JavaScript --------------------------------------------------------------------------------------
_TS_EXT = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")
_TS_TOP = re.compile(r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?(?:abstract\s+)?"
                     r"(?:function\s*\*?\s*(?P<f>[A-Za-z_$][\w$]*)|class\s+(?P<c>[A-Za-z_$][\w$]*)"
                     r"|(?:const|let|var)\s+(?:enum\s+)?(?P<v>[A-Za-z_$][\w$]*)|interface\s+(?P<i>[A-Za-z_$][\w$]*)"
                     r"|type\s+(?P<t>[A-Za-z_$][\w$]*)|enum\s+(?P<e>[A-Za-z_$][\w$]*)"
                     r"|(?:namespace|module)\s+(?P<n>[A-Za-z_$][\w$]*))")
_TS_DEFAULT = re.compile(r"^export\s+default\s+(?:async\s+)?(?:<|\(|function\s*\*?\s*\(|[A-Za-z_$][\w$]*\s*=>)")  # anonymous
_TS_METHOD = re.compile(r"^(\s+)(?:(?:public|private|protected|static|readonly|async|override|abstract|declare|get|set)\s+)*"
                        r"\*?\s*(?:#)?([A-Za-z_$][\w$]*)\s*[?!]?\s*(?:<[^>]*>)?\s*\(")
_TS_NOT_METHOD = {"if", "for", "while", "switch", "catch", "return", "typeof", "new", "await", "super", "with", "do",
                  "else", "throw", "yield", "delete", "void", "case"}


def _ts_strip(line):
    """The line without string literals and // comments, for counting braces."""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])*'", "''", line)
    line = re.sub(r"`(?:\\.|[^`\\])*`", "``", line)
    return line.split("//", 1)[0]


def _ts_code(lines):
    """The lines with comments (// and multi-line /* */) and string literals blanked, for counting brackets."""
    out, in_comment = [], False
    for line in lines:
        code, k = "", 0
        while k < len(line):
            if in_comment:
                e = line.find("*/", k)
                if e < 0:
                    k = len(line)
                else:
                    in_comment, k = False, e + 2
                continue
            b = line.find("/*", k)
            if b < 0:
                code += line[k:]
                break
            code += line[k:b]
            in_comment, k = True, b + 2
        out.append(_ts_strip(code))
    return out


def _ts_block_end(lines, i):
    """Last line (0-based) of the declaration that starts at line i: its braces (and brackets and parentheses) balance;
    a ';' at depth 0, or a line at depth 0 that the next line doesn't continue, ends one without a body."""
    depth, opened = 0, False
    for j in range(i, len(lines)):
        s = lines[j]
        for ch in s:
            if ch in "{([":
                depth, opened = depth + 1, True
            elif ch in "})]":
                depth -= 1
            elif ch == ";" and depth == 0:
                return j
        if depth <= 0 and opened:
            nxt = lines[j + 1].lstrip() if j + 1 < len(lines) else ""
            if not nxt.startswith((".", "?", ":", "|", "&", "=>", ">", "as ", "satisfies ")) \
                    and not s.rstrip().endswith(("=", "=>", ",", "|", "&", "(")):
                return j
        if depth <= 0 and not opened and not s.rstrip().endswith(("=", "=>", ",", "|", "&", "(", "<")) and s.strip():
            nxt = lines[j + 1].lstrip() if j + 1 < len(lines) else ""
            if not nxt.startswith((".", "?", ":", "|", "&", "=>", "{", "(", "<", ">")):
                return j
    return len(lines) - 1


def _ts(text):
    raw = text.split("\n")
    lines = _ts_code(raw)   # brackets are counted on these; declarations are matched on them too (not in comments)
    out, i = [], 0
    while i < len(lines):
        m = _TS_TOP.match(lines[i])
        if m:
            kind = next(k for k in "fcvitne" if m.group(k))
            name = m.group(kind)
        elif _TS_DEFAULT.match(lines[i]):
            kind, name = "f", "default"
        else:
            i += 1
            continue
        end = _ts_block_end(lines, i)
        start = i
        while start > 0 and raw[start - 1].strip().startswith(("@", "/**", "*", "*/", "//")) \
                and not raw[start - 1].startswith(("}", ")")):
            start -= 1
        out.append((name, start + 1, end + 1))
        if kind == "c":   # methods directly in the class body
            body = next((len(lines[j]) - len(lines[j].lstrip()) for j in range(i + 1, end + 1) if lines[j].strip()
                         and not lines[j].strip().startswith("}")), None)
            j = i + 1
            while j <= end:
                mm = _TS_METHOD.match(lines[j])
                if mm and len(mm.group(1)) == body and mm.group(2) not in _TS_NOT_METHOD:
                    e = min(_ts_block_end(lines, j), end)
                    out.append((f"{name}.{mm.group(2)}", j + 1, e + 1))
                    j = e + 1
                    continue
                j += 1
        i = end + 1
    return out
