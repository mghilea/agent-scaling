"""Unit test of regions.py (function-level claims): Python (parsed, and by indentation when it doesn't parse), Go, Rust.

    python3 scripts/test_regions.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import regions as R  # noqa: E402

PY = '''import os
from typing import Any

LIMIT = 3


@cache
def parse(text):
    """Parse it."""
    return text.split()


class Client:
    retries = 2

    def __init__(self, url):
        self.url = url

    @property
    def host(self):
        return self.url.split("/")[2]


def main():
    print(Client("http://x/y").host)
'''
want = {"parse": (7, 10), "Client": (13, 21), "Client.__init__": (16, 17), "Client.host": (19, 21), "main": (24, 25)}
got = {n: (a, b) for n, a, b in R.regions("m.py", PY)}
assert got == want, got
assert R.region_of(R.regions("m.py", PY), 1) == "<module>" and R.region_of(R.regions("m.py", PY), 14) == "Client"
assert R.region_of(R.regions("m.py", PY), 20) == "Client.host"
# an edit of the import lines touches the module; one across two methods touches both
assert R.touched("m.py", PY, 1, 2) == {"<module>"}
assert R.touched("m.py", PY, 17, 20) == {"Client.__init__", "Client", "Client.host"}
assert R.lines_of(PY, "        self.url = url\n") == (17, 17) and R.lines_of(PY, "return") is None
# the same file mid-edit (doesn't parse): the indentation fallback finds the same regions
broken = PY.replace("        return self.url.split", "        return self.url.split(((")
got = {n: (a, b) for n, a, b in R.regions("m.py", broken)}
assert got == want, got

GO = '''package chi

import "net/http"

type Mux struct {
    handlers map[string]http.Handler
}

// Handle registers a handler.
func (mx *Mux) Handle(pattern string, h http.Handler) {
    if h == nil {
        panic("nil handler: }")
    }
    mx.handlers[pattern] = h
}

func NewMux() *Mux {
    return &Mux{handlers: map[string]http.Handler{}}
}
'''
got = {n: (a, b) for n, a, b in R.regions("mux.go", GO)}
assert got == {"Mux": (5, 7), "Mux.Handle": (9, 15), "NewMux": (17, 19)}, got
assert R.touched("mux.go", GO, 3, 3) == {"<module>"} and R.touched("mux.go", GO, 12, 12) == {"Mux.Handle"}

RS = '''use std::fmt;

/// A point.
#[derive(Debug)]
pub struct Point {
    x: i32,
}

impl Point {
    pub fn new(x: i32) -> Self {
        Point { x }
    }

    fn norm(&self) -> i32 {
        self.x.abs()
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.x)
    }
}

fn main() {}
'''
got = {n: (a, b) for n, a, b in R.regions("p.rs", RS)}
assert got == {"Point": (3, 7), "Point.new": (10, 12), "Point.norm": (14, 16), "Point.fmt": (20, 22), "main": (25, 25)}, got
assert R.touched("p.rs", RS, 9, 9) == {"<module>"}  # the impl line itself: outside any method
assert R.names("README.md", "text") == ["<module>"]

# TypeScript: top-level declarations (doc comments included, braces in them ignored), class methods, anonymous defaults
TS = """import { a } from './a';

/**
 * Doc with braces { and ``` fences.
 */
export function foo(x: number): number {
  if (x) {
    return 1;
  }
  return 2;
}

export type Props<T> = Partial<{
  a: string;
}>;

export type Mode = 'a' | 'b';

export class C extends B {
  private n = 0;
  constructor(a: number) {
    super(a);
  }
  static make() {
    return new C(1);
  }
}
"""
got = {n: (a, b) for n, a, b in R.regions("x.ts", TS)}
assert got == {"foo": (3, 11), "Props": (13, 15), "Mode": (17, 17), "C": (19, 27), "C.constructor": (21, 23),
               "C.make": (24, 26)}, got
assert R.regions("d.ts", "export default <T>(\n  a: T,\n) => {\n  return a;\n};\n") == [("default", 1, 5)]

# changed(): the regions of the lines an edit removes, rewrites or adds; kept lines and blank lines don't count
B = "import os\n\n\ndef a():\n    return 1\n\n\ndef b():\n    return 2\n"
assert R.changed("x.py", B, B.replace("    return 1\n", "    return 1\n\n\ndef new():\n    pass\n")) == {"new"}
assert R.changed("x.py", B, B.replace("return 2", "return 3").replace("import os", "import os, sys")) == {"<module>", "b"}
assert R.changed("x.py", None, B) == R.changed("x.py", B, None) == {"<module>", "a", "b"}
assert R.changed("x.py", B, B.replace("    return 1\n", "    return 1\n    # done\n")) == {"a"}  # a trailing comment
print("regions test passed")
