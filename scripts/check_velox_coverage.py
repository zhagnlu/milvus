"""Check the documented read-plan inventory against this worktree."""
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/design-docs/design_docs/20261217-velox-coverage.zh.md"


def inventory():
    driver = (ROOT / "internal/core/src/exec/Driver.cpp").read_text()
    proto = (ROOT / "pkg/proto/plan.proto").read_text()
    proto = re.sub(r"//[^\n]*|/\*.*?\*/", "", proto, flags=re.S)
    yield "Driver", set(re.findall(r"dynamic_pointer_cast<\s*const\s+plan::(\w+)", driver))
    for name in ("Expr", "OpType", "VectorType", "AggregateOp", "PlanNode",
                 "QueryPlanNode", "QueryInfo", "PlanOption"):
        block = re.search(rf"(?:enum|message)\s+{name}\s*\{{(.*?)^\}}", proto, re.M | re.S)
        if not block:
            raise ValueError(f"Missing definition of {name}")
        yield name, set(re.findall(r"\b(\w+)\s*=\s*\d+", block[1]))


def main():
    doc = DOC.read_text()
    ids = set(re.findall(r"^\| ([A-Z]\d\d) ", doc, re.M))
    table = doc.split("## 3. ", 1)[1].split("## 4. ", 1)[0]
    documented = {}
    for row in table.splitlines():
        if not row.startswith("| "):
            continue
        name, cases, items = (c.strip() for c in row.strip("|").split("|"))
        if name == "来源":
            continue
        if not cases or not set(cases.split()) <= ids:
            raise ValueError(f"Unknown regression case in {row}")
        documented.setdefault(name, set()).update(items.split())
    actual = dict(inventory())
    failed = False
    for name in sorted(actual.keys() | documented.keys()):
        expected = documented.get(name, set())
        found = actual.get(name, set())
        if not found or expected != found:
            failed = True
            print(name, "undocumented", sorted(found - expected),
                  "obsolete", sorted(expected - found))
        else:
            print(name, len(found))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
