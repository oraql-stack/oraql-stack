# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The released packages under packages/ (docs/modularity.md, docs/releasing.md). Each package's pyproject.toml is the
source of truth: its code may import only the third-party libraries it declares, the oraql namespace stays a PEP 420
namespace, and all packages share one version. The umbrella `oraql` has no code and installs the others; release.yml
publishes each package from its own environment. Cross-package imports are checked by import-linter (pyproject.toml)."""
import ast
import re
import subprocess
import sys
import tomllib

import pytest

from oraql.paths import PACKAGES, ROOT

MEMBERS = sorted(p for p in PACKAGES.iterdir() if (p / "pyproject.toml").exists())
NAMES = [p.name for p in MEMBERS]
UMBRELLA = "oraql"           # metadata only: every other package at the shared version
CODE = [m for m in MEMBERS if m.name != UMBRELLA]
CODE_NAMES = [m.name for m in CODE]
# PyPI trusted-publisher environment of each distribution, as registered on PyPI (docs/releasing.md)
ENVIRONMENT = {"oraql": "pypi"} | {n: "pypi-" + n.removeprefix("oraql-") for n in NAMES if n != UMBRELLA}
# distribution name -> import name, where they differ
IMPORT_NAME = {"ARC-Alkali-Rydberg-Calculator": "arc", "pulser-core": "pulser", "cirq-core": "cirq", "vl-convert-python": "vl_convert"}
DATA_DIRS = {"ref"}          # oraql/logical/ref holds PPVM example source read as text, not imported
UNDECLARED_OK = {"oraql-ppvm": {"ppvm"}}   # not on PyPI (the PyPI "ppvm" is unrelated): docs/ppvm.md
OWNER = "Jacob M. Taylor"    # copyright holder: LICENSE appendix, NOTICE, package authors, SPDX headers
HEADER_ROOTS = ["packages", "src", "scripts", "tests", "examples", "notebooks", "oraql-visualizer", "design/templates",
                "third_party/fetch_papers.sh"]
HEADER_EXT = (".py", ".sh", ".ts", ".js", ".css")
PPVM_COPY = "packages/oraql-qec/src/oraql/logical/ref/ppvm_msd_example.py"   # PPVM's msd.py; see NOTICE
TEMPLATE = "examples/research-template/"   # 0BSD (its LICENSE), so a copy needs no notice


def meta(member) -> dict:
    return tomllib.loads((member / "pyproject.toml").read_text())["project"]


def dist(req: str) -> str:
    return re.split(r"[\s<>=!~;\[]", req, maxsplit=1)[0]


def declared(member) -> set:
    m = meta(member)
    reqs = m.get("dependencies", []) + [r for rs in m.get("optional-dependencies", {}).values() for r in rs]
    return {IMPORT_NAME.get(dist(r), dist(r).replace("-", "_").lower()) for r in reqs}


def third_party(member) -> dict[str, set]:
    found: dict[str, set] = {}
    src = member / "src"
    for f in src.rglob("*.py"):
        if DATA_DIRS & set(f.relative_to(src).parts):
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for n in names:
                top = n.split(".")[0]
                if top not in sys.stdlib_module_names and top not in ("oraql", "__future__"):
                    found.setdefault(top, set()).add(str(f.relative_to(src)))
    return found


def test_members_found():
    assert NAMES == ["oraql", "oraql-atoms", "oraql-contracts", "oraql-lab", "oraql-native", "oraql-ppvm", "oraql-qec"]
    assert all(any((m / "src").rglob("*.py")) for m in CODE)
    assert not (PACKAGES / UMBRELLA / "src").exists(), "the umbrella has no code"


@pytest.mark.parametrize("member", CODE, ids=CODE_NAMES)
def test_third_party_imports_are_declared(member):
    ok = declared(member) | UNDECLARED_OK.get(member.name, set())
    extra = {m: sorted(fs) for m, fs in third_party(member).items() if m not in ok}
    assert not extra, f"{member.name} imports third-party modules missing from its pyproject.toml: {extra}"


@pytest.mark.parametrize("member", MEMBERS, ids=NAMES)
def test_oraql_is_a_namespace(member):
    assert not (member / "src" / "oraql" / "__init__.py").exists(), "an oraql/__init__.py would hide the other packages"


def test_one_shared_version():
    versions = {m.name: meta(m)["version"] for m in MEMBERS}
    assert len(set(versions.values())) == 1, versions
    v = next(iter(versions.values()))
    assert f"\nversion: {v}\n" in (ROOT / "CITATION.cff").read_text(), "CITATION.cff version"
    for m in MEMBERS:
        for r in meta(m).get("dependencies", []) + [r for rs in meta(m).get("optional-dependencies", {}).values() for r in rs]:
            if dist(r) in versions:
                assert re.fullmatch(rf"{dist(r)}(\[[\w,]+\])?=={re.escape(v)}", r), f"{m.name}: {r} must pin the shared version {v}"


def test_umbrella_installs_every_package_and_forwards_lab_extras():
    m = meta(PACKAGES / UMBRELLA)
    assert sorted(dist(r) for r in m["dependencies"]) == sorted(CODE_NAMES)
    lab = meta(PACKAGES / "oraql-lab").get("optional-dependencies", {})
    assert m["optional-dependencies"] == {x: [f"oraql-lab[{x}]=={m['version']}"] for x in lab}


def test_release_publishes_each_package_from_its_own_environment():
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text()
    jobs = dict(re.findall(r"- \{ package: ([\w-]+), environment: ([\w-]+) \}", text))
    assert jobs == ENVIRONMENT
    assert "fail-fast: false" in text and "environment: ${{ matrix.environment }}" in text


def test_license_copies_are_identical():
    text = (ROOT / "LICENSE").read_text()
    assert f"   Copyright 2026 {OWNER}\n" in text
    for m in MEMBERS:
        assert (m / "LICENSE").read_text() == text, m.name


def test_every_package_ships_the_notice_and_names_its_author():
    """Apache-2.0 section 4(d): the NOTICE travels with the code. oraql-qec ships a copy of a PPVM example, so its NOTICE
    is the root one, which carries PPVM's; the others carry the copyright lines only."""
    root = (ROOT / "NOTICE").read_text()
    head = "\n".join(root.split("\n")[:4]) + "\n"
    assert head == f"oraql-stack\nCopyright 2026 {OWNER}\n\nLicensed under the Apache License, Version 2.0 (see LICENSE).\n"
    assert "Copyright 2026 The PPVM Authors." in root
    for m in MEMBERS:
        assert (m / "NOTICE").read_text() == (root if m.name == "oraql-qec" else head), m.name
        assert meta(m)["license-files"] == ["LICENSE", "NOTICE"], m.name
        assert meta(m)["authors"] == [{"name": OWNER}], m.name


def test_source_files_carry_the_spdx_header():
    """Every tracked source file starts with the SPDX copyright and license lines (after a shebang, a doctype or a
    jupytext block). The PPVM example copied into oraql-qec keeps PPVM's copyright; the research template is 0BSD."""
    files = subprocess.run(["git", "ls-files", *HEADER_ROOTS], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    files = [f for f in files if f.endswith(HEADER_EXT) or f == "oraql-visualizer/index.html"]
    assert len(files) > 250
    missing = []
    for f in files:
        top = (ROOT / f).read_text()[:2000]
        owner = "2026 The PPVM Authors" if f == PPVM_COPY else f"2026 {OWNER}"
        spdx = "0BSD" if f.startswith(TEMPLATE) else "Apache-2.0"
        if f"SPDX-FileCopyrightText: {owner}" not in top or not re.search(rf"SPDX-License-Identifier: {spdx}\b", top):
            missing.append(f)
    assert not missing, f"no SPDX header (add the two lines of any source file): {missing}"
    assert (ROOT / TEMPLATE / "LICENSE").read_text().startswith(f"BSD Zero Clause License\n\nCopyright (C) 2026 {OWNER}\n")


def test_every_subpackage_belongs_to_one_package():
    owner: dict[str, str] = {}
    for m in CODE:
        for d in (m / "src" / "oraql").iterdir():
            if d.is_dir() and d.name != "__pycache__":
                assert d.name not in owner, f"oraql.{d.name} is in {owner.get(d.name)} and {m.name}"
                owner[d.name] = m.name
    reference = {d.name for d in (ROOT / "src" / "oraql").iterdir() if d.is_dir() and d.name != "__pycache__"}
    assert reference == {"testing"} and not reference & set(owner)
