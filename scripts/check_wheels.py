# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Build every released package and install each one alone in a clean environment (its declared dependencies and extras,
other oraql packages from the freshly built wheels), then import all of its modules. Proves each package stands on
its own (docs/releasing.md). The umbrella oraql, which has no code, must make every package's modules import. Needs uv.
Run: python -m scripts.check_wheels"""
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from oraql.paths import PACKAGES, ROOT

IMPORT_ALL = """
import importlib, pkgutil, sys
n = 0
for sub in sys.argv[1:]:
    p = importlib.import_module("oraql." + sub)
    for m in pkgutil.walk_packages(p.__path__, "oraql." + sub + "."):
        importlib.import_module(m.name)
        n += 1
print(n)
"""


def run(*cmd, **kw) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def main() -> int:
    members = sorted(p for p in PACKAGES.iterdir() if (p / "pyproject.toml").exists())
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        dist = Path(tmp) / "dist"
        for m in members:
            run("uv", "build", "--package", m.name, "-o", str(dist), "-q", cwd=ROOT)
        for m in members:
            version = tomllib.loads((m / "pyproject.toml").read_text())["project"]["version"]
            wheel = dist / f"{m.name.replace('-', '_')}-{version}-py3-none-any.whl"
            extras = sorted(tomllib.loads((m / "pyproject.toml").read_text())["project"].get("optional-dependencies", {}))
            target = f"{m.name}[{','.join(extras)}] @ {wheel.as_uri()}" if extras else str(wheel)
            subs = sorted(d.name for p in ([m] if (m / "src").exists() else members)    # the umbrella: everything
                          if (p / "src").exists() for d in (p / "src" / "oraql").iterdir() if d.is_dir() and d.name != "__pycache__")
            env = Path(tmp) / m.name
            py = env / "bin" / "python"
            try:
                run("uv", "venv", "-q", "--python", f"{sys.version_info.major}.{sys.version_info.minor}", str(env))
                run("uv", "pip", "install", "-q", "--python", str(py), "--find-links", str(dist), target)
                n = run(str(py), "-c", IMPORT_ALL, *subs, cwd=tmp).strip()     # cwd outside the repo
                print(f"PASS {m.name}: alone in a clean environment, {n} modules of oraql.{', oraql.'.join(subs)} import")
            except subprocess.CalledProcessError as e:
                fails += 1
                print(f"FAIL {m.name}: {' '.join(map(str, e.cmd))}\n{e.stdout}{e.stderr}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
