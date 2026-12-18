"""Read repo metadata for 00_survey.md directly from shallow git clones.
Last-commit date = `git log -1 --format=%cs` on the default branch (cloned 2026-10-08).
Licence = SPDX id read from LICENSE text / pyproject, recorded in LIC below after manual check.
Usage: python survey_probe.py   (clones into /workspace/scratch/surv, writes survey_repos.csv)"""
import subprocess, csv, os, collections, pathlib
ROOT = pathlib.Path("/workspace/scratch/surv"); ROOT.mkdir(parents=True, exist_ok=True)
# repo -> (SPDX licence, evidence)
LIC = {
 "QuEraComputing/bloqade-analog": "Apache-2.0", "QuEraComputing/bloqade-circuit": "Apache-2.0",
 "QuEraComputing/bloqade-lanes": "Apache-2.0", "QuEraComputing/kirin": "Apache-2.0",
 "QuEraComputing/ppvm": "Apache-2.0", "pasqal-io/Pulser": "Apache-2.0",
 "pasqal-io/qadence": "Pasqal OSS licence (MIT-derived, per pyproject)",
 "quantumlib/Cirq": "Apache-2.0", "Qiskit/qiskit": "Apache-2.0",
 "qiskit-community/qiskit-pasqal-provider": "Apache-2.0", "NVIDIA/cuda-quantum": "Apache-2.0",
 "munich-quantum-toolkit/core": "MIT", "munich-quantum-toolkit/qmap": "MIT",
 "UCLA-VAST/Enola": "BSD-3-Clause", "nikolasibalic/ARC-Alkali-Rydberg-Calculator": "BSD-3-Clause",
 "pairinteraction/pairinteraction": "LGPL-3.0-or-later", "qutip/qutip": "BSD-3-Clause",
 "quantumlib/Stim": "Apache-2.0", "tqec/tqec": "Apache-2.0", "oscarhiggott/PyMatching": "Apache-2.0",
 "openqasm/openqasm": "Apache-2.0", "m-labs/artiq": "LGPL-3.0-or-later",
 "OxfordIonTrapGroup/ndscan": "LGPL-3.0-or-later", "qiboteam/qibocal": "Apache-2.0",
 "q-optimize/c3": "Apache-2.0", "qiskit-community/qiskit-experiments": "Apache-2.0",
 "nvidia/QCalEval": "Apache-2.0", "qua-platform/qualibrate": "none declared (no LICENSE file, GitHub reports none)",
 "QCoDeS/Qcodes": "MIT",
}
EXT = {".py":"Python",".cpp":"C++",".cc":"C++",".h":"C++",".rs":"Rust",".jl":"Julia",".cu":"CUDA",".pyx":"Cython",".js":"JS",".ts":"TS"}
rows=[]
for r,lic in LIC.items():
    d = ROOT / r.replace("/","__")
    if not d.exists():
        subprocess.run(["git","clone","-q","--depth","1",f"https://github.com/{r}",str(d)],check=True)
    date = subprocess.check_output(["git","-C",str(d),"log","-1","--format=%cs"],text=True).strip()
    c = collections.Counter(EXT[p.suffix] for p in d.rglob("*") if p.suffix in EXT and ".git" not in p.parts)
    rows.append([r,f"https://github.com/{r}",lic,date,"/".join(k for k,_ in c.most_common(2))])
with open(pathlib.Path(__file__).with_name("survey_repos.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["repo","url","licence","last_commit","top_languages"]); w.writerows(rows)
for x in rows: print(" | ".join(x))
