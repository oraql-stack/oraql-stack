# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Dependency diagram: layers, contracts, external formats. Nodes and edges come from oraql.contracts.contracts."""
import json
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "oraql"  # stable clip-path ids, so reruns give identical files
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from oraql.contracts.contracts import LAYERS, CONTRACTS
from oraql.paths import DESIGN

LAYER_POS = {"L5": (4.0, 9.0), "L4": (4.0, 6.6), "L3": (4.0, 4.2), "L2": (4.0, 1.8), "L1": (4.0, -0.6), "B": (13.2, 4.2)}
CONTRACT_POS = {
    "PhysicalParameters": (2.0, 0.6), "CalibrationUpdate": (6.0, 0.6),
    "CalibrationRecord": (4.0, 3.0),
    "ProgramDocument": (2.2, 5.4), "CircuitLowering": (5.8, 5.4),
    "LogicalLowering": (4.0, 7.8),
    "NativeProgram": (9.2, 4.9), "BackendRequest": (9.2, 3.5), "BackendResult": (13.2, 7.6),
}
EXTERNAL = {  # label -> (pos, contract it attaches to)
    "ARC, Pulser Register": ((-1.6, 0.6), "PhysicalParameters"),
    "QCalEval, Qibocal": ((9.8, 0.6), "CalibrationUpdate"),
    "bloqade-circuit noise\n(GeminiNoiseModelABC)": ((-1.0, 3.0), "CalibrationRecord"),
    "Stim, OpenQASM 3,\nBloqade squin text": ((-1.2, 5.4), "ProgramDocument"),
    "QMAP, bloqade-lanes\nschedules": ((9.2, 6.3), "NativeProgram"),
    "Stim DEM, PyMatching": ((-1.0, 7.8), "LogicalLowering"),
}

def draw(path_png, path_svg=None, path_nodes=None):
    fig, ax = plt.subplots(figsize=(13.5, 8.6))
    ax.set_xlim(-3.3, 15.6); ax.set_ylim(-1.7, 10.4); ax.axis("off")
    nodes, edges = [], []

    def box(pos, w, h, text, fc, ec, fs=9, ls="-", weight="normal"):
        x, y = pos
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=fc, ec=ec, lw=1.5, ls=ls, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4, weight=weight)

    def edge(a, b, pa, pb, style="-|>", ls="-", color="#333"):
        ax.annotate("", xy=pb, xytext=pa, arrowprops=dict(arrowstyle=style, color=color, lw=1.4, ls=ls,
                                                          shrinkA=0, shrinkB=0), zorder=2)
        edges.append((a, b))

    def anchor(name, toward):
        """point on the boundary of a node facing `toward`."""
        if name in LAYER_POS:
            (x, y), (w, h) = LAYER_POS[name], (4.2, 1.2) if name != "B" else (3.2, 1.6)
        elif name in CONTRACT_POS:
            (x, y), (w, h) = CONTRACT_POS[name], (2.9, 0.62)
        else:
            (x, y), (w, h) = EXTERNAL[name][0], (2.6, 0.9)
        tx, ty = toward
        dx, dy = tx - x, ty - y
        sx = (w / 2) / abs(dx) if dx else 1e9
        sy = (h / 2) / abs(dy) if dy else 1e9
        s = min(sx, sy)
        return (x + dx * s, y + dy * s)

    def link(a, b, **kw):
        pa_c = (LAYER_POS.get(a) or CONTRACT_POS.get(a) or EXTERNAL[a][0])
        pb_c = (LAYER_POS.get(b) or CONTRACT_POS.get(b) or EXTERNAL[b][0])
        edge(a, b, anchor(a, pb_c), anchor(b, pa_c), **kw)

    for k, (x, y) in LAYER_POS.items():
        label = LAYERS[k]
        tag = k if k != "B" else "B"
        w, h = (4.2, 1.2) if k != "B" else (3.2, 1.6)
        box((x, y), w, h, f"{tag}  {label}", "#dbe9f6" if k != "B" else "#f9e2c3", "#2b5d8a" if k != "B" else "#a8651a", fs=10, weight="bold")
        nodes.append(f"{tag} {label}")
    for c in CONTRACTS:
        x, y = CONTRACT_POS[c.name]
        box((x, y), 2.9, 0.62, c.name, "#e6f4e1", "#3d7a2e", fs=9)
        nodes.append(c.name)
    for lab, (pos, _) in EXTERNAL.items():
        box(pos, 2.6, 0.9, lab, "#f3f3f3", "#777", fs=7.5, ls="--")
        nodes.append(lab.replace("\n", " "))

    # contract data flow: producer -> contract -> consumer
    flow = {
        "PhysicalParameters": ("L1", "L2"), "CalibrationUpdate": ("L1", "L2"),
        "CalibrationRecord": ("L2", "L3"),
        "CircuitLowering": ("L4", "L3"), "ProgramDocument": ("L4", "L3"),
        "LogicalLowering": ("L5", "L4"),
        "NativeProgram": ("L3", "NativeProgram_out"), "BackendRequest": (None, "B"),
        "BackendResult": ("B", "L4"),
    }
    for c, (p, q) in flow.items():
        if c == "NativeProgram":
            link("L3", c); link(c, "BackendRequest")
        elif c == "BackendRequest":
            link(c, "B")
        else:
            link(p, c); link(c, q)
    link("BackendResult", "L5")
    for lab, (_, c) in EXTERNAL.items():
        link(c, lab, style="<|-|>", ls="--", color="#777")
    ax.text(-3.2, 10.3, "Layers (blue), contracts (green), PPVM backend (orange), external formats (dashed grey)",
            fontsize=9, va="top")
    ax.text(-3.2, -1.55, "Arrows show data flow from producer to consumer. Dashed double arrows are import/export interfaces.",
            fontsize=8, color="#555")
    fig.savefig(path_png, dpi=150, bbox_inches="tight")
    if path_svg:
        fig.savefig(path_svg, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    if path_nodes:
        json.dump({"nodes": nodes, "edges": edges}, open(path_nodes, "w"), indent=1)
    return nodes, edges

if __name__ == "__main__":
    draw(f"{DESIGN}/architecture_diagram.png", f"{DESIGN}/architecture_diagram.svg", f"{DESIGN}/architecture_diagram_nodes.json")
