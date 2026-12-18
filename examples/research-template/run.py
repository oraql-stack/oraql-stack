# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: 0BSD
"""How does the CZ pulse change the logical error of the [[4,2,2]] memory?

Sweeps three kinds of pulse (oraql's default, this project's plugin at three detuning scales, and a Pulser sequence)
over 1-3 rounds with sinter, sampled by PPVM. Results go to stats.csv; rerunning resumes from it. Plot with
    sinter plot --in stats.csv --x_func "m.rounds" --xaxis "rounds" --group_func "m.label" --subtitle "[[4,2,2]] memory" --out pl.png

Run: python run.py [max_shots]
"""
import pathlib
import sys

import sinter

from oraql.lab import experiment
from oraql.lab.sinter_ppvm import PPVMSampler

HERE = pathlib.Path(__file__).parent
PULSES = [
    dict(pulse=None, label="oraql default"),
    *[dict(pulse="my_research.pulses:ScaledDetuningCZ", params={"detuning_scale": s}, label=f"detuning x{s:g}")
      for s in (1.0, 0.98, 1.02)],
    dict(pulse=str(HERE / "pulses" / "two_pulse_pulser.json"), label="Pulser sequence"),
]


def main(max_shots: int = 200_000):
    tasks = experiment.tasks(PULSES, code="css_4_2_2", rounds=(1, 2, 3))
    stats = sinter.collect(num_workers=4, tasks=tasks, custom_decoders={"ppvm": PPVMSampler()}, max_shots=max_shots,
                           save_resume_filepath=HERE / "stats.csv", print_progress=False)
    print(f"{'pulse':18s} {'rounds':>6s} {'shots':>9s} {'acceptance':>10s} {'P_L':>10s}")
    for r in experiment.summarize(stats):
        print(f"{r['label']:18s} {r['rounds']:6d} {r['shots']:9d} {r['acceptance']:10.4f} {r['logical_error']:10.2e}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200_000)
