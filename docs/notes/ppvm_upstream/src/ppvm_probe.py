"""Empirical probes of what StimProgram accepts and how loss/leak behave on the fast path.
Output: results/ppvm_probe.txt"""
import numpy as np
from ppvm import StimProgram, sample_stim, GeneralizedTableau
out = []
def parse(s):
    try: StimProgram.parse(s); return "accepted"
    except Exception as e:
        import re; m = re.sub(r"\x1b\[[0-9;]*m", "", str(e)); return "REJECTED: " + " ".join(m.split())[:110]
cases = ["I_ERROR[loss](0.1) 0", "I_ERROR[correlated_loss](0.1,0.05,0.05) 0 1", "I_ERROR[leakage](0.1,0.2) 0",
         "I_ERROR(0.1) 0", "I_ERROR[reset_loss] 0", "I_ERROR[reset_leakage] 0", "I_ERROR[foo](0.1) 0",
         "HERALDED_ERASE(0.1) 0", "HERALDED_PAULI_CHANNEL_1(0,0,0,0.1) 0", "CORRELATED_ERROR(0.1) X0",
         "MXX 0 1", "MPP X0*X1", "T 0", "I[R_X(theta=0.25*pi)] 0", "M 0\nCX rec[-1] 1", "CX rec[-1] 0", "MR 0", "MPAD 0"]
out.append("## parse probes")
for c in cases: out.append(f"{c!r:60s} {parse(c)}")
def run(s, shots=20000):
    return sample_stim(StimProgram.parse(s), num_shots=shots, as_numpy=True, seed=3)
out.append("\n## behaviour probes (20000 shots)")
r = run("I_ERROR[loss](0.3) 0\nM 0");                    out.append(f"loss 0.3 then M: P(LOST=2)={np.mean(r[:,0]==2):.4f}")
r = run("I_ERROR[leakage](0.1,0.2) 0\nM 0");             out.append(f"leakage(0.1,0.2) then M: P(0)={np.mean(r[:,0]==0):.4f} P(1)={np.mean(r[:,0]==1):.4f} (expected 0.8 = 0.7 unleaked + 0.1 pinned-0, and 0.2 pinned-1)")
r = run("I_ERROR[leakage](0.0,1.0) 0\nR 0\nM 0");        out.append(f"leak pinned 1, then R, then M: P(1)={np.mean(r[:,0]==1):.4f}  (1.0 => R does NOT repump a leaked qubit)")
r = run("I_ERROR[loss](1.0) 0\nR 0\nM 0");               out.append(f"lost then R then M: P(LOST)={np.mean(r[:,0]==2):.4f}  (1.0 => R does not recover loss)")
r = run("I_ERROR[leakage](0.0,1.0) 0\nM 0\nM 0\nM 0");   out.append(f"leak pinned 1, repeated M: {np.unique(r,axis=0).tolist()} (pinned bit is fixed at leak time)")
r = run("X 0\nI_ERROR[leakage](0.0,1.0) 1\nCX 0 1\nM 1");  out.append(f"leaked-1 target of CX from |1>: P(1)={np.mean(r[:,0]==1):.4f} (gate skipped, stays 1)")
r = run("X 0\nI_ERROR[leakage](1.0,0.0) 0\nH 1\nCZ 0 1\nH 1\nM 1"); out.append(f"leaked-0 control of CZ, partner |+>: P(1)={np.mean(r[:,0]==1):.4f} (0 => CZ skipped entirely, no phase)")
r = run("X 0\nI_ERROR[leakage](0.0,1.0) 0\nH 1\nCZ 0 1\nH 1\nM 1"); out.append(f"leaked-1 control of CZ, partner |+>: P(1)={np.mean(r[:,0]==1):.4f} (0 => skipped, brief's 'acts as |0>' semantics)")
r = run("I_ERROR[correlated_loss](0.2,0.1,0.5) 0 1\nM 0 1")
out.append(f"correlated_loss(0.2,0.1,0.5): P(both)={np.mean((r==2).all(1)):.4f} P(only q0)={np.mean((r[:,0]==2)&(r[:,1]!=2)):.4f} P(only q1)={np.mean((r[:,1]==2)&(r[:,0]!=2)):.4f} (expect 0.2,0.1,0.1)")
r = run("I_ERROR[leakage](0.0,1.0) 0\nI_ERROR[correlated_loss](0.0,0.5,1.0) 0 1\nM 0 1")
out.append(f"leaked q0 + correlated_loss(0,0.5,1): P(q0 LOST)={np.mean(r[:,0]==2):.3f} P(q1 LOST)={np.mean(r[:,1]==2):.3f} (leaked partner takes the both-present branch, not p2)")
# Python API: reset_loss / reset_leakage
t = GeneralizedTableau(1); t.loss_channel(0,1.0); t.reset_loss_channel(0); out.append(f"API loss->reset_loss_channel->measure: {t.measure(0)!r}")
t = GeneralizedTableau(1); t.leakage_channel(0,0.0,1.0); t.reset_loss_channel(0); out.append(f"API leaked->reset_loss_channel: is_leaked={t.is_leaked(0)} (reset_loss does not clear leak)")
t = GeneralizedTableau(1); t.leakage_channel(0,0.0,1.0); t.reset_leakage_channel(0); out.append(f"API leaked->reset_leakage_channel->measure: {t.measure(0)!r}")
open("results/ppvm_probe.txt","w").write("\n".join(out)+"\n"); print("\n".join(out))
