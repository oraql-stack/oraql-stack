// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it } from "vitest";
import { anticommutes, formatInject, multiply, parseInject, simulate, toggle, type CodeWords } from "../src/views/pauli";

const c422: CodeWords = { n: 4, checks: ["XXXX", "ZZZZ"], stabilizers: ["XXXX", "ZZZZ"], logical_z: ["ZZII", "ZIZI"], logical_x: ["XIXI", "XXII"] };

describe("pauli algebra", () => {
  it("anticommutation and products", () => {
    expect(anticommutes("XI", "ZI")).toBe(true);
    expect(anticommutes("XX", "ZZ")).toBe(false);
    expect(multiply("XI", "ZI")).toBe("YI");
    expect(multiply("XYZI", "XYZI")).toBe("IIII");
  });
  it("round-trips injections and ignores junk", () => {
    const l = parseInject("1:2:X,2:0:Z");
    expect(l).toEqual([{ round: 1, qubit: 2, pauli: "X" }, { round: 2, qubit: 0, pauli: "Z" }]);
    expect(formatInject(l)).toBe("1:2:X,2:0:Z");
    expect(parseInject("nonsense")).toEqual([]);
    expect(toggle(l, l[0])).toEqual([l[1]]);
  });
});

describe("[[4,2,2]] syndrome run", () => {
  it("a single X is detected by the Z check, once, as an event in its round", () => {
    const r = simulate(c422, parseInject("2:1:X"), 3);
    expect(r.syndrome.map(s => s[1])).toEqual([false, true, true]);          // the ZZZZ check keeps flagging
    expect(r.events.map(s => s[1])).toEqual([false, true, false]);           // but only round 2 is a detection event
    expect(r.verdict).toBe("detected");
  });
  it("XXXX is a stabilizer: harmless; XX on qubits 0,1 flips a logical without any flag", () => {
    expect(simulate(c422, parseInject("1:0:X,1:1:X,1:2:X,1:3:X"), 2).verdict).toBe("harmless");
    const r = simulate(c422, parseInject("1:0:X,1:1:X"), 2);
    expect(r.verdict).toBe("undetected-logical");
    expect(r.flipped).toEqual(["Z1"]);
  });
  it("no injection means none", () => { expect(simulate(c422, [], 2).verdict).toBe("none"); });
});
