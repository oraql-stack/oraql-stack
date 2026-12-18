// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it } from "vitest";
import { channelLabels } from "../src/views/checks";

const P2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split(" ");

describe("channel labels", () => {
  it("name every probability of every channel kind the compiler emits", () => {
    expect(channelLabels("pauli1", 3, P2)).toEqual(["X", "Y", "Z"]);
    expect(channelLabels("pauli2", 15, P2)).toEqual(P2);
    expect(channelLabels("readout_flip", 2, P2)).toEqual(["0→1", "1→0"]);
    for (const n of [11, 14, 17, 20]) expect(channelLabels("correlated_leak_loss", n, P2)).toHaveLength(n);
    expect(channelLabels("correlated_leak_loss", 14, P2).slice(-3)).toEqual(["lone X", "lone Y", "lone Z"]);
    expect(channelLabels("correlated_leak_loss", 20, P2)[11]).toBe("shape a|00");
    expect(channelLabels("correlated_loss", 3, P2)).toHaveLength(3);
  });
});
