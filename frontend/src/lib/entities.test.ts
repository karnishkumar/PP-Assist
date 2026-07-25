import { describe, expect, it } from "vitest";

import { KNOWN_ENTITY_LABELS } from "../api/types";
import { describeEntity, familyOf, prettifyLabel } from "./entities";

describe("describeEntity", () => {
  it("has a name, a family and an explanation for every modelled label", () => {
    for (const label of KNOWN_ENTITY_LABELS) {
      const descriptor = describeEntity(label);
      expect(descriptor.label.length).toBeGreaterThan(0);
      expect(descriptor.why.length).toBeGreaterThan(0);
      expect(descriptor.family).not.toBe("unknown");
    }
  });

  it("describes an unmodelled label rather than dropping it", () => {
    // Presidio contributes labels the core does not model. The scorer gives
    // them a non-zero weight for the same reason this returns a real
    // descriptor: something was found, and rendering it as nothing would
    // under-report what the engine saw.
    const descriptor = describeEntity("US_DRIVER_LICENSE");
    expect(descriptor.family).toBe("unknown");
    expect(descriptor.label).toBe("Us driver license");
    expect(descriptor.why.length).toBeGreaterThan(0);
  });

  it("treats an unmodelled label cautiously rather than dismissing it", () => {
    // The scorer gives an unmodelled label a non-zero weight so that a
    // detector can flag something real and the score still moves. The copy has
    // to agree with that, or the interface would contradict the number beside
    // it.
    expect(describeEntity("CRYPTO").why).toMatch(/cautiously/i);
  });
});

describe("familyOf", () => {
  it("puts direct identifiers and weak identifiers in different families", () => {
    expect(familyOf("UK_NI_NUMBER")).toBe("identifier");
    expect(familyOf("ORG")).toBe("weak");
    expect(familyOf("MEDICAL_CONDITION")).toBe("special");
  });
});

describe("prettifyLabel", () => {
  it("turns a wire label into readable text", () => {
    expect(prettifyLabel("IP_ADDRESS")).toBe("Ip address");
    expect(prettifyLabel("URL")).toBe("Url");
  });

  it("falls back for an empty label rather than rendering nothing", () => {
    expect(prettifyLabel("")).toBe("Flagged value");
  });
});
