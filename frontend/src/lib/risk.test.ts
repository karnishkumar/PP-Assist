import { describe, expect, it } from "vitest";

import type { RiskScore } from "../api/types";
import {
  displayScore,
  gaugeFraction,
  presentCategory,
  rankedContributions,
  summariseFactors,
} from "./risk";

describe("gaugeFraction", () => {
  it("maps the score range linearly onto the dial", () => {
    expect(gaugeFraction(0)).toBe(0);
    expect(gaugeFraction(50)).toBe(0.5);
    expect(gaugeFraction(100)).toBe(1);
  });

  it("clamps rather than overflowing the arc", () => {
    expect(gaugeFraction(-10)).toBe(0);
    expect(gaugeFraction(140)).toBe(1);
  });

  it("treats a non-finite score as empty rather than drawing NaN into the path", () => {
    expect(gaugeFraction(Number.NaN)).toBe(0);
    expect(gaugeFraction(Number.POSITIVE_INFINITY)).toBe(1);
  });
});

describe("displayScore", () => {
  it("re-renders the one decimal place the scorer already rounded to", () => {
    // The values used here are ones the API actually sends: the scorer rounds
    // to one place before splitting the per-span contributions, so this
    // function re-renders that precision rather than rounding for the first
    // time. Half-way cases are deliberately not asserted -- 73.85 is not
    // representable in binary and `toFixed` gives "73.8" for it, which is a
    // property of the format, not a rule this project relies on.
    expect(displayScore(73.9)).toBe("73.9");
    expect(displayScore(28)).toBe("28.0");
    expect(displayScore(0)).toBe("0.0");
  });
});

describe("presentCategory", () => {
  it("has copy for every band the API can return", () => {
    for (const category of ["low", "medium", "high", "critical"] as const) {
      const presentation = presentCategory(category);
      expect(presentation.label.length).toBeGreaterThan(0);
      expect(presentation.advice.length).toBeGreaterThan(0);
    }
  });
});

describe("summariseFactors", () => {
  // The shape the scorer actually emits: a multiplier, the linkage total, a
  // density term, and one entry per rule that fired.
  const factors = {
    multiplier: 1.45,
    linkage: 0.45,
    density: 0,
    "rule.person_address": 0.2,
    "rule.person_strong_identifier": 0.25,
  };

  it("lists the rules that fired, largest bonus first", () => {
    const summary = summariseFactors({
      score: 82.1,
      category: "critical",
      per_span_contributions: {},
      factors,
    });
    expect(summary?.rules).toEqual([
      { name: "person strong identifier", bonus: 0.25 },
      { name: "person address", bonus: 0.2 },
    ]);
  });

  it("keeps the multiplier separate, because it is applied and not added", () => {
    const summary = summariseFactors({
      score: 82.1,
      category: "critical",
      per_span_contributions: {},
      factors,
    });
    expect(summary?.multiplier).toBe(1.45);
  });

  it("drops the linkage total, which is exactly the sum of the rules beside it", () => {
    const summary = summariseFactors({
      score: 82.1,
      category: "critical",
      per_span_contributions: {},
      factors,
    });
    expect(summary?.rules.map((rule) => rule.name)).not.toContain("linkage");
    const total = summary?.rules.reduce((sum, rule) => sum + rule.bonus, 0);
    expect(total).toBeCloseTo(factors.linkage, 10);
  });

  it("hides the density term while it is disabled, rather than showing a standing +0.00", () => {
    const summary = summariseFactors({
      score: 82.1,
      category: "critical",
      per_span_contributions: {},
      factors,
    });
    expect(summary?.density).toBeNull();
  });

  it("shows the density term once it has been enabled for an ablation", () => {
    const summary = summariseFactors({
      score: 40,
      category: "medium",
      per_span_contributions: {},
      factors: { multiplier: 1.1, linkage: 0, density: 0.1 },
    });
    expect(summary?.density).toBe(0.1);
  });

  it("reports nothing when no rule fired and density is off", () => {
    const summary = summariseFactors({
      score: 12,
      category: "low",
      per_span_contributions: {},
      factors: { multiplier: 1, linkage: 0, density: 0 },
    });
    expect(summary).toBeNull();
  });

  it("reports nothing when there is no risk at all", () => {
    expect(summariseFactors(null)).toBeNull();
  });
});

describe("rankedContributions", () => {
  const risk: RiskScore = {
    score: 60,
    category: "high",
    per_span_contributions: { "0": 12.5, "1": 40.0, "2": 7.5 },
    factors: {},
  };

  it("orders spans by contribution, largest first", () => {
    expect(rankedContributions(risk)).toEqual([
      [1, 40.0],
      [0, 12.5],
      [2, 7.5],
    ]);
  });

  it("returns nothing when there is no risk to explain", () => {
    expect(rankedContributions(null)).toEqual([]);
  });
});
