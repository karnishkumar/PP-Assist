import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { QueryResponse } from "../api/types";
import { ResponsePanel } from "./ResponsePanel";

const RAW = "Email ada@example.com about the invoice.";
const SANITIZED = "Email [EMAIL_1] about the invoice.";

function aResult(overrides: Partial<QueryResponse> = {}): QueryResponse {
  return {
    session_id: "s1",
    interaction_id: 1,
    privacy_on: true,
    semantic_used: false,
    spans: [],
    risk: { score: 18, category: "low", per_span_contributions: {}, factors: {} },
    sanitized_query: SANITIZED,
    sent_query: SANITIZED,
    suggestions: [],
    mapping_token: "tok",
    mapping_size: 1,
    llm_response: "I have written to [EMAIL_1].",
    display_response: "I have written to ada@example.com.",
    residual_leaks: [],
    blocked: false,
    error: null,
    provider: "mock",
    model: "canned",
    timings_ms: { detect: 5.2, total: 6.0 },
    ...overrides,
  };
}

describe("ResponsePanel", () => {
  it("shows the re-hydrated answer, not the provider's placeholder version", () => {
    render(<ResponsePanel result={aResult()} rawQuery={RAW} pending={false} error={null} />);
    expect(screen.getByText("I have written to ada@example.com.")).toBeDefined();
    expect(screen.queryByText("I have written to [EMAIL_1].")).toBeNull();
  });

  it("says the values were restored locally and the provider saw placeholders", () => {
    render(<ResponsePanel result={aResult()} rawQuery={RAW} pending={false} error={null} />);
    expect(screen.getByText(/provider saw only the placeholders/i)).toBeDefined();
  });

  it("puts the raw query beside what was sent, so the claim can be checked", () => {
    // Without the raw query the panel could only compare the sanitized text
    // against itself. `QueryResponse` does not echo it back -- correctly -- so
    // it has to arrive from the caller.
    render(<ResponsePanel result={aResult()} rawQuery={RAW} pending={false} error={null} />);
    expect(screen.getByText(RAW)).toBeDefined();
    expect(screen.getAllByText(SANITIZED).length).toBeGreaterThan(0);
  });

  it("marks a canned backend prominently, and says it is not evidence about a model", () => {
    render(<ResponsePanel result={aResult()} rawQuery={RAW} pending={false} error={null} />);
    expect(screen.getByText(/never be reported as such/i)).toBeDefined();
  });

  it("does not mark a real provider as canned", () => {
    render(
      <ResponsePanel
        result={aResult({ provider: "ollama", model: "llama3" })}
        rawQuery={RAW}
        pending={false}
        error={null}
      />,
    );
    expect(screen.queryByText(/never be reported as such/i)).toBeNull();
  });

  it("calls a block a refusal rather than a failure", () => {
    render(
      <ResponsePanel
        result={aResult({ blocked: true, llm_response: null, display_response: null })}
        rawQuery={RAW}
        pending={false}
        error={null}
      />,
    );
    expect(screen.getByText(/refusal, not a failure/i)).toBeDefined();
  });

  it("explains that raw and sent match in the baseline condition", () => {
    render(
      <ResponsePanel
        result={aResult({ privacy_on: false, sanitized_query: null, sent_query: RAW })}
        rawQuery={RAW}
        pending={false}
        error={null}
      />,
    );
    expect(screen.getByText(/point of the control arm/i)).toBeDefined();
  });

  it("still shows the analysis when the provider failed", () => {
    render(
      <ResponsePanel
        result={aResult({ error: "provider unavailable", llm_response: null, display_response: null })}
        rawQuery={RAW}
        pending={false}
        error={null}
      />,
    );
    expect(screen.getByText(/provider unavailable/)).toBeDefined();
    expect(screen.getByText(/What was protected/i)).toBeDefined();
  });

  it("reports a transport failure without pretending there is a result", () => {
    render(<ResponsePanel result={null} rawQuery={null} pending={false} error="network down" />);
    expect(screen.getByRole("alert").textContent).toContain("network down");
  });
});
