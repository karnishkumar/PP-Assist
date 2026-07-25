import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ConsentGate } from "./ConsentGate";

function renderGate(overrides: Partial<Parameters<typeof ConsentGate>[0]> = {}) {
  const onConsent = vi.fn();
  render(
    <ConsentGate
      onConsent={onConsent}
      busy={false}
      error={null}
      consentVersion="2026-07-22.v1"
      {...overrides}
    />,
  );
  return { onConsent };
}

describe("ConsentGate", () => {
  it("states what is recorded and the right to withdraw", () => {
    renderGate();
    expect(screen.getByText(/what is recorded/i)).toBeTruthy();
    expect(screen.getByText(/right to withdraw/i)).toBeTruthy();
    expect(screen.getByText(/not stored in readable form/i)).toBeTruthy();
  });

  it("shows the consent version for the record", () => {
    renderGate();
    expect(screen.getByText(/2026-07-22\.v1/)).toBeTruthy();
  });

  it("keeps the proceed button disabled until consent is given", () => {
    const { onConsent } = renderGate();
    const button = screen.getByRole("button", { name: /I consent/i });
    expect(button).toHaveProperty("disabled", true);
    fireEvent.click(button);
    expect(onConsent).not.toHaveBeenCalled();
  });

  it("enables proceeding once the box is checked, and reports the choice", () => {
    const { onConsent } = renderGate();
    fireEvent.click(screen.getByRole("checkbox"));
    const button = screen.getByRole("button", { name: /I consent/i });
    expect(button).toHaveProperty("disabled", false);
    fireEvent.click(button);
    expect(onConsent).toHaveBeenCalledTimes(1);
  });

  it("stays disabled while a consent call is in flight", () => {
    renderGate({ busy: true });
    fireEvent.click(screen.getByRole("checkbox"));
    expect(screen.getByRole("button", { name: /starting/i })).toHaveProperty("disabled", true);
  });

  it("surfaces a consent error", () => {
    renderGate({ error: "cannot reach the API" });
    expect(screen.getByRole("alert").textContent).toMatch(/cannot reach the API/);
  });
});
