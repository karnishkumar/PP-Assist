import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { SetupStatusResponse } from "../api/types";
import { SetupPanel } from "./SetupPanel";

vi.mock("../api/client", () => ({
  getSetupStatus: vi.fn(),
  startOllamaServer: vi.fn(),
  setProvider: vi.fn(),
  pullOllamaModel: vi.fn(),
}));

// Imported after the mock so these are the mocked functions.
import {
  getSetupStatus,
  pullOllamaModel,
  setProvider,
  startOllamaServer,
} from "../api/client";

function status(overrides: Partial<SetupStatusResponse> = {}): SetupStatusResponse {
  return {
    provider: "mock",
    host_os: "darwin",
    ollama_installed: true,
    ollama_server_up: true,
    ollama_model: "llama3",
    ollama_model_present: true,
    openai_key_present: false,
    can_use_local: true,
    ...overrides,
  };
}

beforeEach(() => {
  vi.mocked(getSetupStatus).mockReset();
  vi.mocked(startOllamaServer).mockReset();
  vi.mocked(setProvider).mockReset();
  vi.mocked(pullOllamaModel).mockReset();
});

describe("SetupPanel", () => {
  it("offers to switch to local AI when a model is ready", async () => {
    vi.mocked(getSetupStatus).mockResolvedValue(status());
    vi.mocked(setProvider).mockResolvedValue(status({ provider: "ollama" }));
    render(<SetupPanel />);

    const button = await screen.findByRole("button", { name: /use local ai \(llama3\)/i });
    fireEvent.click(button);
    expect(setProvider).toHaveBeenCalledWith({ provider: "ollama" });
  });

  it("shows the platform install command when Ollama is not installed", async () => {
    vi.mocked(getSetupStatus).mockResolvedValue(
      status({ ollama_installed: false, ollama_server_up: false, can_use_local: false }),
    );
    render(<SetupPanel />);

    expect(await screen.findByText("Install Ollama")).toBeTruthy();
    expect(screen.getByText("brew install ollama")).toBeTruthy();
  });

  it("shows the Windows install command for a Windows host", async () => {
    vi.mocked(getSetupStatus).mockResolvedValue(
      status({ host_os: "win32", ollama_installed: false, can_use_local: false }),
    );
    render(<SetupPanel />);

    expect(await screen.findByText("winget install Ollama.Ollama")).toBeTruthy();
  });

  it("offers to start the server when installed but down", async () => {
    vi.mocked(getSetupStatus).mockResolvedValue(
      status({ ollama_server_up: false, ollama_model_present: false, can_use_local: false }),
    );
    vi.mocked(startOllamaServer).mockResolvedValue(status());
    render(<SetupPanel />);

    const button = await screen.findByRole("button", { name: /start ollama/i });
    fireEvent.click(button);
    expect(startOllamaServer).toHaveBeenCalled();
  });

  it("downloads the model, streaming progress, then reports it ready", async () => {
    vi.mocked(getSetupStatus)
      .mockResolvedValueOnce(status({ ollama_model_present: false, can_use_local: false }))
      .mockResolvedValue(status());
    vi.mocked(pullOllamaModel).mockImplementation(async (onProgress) => {
      onProgress({ status: "downloading", completed: 5, total: 10 });
    });
    render(<SetupPanel />);

    const download = await screen.findByRole("button", { name: /download llama3/i });
    fireEvent.click(download);
    expect(pullOllamaModel).toHaveBeenCalled();
    // After the pull the panel refreshes and offers the switch to local AI.
    expect(await screen.findByRole("button", { name: /use local ai/i })).toBeTruthy();
  });

  it("says local AI is ready and offers a way back to mock", async () => {
    vi.mocked(getSetupStatus).mockResolvedValue(status({ provider: "ollama" }));
    vi.mocked(setProvider).mockResolvedValue(status());
    render(<SetupPanel />);

    expect(await screen.findByText(/local ai ready/i)).toBeTruthy();
    const back = screen.getByRole("button", { name: /canned replies \(mock\)/i });
    fireEvent.click(back);
    expect(setProvider).toHaveBeenCalledWith({ provider: "mock" });
  });

  it("always explains that OpenAI is configured in .env, not the browser", async () => {
    vi.mocked(getSetupStatus).mockResolvedValue(status());
    render(<SetupPanel />);

    expect(await screen.findByText(/never entered here/i)).toBeTruthy();
  });
});
