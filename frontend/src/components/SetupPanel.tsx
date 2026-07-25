import { useCallback, useEffect, useRef, useState } from "react";

import {
  getSetupStatus,
  pullOllamaModel,
  setProvider,
  startOllamaServer,
} from "../api/client";
import type { LlmProvider, PullProgress, SetupStatusResponse } from "../api/types";

interface Props {
  /** Called after any change that alters the running configuration, so the app can refresh `/health`. */
  onProviderChange?: () => void;
}

/** The official install hint for the server's platform. Guidance only — never run for the user. */
function installHint(hostOs: string): { command: string; note: string } {
  switch (hostOs) {
    case "darwin":
      return { command: "brew install ollama", note: "Homebrew, or the app download below" };
    case "win32":
      return { command: "winget install Ollama.Ollama", note: "winget, or the installer below" };
    case "linux":
      return { command: "curl -fsSL https://ollama.com/install.sh | sh", note: "the official script" };
    default:
      return { command: "See https://ollama.com/download", note: "your platform's download" };
  }
}

/** Percent complete from a progress line, or `null` when it carries no byte counts. */
function percentOf(progress: PullProgress | null): number | null {
  if (progress?.total && progress.completed !== undefined && progress.total > 0) {
    return Math.floor((100 * progress.completed) / progress.total);
  }
  return null;
}

/**
 * The in-app setup panel: get a real, free, local model running without a terminal.
 *
 * It reads `/setup/status` and offers exactly the next step that is missing —
 * install Ollama (guidance only), start its server, download the model with a
 * live progress bar, then switch the provider over. The one thing it never does
 * is handle a credential: OpenAI is set up by editing `.env`, and this panel only
 * says so. See `backend/setup_api.py` for why that boundary is where it is.
 */
export function SetupPanel({ onProviderChange }: Props): React.JSX.Element {
  const [status, setStatus] = useState<SetupStatusResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [pulling, setPulling] = useState(false);
  const [progress, setProgress] = useState<PullProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const next = await getSetupStatus(signal);
      if (mounted.current) setStatus(next);
    } catch (cause) {
      if (cause instanceof DOMException && cause.name === "AbortError") return;
      if (mounted.current) setError(cause instanceof Error ? cause.message : String(cause));
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refresh(controller.signal);
    return () => controller.abort();
  }, [refresh]);

  const runAction = useCallback(
    async (action: () => Promise<SetupStatusResponse>) => {
      setBusy(true);
      setError(null);
      try {
        const next = await action();
        if (mounted.current) setStatus(next);
        onProviderChange?.();
      } catch (cause) {
        if (mounted.current) setError(cause instanceof Error ? cause.message : String(cause));
      } finally {
        if (mounted.current) setBusy(false);
      }
    },
    [onProviderChange],
  );

  const handleDownload = useCallback(async () => {
    setPulling(true);
    setError(null);
    setProgress(null);
    try {
      await pullOllamaModel((line) => {
        if (!mounted.current) return;
        if (line.status === "error") setError(line.error ?? "the download failed");
        else setProgress(line);
      });
      await refresh();
    } catch (cause) {
      if (mounted.current) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (mounted.current) setPulling(false);
    }
  }, [refresh]);

  const switchTo = useCallback(
    (provider: LlmProvider) => runAction(() => setProvider({ provider })),
    [runAction],
  );

  if (status === null) {
    return (
      <section className="setup" aria-label="AI model setup">
        <h2 className="setup__title">AI model</h2>
        <p className="setup__note">{error === null ? "Checking setup…" : error}</p>
      </section>
    );
  }

  const ready = status.can_use_local;
  const usingLocal = status.provider === "ollama";
  const hint = installHint(status.host_os);
  const percent = percentOf(progress);

  return (
    <section className="setup" aria-label="AI model setup">
      <div className="setup__head">
        <h2 className="setup__title">AI model</h2>
        <span className="setup__provider">{status.provider}</span>
      </div>

      {usingLocal && ready ? (
        <p className="setup__ok">
          ✓ Local AI ready — answering with <code>{status.ollama_model}</code> on your machine.
        </p>
      ) : (
        <p className="setup__note">
          {status.provider === "mock"
            ? "You're on canned replies (no real model). Set up a free local model below."
            : "Finish setting up a free local model to answer on your machine."}
        </p>
      )}

      <ol className="setup__steps">
        {!status.ollama_installed && (
          <li className="setup__step">
            <span className="setup__step-label">Install Ollama</span>
            <p className="setup__hint">
              Run this in a terminal ({hint.note}):
            </p>
            <pre className="setup__code">{hint.command}</pre>
            <p className="setup__hint">
              Or download it from{" "}
              <a href="https://ollama.com/download" target="_blank" rel="noreferrer">
                ollama.com/download
              </a>
              , then re-check.
            </p>
            <button
              type="button"
              className="button button--ghost"
              onClick={() => void refresh()}
              disabled={busy}
            >
              Re-check
            </button>
          </li>
        )}

        {status.ollama_installed && !status.ollama_server_up && (
          <li className="setup__step">
            <span className="setup__step-label">Start the Ollama server</span>
            <button
              type="button"
              className="button button--primary"
              onClick={() => void runAction(startOllamaServer)}
              disabled={busy}
            >
              {busy ? "Starting…" : "Start Ollama"}
            </button>
          </li>
        )}

        {status.ollama_server_up && !status.ollama_model_present && (
          <li className="setup__step">
            <span className="setup__step-label">
              Download the model <code>{status.ollama_model}</code>
            </span>
            <p className="setup__hint">A few gigabytes, once. It runs entirely on your machine.</p>
            <button
              type="button"
              className="button button--primary"
              onClick={() => void handleDownload()}
              disabled={pulling || busy}
            >
              {pulling ? "Downloading…" : `Download ${status.ollama_model}`}
            </button>
            {pulling && (
              <div className="setup__progress">
                {percent === null ? (
                  <progress className="setup__bar" />
                ) : (
                  <progress className="setup__bar" max={100} value={percent} />
                )}
                <span className="setup__progress-text">
                  {progress?.status ?? "starting"}
                  {percent === null ? "" : ` — ${percent}%`}
                </span>
              </div>
            )}
          </li>
        )}

        {status.can_use_local && !usingLocal && (
          <li className="setup__step">
            <span className="setup__step-label">Switch to local AI</span>
            <button
              type="button"
              className="button button--primary"
              onClick={() => void switchTo("ollama")}
              disabled={busy}
            >
              {busy ? "Switching…" : `Use local AI (${status.ollama_model})`}
            </button>
          </li>
        )}
      </ol>

      <div className="setup__footer">
        {usingLocal && (
          <button
            type="button"
            className="button button--ghost"
            onClick={() => void switchTo("mock")}
            disabled={busy}
          >
            Use canned replies (mock)
          </button>
        )}
        <p className="setup__hint setup__hint--quiet">
          Prefer a hosted model? Put <code>OPENAI_API_KEY</code> in your <code>.env</code> file and
          set <code>LLM_PROVIDER=openai</code>. Keys are never entered here.
        </p>
        {error !== null && (
          <p className="setup__error" role="alert">
            {error}
          </p>
        )}
      </div>
    </section>
  );
}
