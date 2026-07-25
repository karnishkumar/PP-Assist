import { useEffect, useRef, useState } from "react";

import { ApiError } from "../api/client";

export interface RemoteState<T> {
  /** The most recent successful result, kept while a new request is in flight. */
  data: T | null;
  error: string | null;
  pending: boolean;
}

/**
 * Run a request whenever `key` changes, cancelling the one it replaces.
 *
 * `key` rather than a dependency array: the inputs to these requests are a
 * string of text and a policy object, and an array of those would re-fire on
 * every render because the policy is rebuilt each time. A key the caller
 * computes makes the re-fetch condition something you can read.
 *
 * Cancellation is not only about wasted work. `/analyze` receives the user's
 * unsanitized text, so an abandoned keystroke's request is text that no longer
 * needs to cross even the loopback boundary, and aborting it keeps the number
 * of copies of a half-typed query as small as the design allows.
 *
 * The previous `data` is deliberately kept while a new request is in flight, so
 * highlighting does not blink out between keystrokes. The caller is told the
 * data may be stale through `pending`, and `App.tsx` uses that to dim rather
 * than to hide -- an interface that empties itself while you type teaches you
 * nothing about your text.
 *
 * @param key - Re-runs when this changes. `null` clears the state and runs nothing.
 * @param fetcher - Performs the request. Re-read from a ref on each run, so a
 *   caller may pass a fresh closure every render without causing a re-fetch.
 */
export function useRemote<T>(
  key: string | null,
  fetcher: (signal: AbortSignal) => Promise<T>,
): RemoteState<T> {
  const [state, setState] = useState<RemoteState<T>>({
    data: null,
    error: null,
    pending: false,
  });

  const latest = useRef(fetcher);
  latest.current = fetcher;

  useEffect(() => {
    if (key === null) {
      setState({ data: null, error: null, pending: false });
      return;
    }

    const controller = new AbortController();
    let live = true;
    setState((previous) => ({ ...previous, pending: true, error: null }));

    latest
      .current(controller.signal)
      .then((data) => {
        if (live) setState({ data, error: null, pending: false });
      })
      .catch((cause: unknown) => {
        // An abort is this hook replacing its own request, not a failure the
        // user should be told about.
        if (!live || controller.signal.aborted) return;
        setState((previous) => ({ ...previous, error: describe(cause), pending: false }));
      });

    return () => {
      live = false;
      controller.abort();
    };
  }, [key]);

  return state;
}

function describe(cause: unknown): string {
  if (cause instanceof ApiError) return cause.message;
  if (cause instanceof Error) return cause.message;
  return String(cause);
}
