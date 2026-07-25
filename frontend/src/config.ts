/**
 * Every tunable the interface has, in one file.
 *
 * The API base URL is the only one that must change between machines, so it is
 * the only one read from the environment. Vite inlines `import.meta.env` at
 * build time, which means a built bundle carries whatever value was set when it
 * was built -- fine for a local demo, worth knowing before deploying one.
 */

/**
 * Where the backend is.
 *
 * Defaults to the loopback address `scripts/run_backend.sh` binds. Override
 * with `VITE_API_BASE_URL` in `frontend/.env.local` -- and if you point it at a
 * host that is not this machine, the project's central claim stops holding:
 * the raw query and the placeholder mapping are then on somebody else's
 * computer. See `docs/limitations.md`.
 */
export const API_BASE_URL: string =
  import.meta.env["VITE_API_BASE_URL"] ?? "http://127.0.0.1:8000";

/**
 * How long the input must be still before the interface analyses it, in ms.
 *
 * A debounce is not a nicety here. `POST /analyze` runs spaCy and Presidio, so
 * a request per keystroke would queue work faster than the server retires it;
 * and while `/analyze` reaches no provider and writes no row, every call still
 * carries the unsanitized query across the loopback boundary, so fewer calls is
 * strictly better. 400 ms is the value the brief specified -- long enough to
 * cover a typing pause, short enough that highlighting feels attached to the
 * text. It has **not** been evaluated against alternatives; a usability study
 * that varies it should say so.
 */
export const ANALYZE_DEBOUNCE_MS = 400;

/** Longest query the backend accepts. Mirrors `MAX_QUERY_CHARS` in `backend/schemas.py`. */
export const MAX_QUERY_CHARS = 20_000;

/**
 * Shape a session identifier must satisfy.
 *
 * Mirrors `SESSION_ID_PATTERN` in `backend/schemas.py`. Checked here so a bad
 * identifier is a visible error in the interface rather than an opaque 422.
 */
export const SESSION_ID_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;
