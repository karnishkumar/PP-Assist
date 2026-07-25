import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";

/**
 * Unmount between tests.
 *
 * Testing Library's automatic cleanup hooks itself onto a *global* `afterEach`,
 * which this project does not have -- `globals` is off, so every test imports
 * what it uses. Without this, renders accumulate in one document and assertions
 * start matching elements left behind by earlier tests.
 */
afterEach(cleanup);

/**
 * Make an unmocked network call a loud failure.
 *
 * The Python suite has the same requirement and states it as one: it must pass
 * offline and with no API key, because a suite that quietly reached a real
 * service would be unreproducible and would send whatever text it held to a
 * third party. The browser half inherits the rule. Every test that exercises
 * the API client installs its own `fetch`; anything that forgets gets this,
 * which names the URL it tried to reach rather than hanging or silently
 * succeeding against a server that happens to be running on the developer's
 * machine.
 */
beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn((input: RequestInfo | URL) => {
      throw new Error(
        `the test suite made a real network request to ${String(input)}. ` +
          `Install a fetch double for it -- see src/api/client.test.ts.`,
      );
    }),
  );
});
