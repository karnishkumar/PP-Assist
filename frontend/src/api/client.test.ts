import { describe, expect, it, vi } from "vitest";

import { API_BASE_URL } from "../config";
import {
  ApiError,
  MappingLeakError,
  analyze,
  assertNoMapping,
  eraseParticipant,
  getSetupStatus,
  pullOllamaModel,
  recordConsent,
  recordStudyEvent,
  sendQuery,
  setProvider,
  startOllamaServer,
} from "./client";
import type { PullProgress } from "./types";

/** Install a `fetch` double returning one JSON body, and hand back the spy. */
function respondWith(body: unknown, init: { status?: number } = {}) {
  const status = init.status ?? 200;
  const fetchMock = vi.fn(async () =>
    Promise.resolve(
      new Response(JSON.stringify(body), {
        status,
        headers: { "Content-Type": "application/json" },
      }),
    ),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const ANALYSIS = {
  spans: [],
  risk: { score: 0, category: "low", per_span_contributions: {}, factors: {} },
  timings_ms: { detect: 1.0, score: 0.1 },
};

describe("assertNoMapping", () => {
  it("accepts a body that carries no mapping", () => {
    expect(() => assertNoMapping(ANALYSIS, "/analyze")).not.toThrow();
  });

  it("rejects a body with a literal mapping key", () => {
    expect(() => assertNoMapping({ mapping: {} }, "/query")).toThrow(MappingLeakError);
  });

  it("rejects a mapping nested anywhere inside the body", () => {
    const body = { session_id: "s1", nested: [{ deeper: { mapping: { "[EMAIL_1]": "a@b.com" } } }] };
    expect(() => assertNoMapping(body, "/query")).toThrow(MappingLeakError);
  });

  it("rejects an object keyed by a placeholder even under a different field name", () => {
    // The shape matters more than the field name: a mapping renamed `lookup`
    // is still a mapping, and this is the check that would catch it.
    const body = { lookup: { "[EMAIL_1]": "ada@example.com" } };
    expect(() => assertNoMapping(body, "/query")).toThrow(MappingLeakError);
  });

  it("does not mistake an ordinary array or null for a mapping", () => {
    expect(() => assertNoMapping({ spans: [], risk: null, tags: ["a"] }, "/analyze")).not.toThrow();
  });

  it("terminates on a body containing a cycle", () => {
    const body: Record<string, unknown> = { name: "loop" };
    body["self"] = body;
    expect(() => assertNoMapping(body, "/analyze")).not.toThrow();
  });
});

describe("analyze", () => {
  it("posts the text to /analyze on the configured base URL", async () => {
    const fetchMock = respondWith(ANALYSIS);
    await analyze({ text: "hello" });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/analyze`);
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ text: "hello" });
  });

  it("returns the parsed body", async () => {
    respondWith(ANALYSIS);
    await expect(analyze({ text: "hello" })).resolves.toEqual(ANALYSIS);
  });

  it("refuses a response carrying a mapping instead of returning it", async () => {
    respondWith({ ...ANALYSIS, mapping: { "[EMAIL_1]": "ada@example.com" } });
    await expect(analyze({ text: "hello" })).rejects.toBeInstanceOf(MappingLeakError);
  });

  it("reports the API being unreachable as a readable message", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.reject(new TypeError("Failed to fetch"))),
    );
    await expect(analyze({ text: "hello" })).rejects.toThrow(/scripts\/run_backend\.sh/);
  });

  it("surfaces the detail field of an error body", async () => {
    respondWith({ detail: "text too long" }, { status: 422 });
    await expect(analyze({ text: "hello" })).rejects.toThrow("text too long");
  });

  it("carries the status code on the error", async () => {
    respondWith({ detail: "nope" }, { status: 500 });
    await expect(analyze({ text: "hello" })).rejects.toMatchObject({
      name: "ApiError",
      status: 500,
    });
  });

  it("re-throws an abort untouched, so a debounced caller can recognise it", async () => {
    const abort = new DOMException("aborted", "AbortError");
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.reject(abort)),
    );
    await expect(analyze({ text: "hello" })).rejects.toBe(abort);
    await expect(analyze({ text: "hello" })).rejects.not.toBeInstanceOf(ApiError);
  });
});

describe("sendQuery", () => {
  it("sends every field of the request the backend expects", async () => {
    const fetchMock = respondWith({
      session_id: "s1",
      interaction_id: 1,
      privacy_on: true,
      semantic_used: false,
      spans: [],
      risk: null,
      sanitized_query: "hello",
      sent_query: "hello",
      suggestions: [],
      mapping_token: "tok",
      mapping_size: 0,
      llm_response: "hi",
      display_response: "hi",
      residual_leaks: [],
      blocked: false,
      error: null,
      provider: "mock",
      model: "canned",
      timings_ms: {},
    });

    await sendQuery({
      text: "hello",
      privacy_on: true,
      use_semantic: false,
      policy: { PERSON: "generalize" },
      session_id: "s1",
    });

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/query`);
    expect(JSON.parse(String(init.body))).toEqual({
      text: "hello",
      privacy_on: true,
      use_semantic: false,
      policy: { PERSON: "generalize" },
      session_id: "s1",
    });
  });
});

const STUDY_RECEIPT = {
  event_id: 1,
  participant_id: "p-1",
  event_type: "consent",
  raw_query_mode: "omit",
  recorded: true,
};

describe("recordConsent", () => {
  it("posts the enrolment to /study/consent", async () => {
    const fetchMock = respondWith(STUDY_RECEIPT);
    await recordConsent({
      participant_id: "p-1",
      consent_version: "2026-07-22.v1",
      condition: "protected",
    });

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/study/consent`);
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toMatchObject({ participant_id: "p-1" });
  });
});

describe("recordStudyEvent", () => {
  it("posts the telemetry to /study/event", async () => {
    const fetchMock = respondWith({ ...STUDY_RECEIPT, event_type: "task" });
    await recordStudyEvent({
      participant_id: "p-1",
      session_id: "ui-1",
      task_id: "freeform",
      condition: "protected",
      completed: true,
      edit_count: 2,
      suggestions_offered: 3,
      suggestions_accepted: 2,
      accepted: [{ entity_type: "PERSON", strategy: "pseudonymize" }],
      risk_before_send: 61,
      time_on_task_ms: 7300,
      consent_version: "2026-07-22.v1",
      final_query: null,
    });

    const [url] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/study/event`);
  });
});

describe("eraseParticipant", () => {
  it("sends a DELETE to /participant/:id", async () => {
    const fetchMock = respondWith({ participant_id: "p-1", deleted_rows: 2 });
    await eraseParticipant("p-1");

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/participant/p-1`);
    expect(init.method).toBe("DELETE");
  });
});

const SETUP_STATUS = {
  provider: "mock",
  host_os: "darwin",
  ollama_installed: true,
  ollama_server_up: true,
  ollama_model: "llama3",
  ollama_model_present: true,
  openai_key_present: false,
  can_use_local: true,
};

describe("getSetupStatus", () => {
  it("GETs /setup/status", async () => {
    const fetchMock = respondWith(SETUP_STATUS);
    await expect(getSetupStatus()).resolves.toEqual(SETUP_STATUS);

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/setup/status`);
    expect(init.method).toBe("GET");
  });
});

describe("startOllamaServer", () => {
  it("POSTs /setup/ollama/serve", async () => {
    const fetchMock = respondWith(SETUP_STATUS);
    await startOllamaServer();

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/setup/ollama/serve`);
    expect(init.method).toBe("POST");
  });
});

describe("setProvider", () => {
  it("POSTs the chosen provider to /setup/provider", async () => {
    const fetchMock = respondWith({ ...SETUP_STATUS, provider: "ollama" });
    await setProvider({ provider: "ollama" });

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/setup/provider`);
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ provider: "ollama" });
  });
});

describe("pullOllamaModel", () => {
  it("parses each SSE data frame and drops the done marker", async () => {
    const sse =
      'data: {"status":"pulling manifest"}\n\n' +
      'data: {"status":"downloading","completed":5,"total":10}\n\n' +
      "event: done\ndata: {}\n\n";
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(sse));
        controller.close();
      },
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        Promise.resolve(
          new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          }),
        ),
      ),
    );

    const seen: PullProgress[] = [];
    await pullOllamaModel((progress) => seen.push(progress));

    expect(seen).toEqual([
      { status: "pulling manifest" },
      { status: "downloading", completed: 5, total: 10 },
    ]);
  });

  it("raises a readable error when the pull endpoint is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.reject(new TypeError("Failed to fetch"))),
    );
    await expect(pullOllamaModel(() => {})).rejects.toThrow(/backend/i);
  });
});
