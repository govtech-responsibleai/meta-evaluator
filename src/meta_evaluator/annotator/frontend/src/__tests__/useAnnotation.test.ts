import { useAnnotation } from "@/hooks/useAnnotation";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const TASK = {
  task_schemas: { sentiment: ["positive", "negative"] },
  prompt_columns: null,
  response_columns: ["response"],
  annotation_prompt: "Rate it",
  required_tasks: ["sentiment"],
};

function sessionInfo(run_id: string) {
  return {
    run_id,
    annotator_id: "alice",
    total_samples: 2,
    resumed: false,
    annotated_count: 0,
  };
}

function sample(index: number) {
  return {
    index,
    total: 2,
    sample_id: `s${index}`,
    prompt_data: null,
    response_data: { response: "Hi" },
    previous_annotation: null,
  };
}

function ok(body: unknown) {
  return { ok: true, status: 200, statusText: "OK", json: async () => body };
}

function notFound(detail: string) {
  return {
    ok: false,
    status: 404,
    statusText: "Not Found",
    json: async () => ({ detail }),
  };
}

/**
 * Stub fetch with a fake backend. Session "run1" is live at the start. After
 * evictRun1() it is gone, and POST /api/session gives the next run ID.
 * Sample requests for a run ID in deadRuns get "Session not found".
 */
function fakeBackend() {
  const deadRuns = new Set<string>();
  const createdNames: string[] = [];
  let nextRun = 1;
  const fetchMock = vi.fn(async (url: string, options?: RequestInit) => {
    const runId = new URL(url, "http://test").searchParams.get("run_id");
    if (url === "/api/task") return ok(TASK);
    if (url === "/api/session" && options?.method === "POST") {
      createdNames.push(JSON.parse(String(options.body)).annotator_name);
      return ok(sessionInfo(`run${nextRun++}`));
    }
    if (runId && deadRuns.has(runId)) return notFound("Session not found");
    const sampleMatch = url.match(/^\/api\/samples\/(\d+)/);
    if (sampleMatch) return ok(sample(Number(sampleMatch[1])));
    if (url.startsWith("/api/progress")) {
      return ok({
        run_id: runId,
        annotated_count: 0,
        total_samples: 2,
        incomplete_indices: [0, 1],
      });
    }
    throw new Error(`Unexpected request ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return { deadRuns, createdNames };
}

async function startAs(name: string) {
  const hook = renderHook(() => useAnnotation());
  await waitFor(() => expect(hook.result.current.taskConfig).not.toBeNull());
  await act(() => hook.result.current.startSession(name));
  expect(hook.result.current.appState).toBe("annotating");
  return hook;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("useAnnotation session recovery", () => {
  it("creates the session again and retries when the session is not found", async () => {
    const backend = fakeBackend();
    const { result } = await startAs("Alice");
    backend.deadRuns.add("run1");

    await act(() => result.current.loadSample(1));

    expect(backend.createdNames).toEqual(["Alice", "Alice"]);
    expect(result.current.session?.run_id).toBe("run2");
    expect(result.current.currentSample?.index).toBe(1);
    expect(result.current.error).toBeNull();
  });

  it("shows the error when the retry also fails", async () => {
    const backend = fakeBackend();
    const { result } = await startAs("Alice");
    backend.deadRuns.add("run1");
    backend.deadRuns.add("run2");

    await act(() => result.current.loadSample(1));

    expect(backend.createdNames).toEqual(["Alice", "Alice"]);
    expect(result.current.currentSample?.index).toBe(0);
    expect(result.current.error).toBe("Session not found");
  });

  it("does not create a session for other not found errors", async () => {
    const backend = fakeBackend();
    const { result } = await startAs("Alice");
    vi.mocked(fetch).mockResolvedValueOnce(
      notFound("Sample index out of bounds") as unknown as Response,
    );

    await act(() => result.current.loadSample(5));

    expect(backend.createdNames).toEqual(["Alice"]);
    expect(result.current.error).toBe("Sample index out of bounds");
  });

  it("shares one session re-creation across concurrent not found errors", async () => {
    const backend = fakeBackend();
    const { result } = await startAs("Alice");
    backend.deadRuns.add("run1");

    const baseFetch = vi.mocked(fetch).getMockImplementation()!;
    let releaseCreate!: () => void;
    let createStartedResolve!: () => void;
    const createStarted = new Promise<void>((resolve) => {
      createStartedResolve = resolve;
    });
    const gate = new Promise<void>((resolve) => {
      releaseCreate = resolve;
    });

    vi.mocked(fetch).mockImplementation(async (url, options) => {
      if (url === "/api/session" && options?.method === "POST") {
        createStartedResolve();
        await gate;
      }
      return baseFetch(url, options);
    });

    await act(async () => {
      const first = result.current.loadSample(0);
      const second = result.current.loadSample(1);
      await createStarted;
      releaseCreate();
      await Promise.all([first, second]);
    });

    expect(backend.createdNames).toEqual(["Alice", "Alice"]);
    expect(result.current.session?.run_id).toBe("run2");
    expect(result.current.error).toBeNull();
  });
});
