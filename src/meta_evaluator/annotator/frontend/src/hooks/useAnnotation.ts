import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  isSessionNotFound,
  type ExportResult,
  type OutcomeValue,
  type Progress,
  type Sample,
  type SessionInfo,
  type TaskConfig,
} from "@/lib/api";

export type AppState = "name_entry" | "annotating" | "exported";

export function useAnnotation() {
  const [appState, setAppState] = useState<AppState>("name_entry");
  const [taskConfig, setTaskConfig] = useState<TaskConfig | null>(null);
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [currentSample, setCurrentSample] = useState<Sample | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  // Refs give every callback the latest session, also after a re-creation.
  const sessionRef = useRef<SessionInfo | null>(null);
  const annotatorNameRef = useRef<string | null>(null);
  const recreatingRef = useRef<Promise<SessionInfo> | null>(null);

  useEffect(() => {
    api.getTask().then(setTaskConfig).catch((e: Error) => setError(e.message));
  }, []);

  const adoptSession = useCallback((sess: SessionInfo) => {
    sessionRef.current = sess;
    setSession(sess);
  }, []);

  /**
   * Get a live session in place of the one with staleRunId. The server can
   * evict an idle session. A new session with the same annotator name
   * resumes the saved annotations from the auto-save file. Calls that fail
   * at the same time share one re-creation.
   */
  const recreateSession = useCallback(
    async (staleRunId: string): Promise<SessionInfo> => {
      const latest = sessionRef.current;
      if (latest && latest.run_id !== staleRunId) return latest;
      const name = annotatorNameRef.current;
      if (name === null) throw new Error("No annotator name for this session");
      if (!recreatingRef.current) {
        recreatingRef.current = api
          .createSession(name)
          .then((sess) => {
            adoptSession(sess);
            return sess;
          })
          .finally(() => {
            recreatingRef.current = null;
          });
      }
      return recreatingRef.current;
    },
    [adoptSession],
  );

  /**
   * Run an API call with the current run ID. If the session is not found,
   * create the session again and retry the call one time.
   */
  const withSession = useCallback(
    async <T>(call: (runId: string) => Promise<T>): Promise<T> => {
      const current = sessionRef.current;
      if (!current) throw new Error("No active session");
      try {
        return await call(current.run_id);
      } catch (e: unknown) {
        if (!isSessionNotFound(e)) throw e;
        const fresh = await recreateSession(current.run_id);
        return call(fresh.run_id);
      }
    },
    [recreateSession],
  );

  const startSession = useCallback(
    async (name: string) => {
      setError(null);
      setLoading(true);
      try {
        const sess = await api.createSession(name);
        annotatorNameRef.current = name;
        adoptSession(sess);
        const sample = await withSession((runId) => api.getSample(runId, 0));
        setCurrentSample(sample);
        const prog = await withSession((runId) => api.getProgress(runId));
        setProgress(prog);
        setAppState("annotating");
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : "Unknown error");
      } finally {
        setLoading(false);
      }
    },
    [adoptSession, withSession],
  );

  const loadSample = useCallback(
    async (index: number) => {
      if (!sessionRef.current) return;
      setLoading(true);
      try {
        const sample = await withSession((runId) =>
          api.getSample(runId, index),
        );
        setCurrentSample(sample);
        setError(null);
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : "Unknown error");
      } finally {
        setLoading(false);
      }
    },
    [withSession],
  );

  const submitAnnotation = useCallback(
    async (outcomes: Record<string, OutcomeValue>) => {
      if (!sessionRef.current || !currentSample) return;
      setError(null);
      try {
        await withSession((runId) =>
          api.submitAnnotation(runId, currentSample.index, outcomes),
        );
        const prog = await withSession((runId) => api.getProgress(runId));
        setProgress(prog);
        if (currentSample.index < currentSample.total - 1) {
          await loadSample(currentSample.index + 1);
        }
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : "Unknown error");
      }
    },
    [currentSample, loadSample, withSession],
  );

  const doExport = useCallback(async () => {
    if (!sessionRef.current) return;
    setError(null);
    setLoading(true);
    try {
      const result = await withSession((runId) =>
        api.exportAnnotations(runId),
      );
      setExportResult(result);
      setAppState("exported");
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  }, [withSession]);

  return {
    appState,
    taskConfig,
    session,
    currentSample,
    progress,
    exportResult,
    error,
    loading,
    startSession,
    loadSample,
    submitAnnotation,
    doExport,
  };
}
