import { useCallback, useRef, useState } from "react";
import { ApiError, waitForJob } from "../api";

/** Start a background job and follow its live steps. */
export function useJob<T>() {
  const [steps, setSteps] = useState<string[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  const run = useCallback(
    async (start: () => Promise<{ job_id: string }>): Promise<T | null> => {
      abort.current?.abort();
      const ctrl = new AbortController();
      abort.current = ctrl;
      setSteps([]);
      setError(null);
      setRunning(true);
      try {
        const { job_id } = await start();
        return await waitForJob<T>(job_id, setSteps, ctrl.signal);
      } catch (e) {
        if (!ctrl.signal.aborted) setError(e instanceof ApiError ? e.message : String(e));
        return null;
      } finally {
        if (abort.current === ctrl) setRunning(false);
      }
    },
    [],
  );

  return { run, steps, running, error, setError };
}

export function Working({ title, steps }: { title: string; steps: string[] }) {
  return (
    <div className="working sheet" role="status" aria-live="polite">
      <div className="working-title">
        <span className="pulse" aria-hidden="true" />
        {title}
      </div>
      {steps.length > 0 && (
        <ol className="steps">
          {steps.map((s, i) => (
            <li key={i}>{s}</li>
          ))}
        </ol>
      )}
    </div>
  );
}

export function ErrorNote({ message }: { message: string | null }) {
  if (!message) return null;
  const short = message.length > 220 ? `${message.slice(0, 200).trimEnd()}…` : message;
  return (
    <div className="note error" role="alert">
      {short}
      {short !== message && (
        <details>
          <summary className="small">Details</summary>
          <pre className="log">{message}</pre>
        </details>
      )}
    </div>
  );
}
