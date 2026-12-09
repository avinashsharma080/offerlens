import { useEffect, useRef, useState } from "react";
import { api, type ChatAnswer } from "../api";
import { useJob, Working } from "../components/Job";
import { Markdown } from "../components/Markdown";
import { usePersonal } from "../personal";

interface Message {
  role: "user" | "agent";
  text: string;
  answer?: ChatAnswer;
  error?: boolean;
}

const KEY = "offerlens.chat";
const SUGGESTIONS = [
  "Which offer pays more each month, guaranteed?",
  "What if QuillPay adds ₹1 lakh to fixed pay?",
  "Which offer is better if I mostly care about leaving easily?",
  "Is the right tax being deducted on my payslip?",
];

export function AskPage() {
  const { personal } = usePersonal();
  const saved = JSON.parse(sessionStorage.getItem(KEY) ?? "null");
  const [messages, setMessages] = useState<Message[]>(saved?.messages ?? []);
  const [thread, setThread] = useState<string | null>(saved?.thread ?? null);
  const [draft, setDraft] = useState("");
  const job = useJob<ChatAnswer>();
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    sessionStorage.setItem(KEY, JSON.stringify({ messages, thread }));
    end.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [messages, thread, job.running]);

  const send = async (question: string) => {
    const q = question.trim();
    if (!q || job.running) return;
    setDraft("");
    setMessages((m) => [...m, { role: "user", text: q }]);
    const r = await job.run(() => api.chat(q, thread, personal));
    if (r) {
      setThread(r.thread);
      setMessages((m) => [...m, { role: "agent", text: r.answer, answer: r }]);
    }
  };

  useEffect(() => {
    if (job.error) setMessages((m) => [...m, { role: "agent", text: job.error!, error: true }]);
  }, [job.error]);

  const reset = () => {
    setMessages([]);
    setThread(null);
  };

  return (
    <div className="page">
      <div className="section-head">
        <div className="page-head">
          <h1>Ask about your offers</h1>
          <p>
            An agent with tools over your analysed offers and payslips. It picks the tools itself;
            every figure it gives comes from a calculation, and a checker reads each answer
            against what the tools returned.
          </p>
        </div>
        {messages.length > 0 && (
          <button type="button" className="quiet" onClick={reset}>
            New conversation
          </button>
        )}
      </div>

      <div className="chat" aria-live="polite">
        {messages.length === 0 && (
          <div className="page-head">
            <p className="muted">Try one of these, or ask your own:</p>
            <div className="suggestions">
              {SUGGESTIONS.map((s) => (
                <button type="button" key={s} onClick={() => send(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="msg user">{m.text}</div>
          ) : (
            <div key={i} className="msg agent">
              {m.error ? <div className="note error">{m.text}</div> : <Markdown text={m.text} />}
              {m.answer && m.answer.unverified.length > 0 && (
                <div className="note error">
                  These figures couldn't be traced to a calculation, treat them with care:{" "}
                  {m.answer.unverified.join(", ")}
                </div>
              )}
              {m.answer && m.answer.checker_notes.length > 0 && (
                <div className="note">
                  The checker thinks these go beyond what the tools said:
                  <ul>{m.answer.checker_notes.map((n) => <li key={n}>{n}</li>)}</ul>
                </div>
              )}
              {m.answer && m.answer.tools_used.length > 0 && (
                <details>
                  <summary className="small">
                    Used {m.answer.tools_used.length} {m.answer.tools_used.length === 1 ? "tool" : "tools"}
                  </summary>
                  <pre className="log">{m.answer.tools_used.join("\n")}</pre>
                </details>
              )}
            </div>
          ),
        )}
        {job.running && <Working title="The agent is working" steps={job.steps} />}
        <div ref={end} />
      </div>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          send(draft);
        }}
      >
        <label className="visually-hidden" htmlFor="q">Your question</label>
        <input
          id="q"
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Ask about pay, tax, clauses, or a what-if"
          autoComplete="off"
        />
        <button type="submit" disabled={!draft.trim() || job.running}>
          Send
        </button>
      </form>
    </div>
  );
}
