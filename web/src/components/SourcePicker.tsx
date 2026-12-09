import { useState, type DragEvent } from "react";

type Mode = "upload" | "paste" | "sample";

export interface Source {
  mode: Mode;
  file: File | null;
  text: string;
  sample: string;
  password: string;
}

export const emptySource = (sample = ""): Source => ({
  mode: "upload",
  file: null,
  text: "",
  sample,
  password: "",
});

export function toForm(s: Source): FormData {
  const f = new FormData();
  if (s.mode === "upload" && s.file) f.append("file", s.file);
  if (s.mode === "paste") f.append("text", s.text);
  if (s.mode === "sample") f.append("sample", s.sample);
  if (s.mode === "upload" && s.password) f.append("password", s.password);
  return f;
}

export function isReady(s: Source): boolean {
  if (s.mode === "upload") return s.file !== null;
  if (s.mode === "paste") return s.text.trim().length > 40;
  return s.sample !== "";
}

/** Three ways to hand over a document: upload, paste, or try a fictional sample. */
export function SourcePicker({
  what,
  value,
  onChange,
  samples,
  passwordHint,
}: {
  what: string; // "offer letter" | "payslip"
  value: Source;
  onChange: (s: Source) => void;
  samples: string[];
  passwordHint: string;
}) {
  const [over, setOver] = useState(false);
  const set = (patch: Partial<Source>) => onChange({ ...value, ...patch });

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const file = e.dataTransfer.files[0];
    if (file) set({ file });
  };

  return (
    <div className="page-head" style={{ gap: 14 }}>
      <div className="sources" role="group" aria-label={`How to add your ${what}`}>
        {(
          [
            ["upload", "Upload"],
            ["paste", "Paste text"],
            ["sample", "Try a sample"],
          ] as const
        ).map(([m, label]) => (
          <button
            key={m}
            type="button"
            aria-pressed={value.mode === m}
            onClick={() => set({ mode: m })}
          >
            {label}
          </button>
        ))}
      </div>

      {value.mode === "upload" && (
        <div className="grid-2">
          <div
            className={`drop${over ? " over" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setOver(true);
            }}
            onDragLeave={() => setOver(false)}
            onDrop={onDrop}
          >
            <label>
              Your {what} (PDF or text)
              <input
                type="file"
                accept=".pdf,.txt,.md"
                onChange={(e) => set({ file: e.target.files?.[0] ?? null })}
              />
            </label>
            <span className="small muted">
              {value.file ? `Ready: ${value.file.name}` : "Or drop the file here."} It's read on
              this computer; only the results are saved, not the file.
            </span>
          </div>
          <label>
            PDF password <span className="hint">only if the file is locked</span>
            <input
              type="password"
              autoComplete="off"
              value={value.password}
              onChange={(e) => set({ password: e.target.value })}
            />
            <span className="hint">{passwordHint}</span>
          </label>
        </div>
      )}

      {value.mode === "paste" && (
        <label>
          Paste the full text of the {what}
          <textarea
            rows={10}
            value={value.text}
            onChange={(e) => set({ text: e.target.value })}
            placeholder={`Copy everything from the ${what}, including any salary table.`}
          />
        </label>
      )}

      {value.mode === "sample" && (
        <label style={{ maxWidth: 420 }}>
          Fictional sample <span className="hint">made-up companies, for trying things out</span>
          <select value={value.sample} onChange={(e) => set({ sample: e.target.value })}>
            <option value="">Choose a sample</option>
            {samples.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
      )}
    </div>
  );
}
