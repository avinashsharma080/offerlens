import { useEffect, useState } from "react";

type Mode = "system" | "light" | "dark";
const KEY = "offerlens.theme";
const night = window.matchMedia("(prefers-color-scheme: dark)");

function apply(mode: Mode) {
  const dark = mode === "dark" || (mode === "system" && night.matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}

/** System / Light / Dark. index.html applies the saved choice before first paint. */
export function ThemeSwitch() {
  const [mode, setMode] = useState<Mode>(() => (localStorage.getItem(KEY) as Mode) || "system");

  useEffect(() => {
    apply(mode);
    if (mode === "system") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, mode);
    if (mode !== "system") return;
    const follow = () => apply("system"); // track the OS switching while the page is open
    night.addEventListener("change", follow);
    return () => night.removeEventListener("change", follow);
  }, [mode]);

  return (
    <div className="theme-switch" role="group" aria-label="Colour theme">
      {(["system", "light", "dark"] as const).map((m) => (
        <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}>
          {m[0].toUpperCase() + m.slice(1)}
        </button>
      ))}
    </div>
  );
}
