import "@fontsource-variable/schibsted-grotesk";
import "@fontsource-variable/literata";
import "./styles.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { App } from "./App";
import { PersonalProvider } from "./personal";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <PersonalProvider>
        <App />
      </PersonalProvider>
    </BrowserRouter>
  </StrictMode>,
);
