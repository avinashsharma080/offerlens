import { createContext, useContext, useEffect, useState } from "react";
import { Link, NavLink, Route, Routes } from "react-router-dom";
import { api, type Meta } from "./api";
import { TaxDrawer } from "./components/TaxDrawer";
import { ThemeSwitch } from "./components/ThemeSwitch";
import { isCustomised, usePersonal } from "./personal";
import { AskPage } from "./pages/Ask";
import { ComparePage } from "./pages/Compare";
import { OfferPage } from "./pages/Offer";
import { OffersPage } from "./pages/Offers";
import { PayslipPage } from "./pages/Payslip";

const MetaCtx = createContext<Meta | null>(null);
export const useMeta = () => useContext(MetaCtx);

export function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [taxOpen, setTaxOpen] = useState(false);
  const { personal } = usePersonal();

  useEffect(() => {
    api.meta().then(setMeta, (e) => setMetaError(e.message));
  }, []);

  return (
    <MetaCtx.Provider value={meta}>
      <div className="shell">
        <header className="rail">
          <Link to="/" className="brand" aria-label="OfferLens home">
            <img src="/favicon.svg" alt="" className="brand-mark" />
            OfferLens
          </Link>
          <nav className="nav" aria-label="Main">
            <NavLink to="/" end>Offers</NavLink>
            <NavLink to="/compare">Compare</NavLink>
            <NavLink to="/payslip">Payslip</NavLink>
            <NavLink to="/ask">Ask</NavLink>
          </nav>
          <div className="rail-foot">
            <ThemeSwitch />
            <button type="button" className="quiet" onClick={() => setTaxOpen(true)}>
              Your tax situation
            </button>
            <span className="small muted">
              {isCustomised(personal)
                ? "Your rent, deductions and bonus are included."
                : "Using defaults: new regime, full bonus, no rent."}
            </span>
            {meta && (
              <span className="small muted">
                AI: {meta.model}
                {meta.judge ? `, checked by ${meta.judge_model}` : ""}
              </span>
            )}
          </div>
        </header>

        <main className="main">
          {metaError && (
            <div className="note error" role="alert" style={{ marginBottom: 24 }}>
              {metaError}
            </div>
          )}
          <Routes>
            <Route path="/" element={<OffersPage />} />
            <Route path="/offers/:name" element={<OfferPage />} />
            <Route path="/compare" element={<ComparePage />} />
            <Route path="/payslip" element={<PayslipPage />} />
            <Route path="/ask" element={<AskPage />} />
            <Route
              path="*"
              element={
                <div className="page-head">
                  <h1>Nothing here</h1>
                  <p>
                    That page doesn't exist. <Link to="/">Go to your offers</Link>.
                  </p>
                </div>
              }
            />
          </Routes>
        </main>
      </div>
      {taxOpen && <TaxDrawer onClose={() => setTaxOpen(false)} />}
    </MetaCtx.Provider>
  );
}
