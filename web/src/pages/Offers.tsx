import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, type OfferAnalysis, type OfferSummary } from "../api";
import { useMeta } from "../App";
import { ErrorNote, useJob, Working } from "../components/Job";
import { emptySource, isReady, SourcePicker, toForm } from "../components/SourcePicker";
import { lakh, savedWhen } from "../format";

export function OffersPage() {
  const meta = useMeta();
  const navigate = useNavigate();
  const [offers, setOffers] = useState<OfferSummary[] | null>(null);
  const [source, setSource] = useState(emptySource());
  const job = useJob<{ name: string; analysis: OfferAnalysis }>();

  const refresh = () => api.offers().then(setOffers, (e) => job.setError(e.message));
  useEffect(() => {
    refresh();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const analyse = async () => {
    const res = await job.run(() => api.analyze(toForm(source)));
    if (res) navigate(`/offers/${encodeURIComponent(res.name)}`);
  };

  const remove = async (name: string) => {
    await api.deleteOffer(name);
    refresh();
  };

  return (
    <div className="page">
      <div className="page-head">
        <h1>Your offers</h1>
        <p>
          Add an offer letter to see what it really pays each month and which clauses could cost
          you, each one marked on the line of the letter it comes from.
        </p>
      </div>

      <section className="section" aria-labelledby="add">
        <h2 id="add">Analyse a letter</h2>
        <SourcePicker
          what="offer letter"
          value={source}
          onChange={setSource}
          samples={meta?.sample_offers ?? []}
          passwordHint="Offer letters are rarely locked. If yours is, the password usually comes in the same email."
        />
        <div className="row">
          <button type="button" onClick={analyse} disabled={!isReady(source) || job.running}>
            Analyse letter
          </button>
          <span className="small muted">
            Takes about a minute: one agent reads the salary, another reviews every clause.
          </span>
        </div>
        {job.running && <Working title="Reading your letter" steps={job.steps} />}
        <ErrorNote message={job.error} />
      </section>

      <section className="section" aria-labelledby="saved">
        <div className="section-head">
          <h2 id="saved">Analysed</h2>
          {offers && offers.length > 1 && (
            <Link to="/compare" className="button quiet">
              Compare offers
            </Link>
          )}
        </div>
        {offers === null ? (
          <p className="muted">Loading…</p>
        ) : offers.length === 0 ? (
          <p className="muted">
            Nothing yet. Analyse your letter above, or try a sample to see what you get.
          </p>
        ) : (
          <div className="list">
            {offers.map((o) => (
              <div className="list-row" key={o.name}>
                <div>
                  <Link className="name" to={`/offers/${encodeURIComponent(o.name)}`}>
                    {o.name}
                  </Link>
                  <div className="flags">
                    <span className={o.red_flags ? "bad" : ""}>
                      {o.red_flags} red {o.red_flags === 1 ? "flag" : "flags"}
                    </span>
                    <span>{o.cautions} to check</span>
                    <span>{o.positives} in your favour</span>
                    {!o.salary_ok && <span className="bad">salary needs your review</span>}
                    {o.saved_at && <span>saved {savedWhen(o.saved_at)}</span>}
                  </div>
                </div>
                <span className="num">{o.stated_ctc ? `${lakh(o.stated_ctc)} CTC` : ""}</span>
                <button
                  type="button"
                  className="link danger"
                  onClick={() => remove(o.name)}
                  aria-label={`Delete ${o.name}`}
                >
                  Delete
                </button>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
