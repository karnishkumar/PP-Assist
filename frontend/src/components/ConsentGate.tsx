import { useId, useState } from "react";

/**
 * The first-run consent screen. Nothing else in the interface renders until a
 * participant has read this and agreed.
 *
 * The copy here is the study's information sheet, and it has to be *true*: every
 * item in the "what is recorded" list corresponds to a field the instrumentation
 * actually writes (`lib/study.ts`, `backend/schemas.py`), and the line about the
 * query being hashed or dropped corresponds to `STUDY_RAW_QUERIES` having no
 * plain option. A consent screen that overstated the protection would be worse
 * than none.
 */
export interface ConsentGateProps {
  /** Record consent and proceed. Wired to `useStudy().consent`. */
  onConsent: () => void;
  /** A consent call is in flight. */
  busy: boolean;
  /** The last consent error, or `null`. */
  error: string | null;
  /** The consent version being agreed to, shown for the record. */
  consentVersion: string;
}

export function ConsentGate({
  onConsent,
  busy,
  error,
  consentVersion,
}: ConsentGateProps): React.JSX.Element {
  const [agreed, setAgreed] = useState(false);
  const checkboxId = useId();

  return (
    <div className="consent">
      <div className="consent__card">
        <h1 className="consent__title">Take part in the PP-Assist study</h1>
        <p className="consent__lede">
          You are being invited to try a research tool that shows what a query gives away to a
          language model before it is sent, and to help evaluate whether it is understandable and
          useful. Taking part is voluntary. Please read this before you begin.
        </p>

        <section className="consent__section">
          <h2>What you will do</h2>
          <p>
            You will type queries as you normally would and use the interface to review and adjust
            what is sent. There are no right answers and nothing here is a test of you.
          </p>
        </section>

        <section className="consent__section">
          <h2>What is recorded</h2>
          <p>
            The study records how the tool is <em>used</em>, keyed to a random participant code.
            Specifically, per task:
          </p>
          <ul className="consent__list">
            <li>whether you completed the task, and the condition (protected or baseline);</li>
            <li>which of the tool&rsquo;s suggestions you accepted or changed;</li>
            <li>how many times you revised your query, and how long the task took;</li>
            <li>the privacy-risk score shown at the moment you sent.</li>
          </ul>
          <p>
            Your query text itself is <strong>not stored in readable form</strong>. Depending on
            the study&rsquo;s configuration it is either kept only as an irreversible hash or not
            kept at all.
          </p>
        </section>

        <section className="consent__section">
          <h2>Anonymity and your data</h2>
          <p>
            You are identified only by a random code generated in your browser. We do not ask for,
            and the tool has no field for, your name, email or any other identifying detail. The
            data stays on this machine and is used only to evaluate the tool for this dissertation.
          </p>
        </section>

        <section className="consent__section">
          <h2>Your right to withdraw</h2>
          <p>
            You may stop at any time. Choosing <em>Withdraw from the study</em> in the interface
            erases every record held under your participant code from the database on this machine,
            with no need to give a reason.
          </p>
        </section>

        <label className="consent__agree" htmlFor={checkboxId}>
          <input
            id={checkboxId}
            type="checkbox"
            checked={agreed}
            onChange={(event) => setAgreed(event.target.checked)}
          />
          <span>
            I have read and understood the above, and I consent to take part and to the anonymous
            data described being recorded.
          </span>
        </label>

        {error !== null && (
          <p className="consent__error" role="alert">
            Could not record your consent: {error}
          </p>
        )}

        <div className="consent__actions">
          <button
            type="button"
            className="button button--primary"
            disabled={!agreed || busy}
            onClick={onConsent}
          >
            {busy ? "Starting…" : "I consent — begin"}
          </button>
          <span className="consent__version">Consent form {consentVersion}</span>
        </div>
      </div>
    </div>
  );
}
