interface Props {
  sanitized: string | null;
  mappingSize: number;
  residualLeakCount: number;
  pending: boolean;
  privacyOn: boolean;
  rawQuery: string;
}

/**
 * What would actually be sent, updated as the user types.
 *
 * This is the panel the whole tool is for: it turns "your query is risky" into
 * "here is the sentence that leaves this machine". In baseline mode it shows
 * the raw query instead, and says so in as many words, because the control arm
 * of a study has to be visibly different rather than merely differently
 * configured.
 *
 * The preview is produced by `POST /reformulate`, which reaches no provider.
 * Nothing has been sent at this point and nothing has been logged.
 */
export function SanitizedPreview({
  sanitized,
  mappingSize,
  residualLeakCount,
  pending,
  privacyOn,
  rawQuery,
}: Props): React.JSX.Element {
  if (!privacyOn) {
    return (
      <section className="preview preview--baseline">
        <h2 className="preview__heading">What will be sent</h2>
        <p className="preview__text preview__text--raw">
          {rawQuery.trim().length === 0 ? <em>Nothing yet.</em> : rawQuery}
        </p>
        <p className="preview__warning">
          Protection is off. Your query goes to the provider exactly as typed, including everything
          highlighted above. Detection and scoring still run so the comparison has a control arm.
        </p>
      </section>
    );
  }

  return (
    <section className={`preview${pending ? " is-stale" : ""}`}>
      <h2 className="preview__heading">What will be sent</h2>
      <p className="preview__text">
        {sanitized === null || sanitized.trim().length === 0 ? (
          <em>Nothing yet.</em>
        ) : (
          sanitized
        )}
      </p>
      <p className="preview__meta">
        {mappingSize > 0 ? (
          <>
            {mappingSize} value{mappingSize === 1 ? "" : "s"} held locally so the answer can be
            restored. That lookup stays on this machine and is never part of a response.
          </>
        ) : (
          <>Nothing needs restoring: no placeholder in this query maps back to a specific value.</>
        )}
      </p>
      {residualLeakCount > 0 && (
        <p className="preview__warning">
          {residualLeakCount} detected value{residualLeakCount === 1 ? "" : "s"} still appear in the
          text above. That happens when the same value occurs somewhere the detector did not flag.
          Sending will be blocked.
        </p>
      )}
    </section>
  );
}
