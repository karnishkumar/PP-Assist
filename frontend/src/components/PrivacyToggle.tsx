interface Props {
  privacyOn: boolean;
  onChange: (privacyOn: boolean) => void;
  disabled: boolean;
}

/**
 * Protected against Baseline — the study's two conditions.
 *
 * A radio group rather than a switch, because the two arms are a comparison
 * and both deserve a name on screen. "Baseline" is not "off": it is the control
 * condition, in which detection and scoring still run and the record still says
 * what *would* have been protected. A participant should be able to see which
 * condition they are in without inferring it from a toggle's position.
 */
export function PrivacyToggle({ privacyOn, onChange, disabled }: Props): React.JSX.Element {
  return (
    <fieldset className="toggle" disabled={disabled}>
      <legend className="toggle__legend">Condition</legend>
      <div className="toggle__options">
        <label className={`toggle__option${privacyOn ? " is-active" : ""}`}>
          <input
            type="radio"
            name="privacy"
            checked={privacyOn}
            onChange={() => onChange(true)}
          />
          <span className="toggle__label">Protected</span>
          <span className="toggle__hint">Only the sanitized query is sent.</span>
        </label>
        <label className={`toggle__option${!privacyOn ? " is-active" : ""}`}>
          <input
            type="radio"
            name="privacy"
            checked={!privacyOn}
            onChange={() => onChange(false)}
          />
          <span className="toggle__label">Baseline</span>
          <span className="toggle__hint">Your query is sent as typed.</span>
        </label>
      </div>
    </fieldset>
  );
}
