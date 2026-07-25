/**
 * Enrolment state for the usability study, and the two acts that change it.
 *
 * A thin bridge between `lib/study` (pure, persisted enrolment) and `api/client`
 * (the network). It holds no telemetry -- that is measured in `App` and sent per
 * task -- only whether there is a consented participant and what their anonymous
 * id is.
 */

import { useCallback, useState } from "react";

import { eraseParticipant, recordConsent } from "../api/client";
import {
  STUDY_CONSENT_VERSION,
  clearEnrolment,
  conditionFor,
  loadEnrolment,
  newParticipantId,
  saveEnrolment,
} from "../lib/study";

export interface Study {
  /** The anonymous participant id, or `null` before consent. */
  participantId: string | null;
  /** Whether a participant has consented under the current consent version. */
  consented: boolean;
  /** A consent or withdrawal call is in flight. */
  busy: boolean;
  /** The last consent/withdrawal error, or `null`. */
  error: string | null;
  /** Record consent and enrol. `privacyOn` seeds the initial condition. */
  consent: (privacyOn: boolean) => Promise<void>;
  /** Withdraw: erase this participant's study data and forget the enrolment. */
  withdraw: () => Promise<void>;
}

/**
 * Manage the consented-participant lifecycle.
 *
 * Consent is gated on the server call succeeding: enrolment is only saved once
 * the consent row is written, so a participant is never treated as enrolled
 * while the record of their consent failed to persist. A stored enrolment at a
 * superseded consent version reads as *not* consented, so the gate reappears
 * rather than binding a participant to wording they did not see.
 */
export function useStudy(): Study {
  const [enrolment, setEnrolment] = useState(() => loadEnrolment());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const consented = enrolment !== null && enrolment.consentVersion === STUDY_CONSENT_VERSION;

  const consent = useCallback(async (privacyOn: boolean): Promise<void> => {
    setBusy(true);
    setError(null);
    const participantId = newParticipantId();
    try {
      await recordConsent({
        participant_id: participantId,
        consent_version: STUDY_CONSENT_VERSION,
        condition: conditionFor(privacyOn),
      });
      const next = { participantId, consentVersion: STUDY_CONSENT_VERSION };
      saveEnrolment(next);
      setEnrolment(next);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }, []);

  const withdraw = useCallback(async (): Promise<void> => {
    if (enrolment === null) return;
    setBusy(true);
    setError(null);
    try {
      await eraseParticipant(enrolment.participantId);
      clearEnrolment();
      setEnrolment(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }, [enrolment]);

  return {
    participantId: enrolment?.participantId ?? null,
    consented,
    busy,
    error,
    consent,
    withdraw,
  };
}
