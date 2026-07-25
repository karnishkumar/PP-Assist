import { useEffect, useState } from "react";

/**
 * Return `value` once it has stopped changing for `delayMs`.
 *
 * The debounce is applied to the *value*, not to the request, so the analysed
 * text and the text on screen are two clearly separate things. That matters
 * more than it sounds: a highlight is positioned by character offsets, and an
 * offset is only meaningful against the exact string it was computed from.
 * Keeping the analysed string around lets the highlighter render offsets
 * against the text they describe, and lets the interface notice when the two
 * have diverged rather than drawing a stale highlight over new characters.
 */
export function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [settled, setSettled] = useState<T>(value);

  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), delayMs);
    return () => clearTimeout(timer);
  }, [value, delayMs]);

  return settled;
}
