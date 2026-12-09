import type { LiveTranscriptMessage } from '../types/index.ts'

export interface FinalMessageOutcome {
  failed: boolean
  resolvedText: string
  nextStatus: 'error' | 'completed'
  errorMessage: string | null
  toastType: 'error' | 'info' | 'success'
  toastMessage: string
}

/**
 * Resolve UI state transitions for WebSocket `type: "final"` messages.
 * Preserves fallback text while clearly flagging failed finalization instead of
 * marking the session completed.
 */
export function resolveFinalMessageOutcome(
  msg: LiveTranscriptMessage,
  currentConfirmedText: string,
  currentInterimText: string
): FinalMessageOutcome {
  const serverText = (msg.transcript || msg.full_text || '').trim()
  const finalizationFailed = msg.status === 'error' || msg.is_final === false

  if (finalizationFailed) {
    const clientFallbackText = [currentConfirmedText.trim(), currentInterimText.trim()]
      .filter(Boolean)
      .join(' ')
      .trim()
    const resolvedText = serverText || clientFallbackText

    return {
      failed: true,
      resolvedText,
      nextStatus: 'error',
      errorMessage:
        msg.message ||
        (resolvedText
          ? 'Final transcription failed on the server. Any captured transcript so far is preserved below.'
          : 'Final transcription failed on the server. Please try again.'),
      toastType: 'error',
      toastMessage: resolvedText
        ? 'Final transcription failed. Captured transcript is preserved below.'
        : 'Final transcription failed on the server.',
    }
  }

  return {
    failed: false,
    resolvedText: serverText,
    nextStatus: 'completed',
    errorMessage: null,
    toastType: serverText ? 'success' : 'info',
    toastMessage: serverText
      ? 'Transcription finalized and ready to save.'
      : 'Recording stopped. No audible speech was detected.',
  }
}
