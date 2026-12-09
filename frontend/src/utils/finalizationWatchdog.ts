export function shouldRefreshFinalizationWatchdog(
  messageType: string,
  finalizationPending: boolean
): boolean {
  return finalizationPending && messageType === 'pong'
}
