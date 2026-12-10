export interface StopSocketLike {
  readyState: number
}

export interface StopFinalizationParams<T extends StopSocketLike> {
  getSocket: () => T | null
  isSocketReady: () => boolean
  awaitChunkChain: () => Promise<void>
  flushPendingChunks: () => Promise<void>
  waitForSocketReady: (socket: T, timeoutMs: number) => Promise<void>
  sendStop: (socket: T) => void
  timeoutMs?: number
}

export type StopFinalizationResult = 'sent' | 'disconnected'

const WS_CONNECTING = 0
const WS_OPEN = 1

export async function finalizeStopOverSocket<T extends StopSocketLike>({
  getSocket,
  isSocketReady,
  awaitChunkChain,
  flushPendingChunks,
  waitForSocketReady,
  sendStop,
  timeoutMs = 15000,
}: StopFinalizationParams<T>): Promise<StopFinalizationResult> {
  await awaitChunkChain()

  const initialSocket = getSocket()
  if (
    initialSocket &&
    (initialSocket.readyState === WS_CONNECTING ||
      (initialSocket.readyState === WS_OPEN && !isSocketReady()))
  ) {
    await waitForSocketReady(initialSocket, timeoutMs)
  }

  const activeSocket = getSocket()
  if (!activeSocket || activeSocket.readyState !== WS_OPEN || !isSocketReady()) {
    return 'disconnected'
  }

  await flushPendingChunks()

  const readySocket = getSocket()
  if (!readySocket || readySocket !== activeSocket || readySocket.readyState !== WS_OPEN || !isSocketReady()) {
    return 'disconnected'
  }

  sendStop(readySocket)
  return 'sent'
}
