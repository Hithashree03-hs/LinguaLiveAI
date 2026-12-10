import assert from 'node:assert/strict'
import test from 'node:test'

import { finalizeStopOverSocket, type StopSocketLike } from '../src/utils/stopFinalization.ts'

test('waits for socket handshake readiness, flushes queued tail chunks, then sends stop', async () => {
  const socket: StopSocketLike = { readyState: 0 }
  let socketReady = false
  const events: string[] = []
  const pendingChunks = ['header-chunk', 'tail-chunk']

  const result = await finalizeStopOverSocket({
    getSocket: () => socket,
    isSocketReady: () => socketReady,
    awaitChunkChain: async () => {
      events.push('awaitChunkChain')
    },
    waitForSocketReady: async () => {
      events.push('waitForSocketReady')
      socket.readyState = 1
      socketReady = true
    },
    flushPendingChunks: async () => {
      events.push(`flush:${pendingChunks.join(',')}`)
      pendingChunks.length = 0
    },
    sendStop: () => {
      events.push('sendStop')
    },
  })

  assert.equal(result, 'sent')
  assert.deepEqual(events, [
    'awaitChunkChain',
    'waitForSocketReady',
    'flush:header-chunk,tail-chunk',
    'sendStop',
  ])
})

test('waits when socket is open before server ready message arrives', async () => {
  const socket: StopSocketLike = { readyState: 1 }
  let socketReady = false
  let waitCalled = false
  const sent: string[] = []

  const result = await finalizeStopOverSocket({
    getSocket: () => socket,
    isSocketReady: () => socketReady,
    awaitChunkChain: async () => {},
    waitForSocketReady: async () => {
      waitCalled = true
      socketReady = true
    },
    flushPendingChunks: async () => {
      sent.push('chunks')
    },
    sendStop: () => {
      sent.push('stop')
    },
  })

  assert.equal(result, 'sent')
  assert.equal(waitCalled, true)
  assert.deepEqual(sent, ['chunks', 'stop'])
})

test('sends stop immediately without waiting when socket is already open and ready', async () => {
  const socket: StopSocketLike = { readyState: 1 }
  let waitCalled = false
  const events: string[] = []

  const result = await finalizeStopOverSocket({
    getSocket: () => socket,
    isSocketReady: () => true,
    awaitChunkChain: async () => {
      events.push('chain')
    },
    waitForSocketReady: async () => {
      waitCalled = true
    },
    flushPendingChunks: async () => {
      events.push('flush')
    },
    sendStop: () => {
      events.push('stop')
    },
  })

  assert.equal(result, 'sent')
  assert.equal(waitCalled, false)
  assert.deepEqual(events, ['chain', 'flush', 'stop'])
})

test('returns disconnected and does not send stop if socket closes during handshake or flush', async () => {
  const socket: StopSocketLike = { readyState: 1 }
  let socketReady = true
  let stopSent = false

  const result = await finalizeStopOverSocket({
    getSocket: () => socket,
    isSocketReady: () => socketReady,
    awaitChunkChain: async () => {},
    waitForSocketReady: async () => {},
    flushPendingChunks: async () => {
      socket.readyState = 3
      socketReady = false
    },
    sendStop: () => {
      stopSent = true
    },
  })

  assert.equal(result, 'disconnected')
  assert.equal(stopSent, false)
})
