import assert from 'node:assert/strict'
import test from 'node:test'

import { shouldRefreshFinalizationWatchdog } from '../src/utils/finalizationWatchdog.ts'

test('a WebSocket pong keeps a pending finalization watchdog alive', () => {
  assert.equal(shouldRefreshFinalizationWatchdog('pong', true), true)
})

test('ordinary messages and pongs outside finalization do not refresh the watchdog', () => {
  assert.equal(shouldRefreshFinalizationWatchdog('transcript_update', true), false)
  assert.equal(shouldRefreshFinalizationWatchdog('pong', false), false)
})
