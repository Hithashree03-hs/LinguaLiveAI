import assert from 'node:assert/strict'
import test from 'node:test'

import { resolveFinalMessageOutcome } from '../src/utils/finalMessage.ts'

test('preserves fallback transcript and flags error when status is error and is_final is false', () => {
  const outcome = resolveFinalMessageOutcome(
    {
      type: 'final',
      transcript: 'Confirmed text. pending words',
      full_text: 'Confirmed text. pending words',
      is_final: false,
      status: 'error',
      code: 'transcription_error',
      message: 'Failed to finalize transcript: engine crashed',
    },
    'Confirmed text.',
    'pending words'
  )

  assert.equal(outcome.failed, true)
  assert.equal(outcome.resolvedText, 'Confirmed text. pending words')
  assert.equal(outcome.nextStatus, 'error')
  assert.equal(outcome.errorMessage, 'Failed to finalize transcript: engine crashed')
  assert.equal(outcome.toastType, 'error')
  assert.match(outcome.toastMessage, /Final transcription failed/i)
})

test('falls back to client confirmed + interim text when failed final payload is empty', () => {
  const outcome = resolveFinalMessageOutcome(
    {
      type: 'final',
      transcript: '',
      full_text: '',
      is_final: false,
      status: 'error',
    },
    'Alpha beta',
    'gamma delta'
  )

  assert.equal(outcome.failed, true)
  assert.equal(outcome.resolvedText, 'Alpha beta gamma delta')
  assert.equal(outcome.nextStatus, 'error')
  assert.equal(outcome.toastType, 'error')
  assert.ok(outcome.errorMessage && outcome.errorMessage.includes('preserved below'))
})

test('treats is_final: false without status as failed finalization even when empty', () => {
  const outcome = resolveFinalMessageOutcome(
    {
      type: 'final',
      transcript: '',
      full_text: '',
      is_final: false,
    },
    '',
    ''
  )

  assert.equal(outcome.failed, true)
  assert.equal(outcome.resolvedText, '')
  assert.equal(outcome.nextStatus, 'error')
  assert.equal(outcome.toastType, 'error')
})

test('preserves normal successful finalization flow with transcript and silent recordings', () => {
  const okWithSpeech = resolveFinalMessageOutcome(
    {
      type: 'final',
      transcript: 'Hello world.',
      full_text: 'Hello world.',
      is_final: true,
    },
    'Hello',
    'world'
  )
  assert.equal(okWithSpeech.failed, false)
  assert.equal(okWithSpeech.resolvedText, 'Hello world.')
  assert.equal(okWithSpeech.nextStatus, 'completed')
  assert.equal(okWithSpeech.toastType, 'success')
  assert.equal(okWithSpeech.toastMessage, 'Transcription finalized and ready to save.')

  const okSilent = resolveFinalMessageOutcome(
    {
      type: 'final',
      transcript: '',
      full_text: '',
      is_final: true,
    },
    '',
    ''
  )
  assert.equal(okSilent.failed, false)
  assert.equal(okSilent.resolvedText, '')
  assert.equal(okSilent.nextStatus, 'completed')
  assert.equal(okSilent.toastType, 'info')
  assert.equal(okSilent.toastMessage, 'Recording stopped. No audible speech was detected.')
})
