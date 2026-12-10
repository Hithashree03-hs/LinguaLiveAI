import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Copy,
  ExternalLink,
  Languages,
  Loader2,
  Mic,
  Pause,
  Play,
  RotateCcw,
  Save,
  Square,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { ApiError, buildWsTranscribeUrl, transcriptionsApi } from '../api/client'
import { AudioWaveform } from '../components/transcription/AudioWaveform'
import { LanguageBadge } from '../components/ui/Primitives'
import { useAuth } from '../context/AuthContext'
import { useToast } from '../context/ToastContext'
import type { LiveTranscriptMessage } from '../types'
import { countWords, formatDuration } from '../utils/format'
import { resolveFinalMessageOutcome } from '../utils/finalMessage'
import { shouldRefreshFinalizationWatchdog } from '../utils/finalizationWatchdog'
import { finalizeStopOverSocket } from '../utils/stopFinalization'

type RecordingStatus =
  | 'idle'
  | 'connecting'
  | 'recording'
  | 'paused'
  | 'finalizing'
  | 'completed'
  | 'error'

type SocketStatus = 'disconnected' | 'connecting' | 'connected' | 'reconnecting'

const FINALIZATION_TIMEOUT_MS = 60000

const PREFERRED_MIME_TYPES = [
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/ogg;codecs=opus',
  'audio/mp4',
]

function selectSupportedMimeType(): string {
  if (typeof MediaRecorder === 'undefined') return ''
  for (const mime of PREFERRED_MIME_TYPES) {
    if (MediaRecorder.isTypeSupported(mime)) {
      return mime
    }
  }
  return ''
}

function formatDefaultTitle(): string {
  const now = new Date()
  const formatted = new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  }).format(now)
  return `Session — ${formatted}`
}

export function LiveTranscribePage() {
  const { token } = useAuth()
  const { showToast } = useToast()

  const [status, setStatus] = useState<RecordingStatus>('idle')
  const [socketStatus, setSocketStatus] = useState<SocketStatus>('disconnected')
  const [reconnectAttempt, setReconnectAttempt] = useState(0)
  const [serverProcessing, setServerProcessing] = useState(false)

  const [languageHint, setLanguageHint] = useState<'auto' | 'hi-en' | 'hi' | 'en'>(() => {
    const saved = localStorage.getItem('lingualive_default_lang')
    return saved === 'hi' || saved === 'en' || saved === 'hi-en' ? saved : 'auto'
  })

  const [confirmedText, setConfirmedText] = useState('')
  const [interimText, setInterimText] = useState('')
  const [detectedLanguage, setDetectedLanguage] = useState<string>(languageHint)
  const [detectedLanguages, setDetectedLanguages] = useState<string[]>([])
  const [languageConfidence, setLanguageConfidence] = useState<number>(0)

  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [title, setTitle] = useState(formatDefaultTitle)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [permissionDenied, setPermissionDenied] = useState(false)

  const [isSaving, setIsSaving] = useState(false)
  const [savedRecordId, setSavedRecordId] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)
  const [analyserNode, setAnalyserNode] = useState<AnalyserNode | null>(null)

  // Refs for clean async WebSocket + MediaRecorder orchestration
  const wsRef = useRef<WebSocket | null>(null)
  const wsReadyRef = useRef(false)
  const readyWaitersRef = useRef<Set<() => void>>(new Set())
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const pendingChunksRef = useRef<Blob[]>([])
  const statusRef = useRef<RecordingStatus>('idle')
  const confirmedTextRef = useRef('')
  const interimTextRef = useRef('')
  const elapsedSecondsRef = useRef(0)
  const chunkSendChainRef = useRef<Promise<void>>(Promise.resolve())
  const clientRequestIdRef = useRef<string>(crypto.randomUUID())

  // Accurate active-time timer refs
  const accumulatedMsRef = useRef(0)
  const activeSegmentStartMsRef = useRef<number | null>(null)
  const timerIntervalRef = useRef<number | null>(null)
  const heartbeatIntervalRef = useRef<number | null>(null)
  const reconnectTimerRef = useRef<number | null>(null)
  const finalizeFallbackRef = useRef<number | null>(null)
  const finalizationTimeoutHandlerRef = useRef<(() => void) | null>(null)
  const finalizationTimingRef = useRef<{
    clickedAt: number
    recorderStoppedAt: number | null
    stopSentAt: number | null
  } | null>(null)
  const manualStopRef = useRef(false)
  const transcriptScrollRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    statusRef.current = status
  }, [status])

  useEffect(() => {
    confirmedTextRef.current = confirmedText
  }, [confirmedText])

  useEffect(() => {
    interimTextRef.current = interimText
  }, [interimText])

  useEffect(() => {
    elapsedSecondsRef.current = elapsedSeconds
  }, [elapsedSeconds])

  const combinedTranscript = [confirmedText.trim(), interimText.trim()]
    .filter(Boolean)
    .join(' ')
    .trim()

  useEffect(() => {
    const container = transcriptScrollRef.current
    if (!container || (!confirmedText && !interimText)) return
    container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' })
  }, [confirmedText, interimText])

  const clearTimers = useCallback(() => {
    if (timerIntervalRef.current !== null) {
      window.clearInterval(timerIntervalRef.current)
      timerIntervalRef.current = null
    }
    if (heartbeatIntervalRef.current !== null) {
      window.clearInterval(heartbeatIntervalRef.current)
      heartbeatIntervalRef.current = null
    }
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current)
      reconnectTimerRef.current = null
    }
    if (finalizeFallbackRef.current !== null) {
      window.clearTimeout(finalizeFallbackRef.current)
      finalizeFallbackRef.current = null
    }
    finalizationTimeoutHandlerRef.current = null
  }, [])

  const refreshFinalizationWatchdog = useCallback(() => {
    if (finalizeFallbackRef.current !== null) {
      window.clearTimeout(finalizeFallbackRef.current)
      finalizeFallbackRef.current = null
    }
    const onTimeout = finalizationTimeoutHandlerRef.current
    if (!onTimeout) return
    finalizeFallbackRef.current = window.setTimeout(() => {
      finalizeFallbackRef.current = null
      finalizationTimeoutHandlerRef.current = null
      onTimeout()
    }, FINALIZATION_TIMEOUT_MS)
  }, [])

  const stopMediaHardware = useCallback(() => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      try {
        mediaRecorderRef.current.stop()
      } catch {
        // ignore if already stopped
      }
    }
    mediaRecorderRef.current = null

    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop())
      mediaStreamRef.current = null
    }

    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {})
      audioCtxRef.current = null
    }
    setAnalyserNode(null)
  }, [])

  const resolveSocketWaiters = useCallback(() => {
    readyWaitersRef.current.forEach((resolve) => resolve())
  }, [])

  const waitForSocketReady = useCallback((targetWs: WebSocket, timeoutMs: number): Promise<void> => {
    const alreadySettled =
      wsRef.current !== targetWs ||
      (targetWs.readyState === WebSocket.OPEN && wsReadyRef.current) ||
      targetWs.readyState > WebSocket.OPEN
    if (alreadySettled) {
      return Promise.resolve()
    }
    return new Promise((resolve) => {
      let settled = false
      let timer: number | null = null
      const check = () => {
        if (settled) return
        if (
          wsRef.current !== targetWs ||
          (targetWs.readyState === WebSocket.OPEN && wsReadyRef.current) ||
          targetWs.readyState > WebSocket.OPEN
        ) {
          cleanup()
        }
      }
      const cleanup = () => {
        if (settled) return
        settled = true
        readyWaitersRef.current.delete(check)
        if (timer !== null) {
          window.clearTimeout(timer)
        }
        resolve()
      }
      readyWaitersRef.current.add(check)
      timer = window.setTimeout(cleanup, timeoutMs)
      check()
    })
  }, [])

  const closeWebSocket = useCallback(() => {
    wsReadyRef.current = false
    resolveSocketWaiters()
    if (heartbeatIntervalRef.current !== null) {
      window.clearInterval(heartbeatIntervalRef.current)
      heartbeatIntervalRef.current = null
    }
    if (wsRef.current) {
      wsRef.current.onopen = null
      wsRef.current.onmessage = null
      wsRef.current.onerror = null
      wsRef.current.onclose = null
      if (
        wsRef.current.readyState === WebSocket.OPEN ||
        wsRef.current.readyState === WebSocket.CONNECTING
      ) {
        wsRef.current.close(1000, 'Client closed session')
      }
      wsRef.current = null
    }
    setSocketStatus('disconnected')
  }, [])

  useEffect(() => {
    return () => {
      manualStopRef.current = true
      clearTimers()
      stopMediaHardware()
      closeWebSocket()
    }
  }, [clearTimers, stopMediaHardware, closeWebSocket])

  const startTimerLoop = useCallback(() => {
    if (timerIntervalRef.current !== null) {
      window.clearInterval(timerIntervalRef.current)
    }
    activeSegmentStartMsRef.current = Date.now()
    timerIntervalRef.current = window.setInterval(() => {
      const activeMs =
        activeSegmentStartMsRef.current !== null
          ? Date.now() - activeSegmentStartMsRef.current
          : 0
      const totalSec = (accumulatedMsRef.current + activeMs) / 1000
      setElapsedSeconds(totalSec)
    }, 250)
  }, [])

  const pauseTimerLoop = useCallback(() => {
    if (activeSegmentStartMsRef.current !== null) {
      accumulatedMsRef.current += Date.now() - activeSegmentStartMsRef.current
      activeSegmentStartMsRef.current = null
    }
    if (timerIntervalRef.current !== null) {
      window.clearInterval(timerIntervalRef.current)
      timerIntervalRef.current = null
    }
    setElapsedSeconds(accumulatedMsRef.current / 1000)
  }, [])

  const sendBlobOverWs = useCallback(async (blob: Blob, targetWs: WebSocket): Promise<boolean> => {
    try {
      const buf = await blob.arrayBuffer()
      if (
        wsRef.current === targetWs &&
        targetWs.readyState === WebSocket.OPEN &&
        wsReadyRef.current
      ) {
        targetWs.send(buf)
        return true
      }
      return false
    } catch {
      return false
    }
  }, [])

  const drainPendingQueue = useCallback(async () => {
    const ws = wsRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN || !wsReadyRef.current) return
    while (pendingChunksRef.current.length > 0) {
      const nextBlob = pendingChunksRef.current[0]
      if (!nextBlob || nextBlob.size === 0) {
        pendingChunksRef.current.shift()
        continue
      }
      const sent = await sendBlobOverWs(nextBlob, ws)
      if (!sent) break
      pendingChunksRef.current.shift()
    }
  }, [sendBlobOverWs])

  const flushPendingChunks = useCallback(() => {
    chunkSendChainRef.current = chunkSendChainRef.current.then(
      drainPendingQueue,
      drainPendingQueue
    )
    return chunkSendChainRef.current
  }, [drainPendingQueue])

  const createMediaRecorderForStream = useCallback(
    (stream: MediaStream) => {
      const mimeType = selectSupportedMimeType()
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)

      recorder.ondataavailable = (event: BlobEvent) => {
        if (!event.data || event.data.size === 0) return
        const chunkBlob = event.data
        chunkSendChainRef.current = chunkSendChainRef.current.then(async () => {
          await drainPendingQueue()
          const ws = wsRef.current
          if (
            pendingChunksRef.current.length === 0 &&
            ws &&
            ws.readyState === WebSocket.OPEN &&
            wsReadyRef.current
          ) {
            const sent = await sendBlobOverWs(chunkBlob, ws)
            if (!sent) {
              pendingChunksRef.current.push(chunkBlob)
            }
          } else {
            pendingChunksRef.current.push(chunkBlob)
          }
        })
      }

      recorder.onerror = () => {
        setErrorMessage('Microphone recorder encountered an unexpected audio error.')
      }

      mediaRecorderRef.current = recorder
      recorder.start(1000)
      return recorder
    },
    [drainPendingQueue, sendBlobOverWs]
  )

  const openWebSocketConnection = useCallback(
    (isReconnect: boolean, attempt = 0) => {
      if (!token) {
        setErrorMessage('Authentication session expired. Please sign in again.')
        setStatus('error')
        return
      }

      setSocketStatus(isReconnect ? 'reconnecting' : 'connecting')
      const wsUrl = buildWsTranscribeUrl(languageHint)
      const ws = new WebSocket(wsUrl)
      wsRef.current = ws
      wsReadyRef.current = false

      ws.onopen = () => {
        setReconnectAttempt(0)
        // Authenticate via first JSON message so the JWT is never exposed in URL query strings
        ws.send(JSON.stringify({ type: 'auth', token }))
        if (heartbeatIntervalRef.current !== null) {
          window.clearInterval(heartbeatIntervalRef.current)
        }
        heartbeatIntervalRef.current = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN && wsReadyRef.current) {
            ws.send(JSON.stringify({ type: 'ping' }))
          }
        }, 15000)
      }

      ws.onmessage = async (event) => {
        if (typeof event.data !== 'string') return
        let msg: LiveTranscriptMessage
        try {
          msg = JSON.parse(event.data) as LiveTranscriptMessage
        } catch {
          return
        }

        if (msg.type === 'ready') {
          setSocketStatus('connected')
          setErrorMessage(null)

          if (isReconnect) {
            const isCurrentlyPaused = statusRef.current === 'paused'
            ws.send(
              JSON.stringify({
                type: 'resume_stream',
                confirmed_text: confirmedTextRef.current,
                elapsed_seconds: elapsedSecondsRef.current,
                paused: isCurrentlyPaused,
              })
            )
            // Restart MediaRecorder on the existing MediaStream so chunk 0 contains a fresh WebM header
            if (mediaStreamRef.current) {
              if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
                try {
                  mediaRecorderRef.current.ondataavailable = null
                  mediaRecorderRef.current.stop()
                } catch {
                  // ignore
                }
              }
              await chunkSendChainRef.current
              pendingChunksRef.current = []
              const restarted = createMediaRecorderForStream(mediaStreamRef.current)
              if (isCurrentlyPaused && restarted.state === 'recording') {
                restarted.pause()
              }
            }
          } else {
            ws.send(
              JSON.stringify({
                type: 'config',
                language_hint: languageHint,
              })
            )
            setStatus((curr) => (curr === 'connecting' ? 'recording' : curr))
          }

          if (wsRef.current === ws && ws.readyState === WebSocket.OPEN) {
            wsReadyRef.current = true
            resolveSocketWaiters()
            await flushPendingChunks()
          }
        } else if (msg.type === 'status') {
          setServerProcessing(msg.status === 'processing' || msg.status === 'finalizing')
        } else if (msg.type === 'transcript_update') {
          setServerProcessing(false)
          if (typeof msg.confirmed_text === 'string') {
            setConfirmedText(msg.confirmed_text)
          }
          if (typeof msg.interim_text === 'string') {
            setInterimText(msg.interim_text)
          }
          if (msg.language) setDetectedLanguage(msg.language)
          if (msg.detected_languages) setDetectedLanguages(msg.detected_languages)
          if (typeof msg.language_probability === 'number') {
            setLanguageConfidence(msg.language_probability)
          }
        } else if (msg.type === 'final') {
          const timing = finalizationTimingRef.current
          if (timing) {
            const finalAt = performance.now()
            console.info('[transcription] finalization timing (ms)', {
              clickToRecorderStop: timing.recorderStoppedAt === null
                ? null
                : Math.round(timing.recorderStoppedAt - timing.clickedAt),
              clickToStopSent: timing.stopSentAt === null
                ? null
                : Math.round(timing.stopSentAt - timing.clickedAt),
              stopSentToFinal: timing.stopSentAt === null
                ? null
                : Math.round(finalAt - timing.stopSentAt),
              clickToFinal: Math.round(finalAt - timing.clickedAt),
            })
            finalizationTimingRef.current = null
          }
          if (finalizeFallbackRef.current !== null) {
            window.clearTimeout(finalizeFallbackRef.current)
            finalizeFallbackRef.current = null
          }
          finalizationTimeoutHandlerRef.current = null
          setServerProcessing(false)
          const outcome = resolveFinalMessageOutcome(
            msg,
            confirmedTextRef.current,
            interimTextRef.current
          )
          setConfirmedText(outcome.resolvedText)
          setInterimText('')
          if (msg.language) setDetectedLanguage(msg.language)
          if (msg.detected_languages) setDetectedLanguages(msg.detected_languages)
          if (typeof msg.language_probability === 'number') {
            setLanguageConfidence(msg.language_probability)
          }
          closeWebSocket()
          if (outcome.failed) {
            setStatus('error')
            setErrorMessage(outcome.errorMessage)
          } else {
            setStatus('completed')
          }
          showToast(outcome.toastMessage, outcome.toastType)
        } else if (msg.type === 'error') {
          setServerProcessing(false)
          setErrorMessage(msg.message || 'Speech recognition encountered an error.')
        } else if (
          shouldRefreshFinalizationWatchdog(msg.type, finalizeFallbackRef.current !== null)
        ) {
          // The server answers heartbeats while Faster-Whisper is still working.
          // Keep the inactivity watchdog from closing a healthy, slow finalization.
          refreshFinalizationWatchdog()
        }
      }

      ws.onerror = () => {
        // Handled cleanly in onclose
      }

      ws.onclose = (closeEvent) => {
        wsReadyRef.current = false
        resolveSocketWaiters()
        if (heartbeatIntervalRef.current !== null) {
          window.clearInterval(heartbeatIntervalRef.current)
          heartbeatIntervalRef.current = null
        }

        const currentStatus = statusRef.current
        if (currentStatus === 'finalizing') {
          if (finalizeFallbackRef.current !== null) {
            window.clearTimeout(finalizeFallbackRef.current)
            finalizeFallbackRef.current = null
          }
          finalizationTimeoutHandlerRef.current = null
          setServerProcessing(false)
          const mergedText = [confirmedTextRef.current.trim(), interimTextRef.current.trim()]
            .filter(Boolean)
            .join(' ')
            .trim()
          setConfirmedText(mergedText)
          setInterimText('')
          setSocketStatus('disconnected')
          if (mergedText) {
            setErrorMessage(
              'Connection closed before server finished finalizing tail audio. Captured transcript is preserved below.'
            )
            setStatus('completed')
          } else {
            setErrorMessage(
              'Connection closed before the server finished finalizing transcription. Please try again.'
            )
            setStatus('error')
          }
          return
        }

        if (manualStopRef.current || currentStatus === 'completed' || currentStatus === 'idle') {
          setSocketStatus('disconnected')
          return
        }

        if (closeEvent.code === 1008) {
          setSocketStatus('disconnected')
          setErrorMessage(
            closeEvent.reason || 'WebSocket authentication failed. Please sign in again.'
          )
          pauseTimerLoop()
          stopMediaHardware()
          setStatus('error')
          return
        }

        // Unexpected disconnect during active recording/paused -> exponential backoff reconnect
        if (attempt < 5) {
          const nextAttempt = attempt + 1
          const delayMs = Math.min(8000, 1000 * Math.pow(1.6, attempt))
          setReconnectAttempt(nextAttempt)
          setSocketStatus('reconnecting')
          reconnectTimerRef.current = window.setTimeout(() => {
            openWebSocketConnection(true, nextAttempt)
          }, delayMs)
        } else {
          setSocketStatus('disconnected')
          setErrorMessage(
            'Lost connection to the transcription server after multiple retries. You can save any captured transcript below.'
          )
          pauseTimerLoop()
          stopMediaHardware()
          setStatus(confirmedTextRef.current ? 'completed' : 'error')
        }
      }
    },
    [
      closeWebSocket,
      createMediaRecorderForStream,
      flushPendingChunks,
      languageHint,
      pauseTimerLoop,
      resolveSocketWaiters,
      showToast,
      stopMediaHardware,
      token,
    ]
  )

  const handleStart = async () => {
    clearTimers()
    setErrorMessage(null)
    setPermissionDenied(false)
    setSavedRecordId(null)
    setCopied(false)
    setConfirmedText('')
    setInterimText('')
    setDetectedLanguage(languageHint)
    setDetectedLanguages([])
    setLanguageConfidence(0)
    setElapsedSeconds(0)
    setTitle(formatDefaultTitle())
    accumulatedMsRef.current = 0
    activeSegmentStartMsRef.current = null
    pendingChunksRef.current = []
    clientRequestIdRef.current = crypto.randomUUID()
    manualStopRef.current = false
    finalizationTimingRef.current = null

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setErrorMessage(
        'Microphone recording is not supported in this browser or requires a secure HTTPS / localhost connection.'
      )
      setStatus('error')
      return
    }

    if (typeof MediaRecorder === 'undefined') {
      setErrorMessage('MediaRecorder API is unavailable in this browser.')
      setStatus('error')
      return
    }

    setStatus('connecting')

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      })
      mediaStreamRef.current = stream

      // Setup Web Audio API waveform analyser
      const AudioContextCtor =
        window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
      if (AudioContextCtor) {
        const audioCtx = new AudioContextCtor()
        audioCtxRef.current = audioCtx
        const source = audioCtx.createMediaStreamSource(stream)
        const analyser = audioCtx.createAnalyser()
        analyser.fftSize = 128
        analyser.smoothingTimeConstant = 0.78
        source.connect(analyser)
        setAnalyserNode(analyser)
      }

      createMediaRecorderForStream(stream)
      startTimerLoop()
      openWebSocketConnection(false, 0)
    } catch (err) {
      stopMediaHardware()
      clearTimers()
      const domErr = err as DOMException
      if (domErr?.name === 'NotAllowedError' || domErr?.name === 'PermissionDeniedError') {
        setPermissionDenied(true)
        setErrorMessage(
          'Microphone permission was denied. Please enable microphone access in your browser site settings and retry.'
        )
      } else if (domErr?.name === 'NotFoundError') {
        setErrorMessage('No microphone hardware was found on this device.')
      } else if (domErr?.name === 'NotReadableError') {
        setErrorMessage('Your microphone is currently busy or locked by another application.')
      } else {
        setErrorMessage(domErr?.message || 'Could not start microphone capture.')
      }
      setStatus('error')
    }
  }

  const handlePause = () => {
    if (status !== 'recording') return
    const recorder = mediaRecorderRef.current
    if (recorder && recorder.state === 'recording') {
      recorder.pause()
    }
    pauseTimerLoop()
    setStatus('paused')
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'pause' }))
    }
  }

  const handleResume = () => {
    if (status !== 'paused') return
    const recorder = mediaRecorderRef.current
    if (recorder && recorder.state === 'paused') {
      recorder.resume()
    }
    startTimerLoop()
    setStatus('recording')
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'resume' }))
    }
  }

  const handleStop = () => {
    if (status !== 'recording' && status !== 'paused' && status !== 'connecting') return
    finalizationTimingRef.current = {
      clickedAt: performance.now(),
      recorderStoppedAt: null,
      stopSentAt: null,
    }
    manualStopRef.current = true
    pauseTimerLoop()
    statusRef.current = 'finalizing'
    setStatus('finalizing')
    setServerProcessing(true)

    const sendStopAndFinalize = async () => {
      const result = await finalizeStopOverSocket({
        getSocket: () => wsRef.current,
        isSocketReady: () => wsReadyRef.current,
        awaitChunkChain: () => chunkSendChainRef.current,
        flushPendingChunks,
        waitForSocketReady,
        sendStop: (ws) => {
          const timing = finalizationTimingRef.current
          if (timing) timing.stopSentAt = performance.now()
          ws.send(JSON.stringify({ type: 'stop' }))
        },
      })
      if (result === 'sent') {
        finalizationTimeoutHandlerRef.current = () => {
          const timing = finalizationTimingRef.current
          if (timing) {
            const timeoutAt = performance.now()
            console.warn('[transcription] finalization watchdog timing (ms)', {
              clickToRecorderStop: timing.recorderStoppedAt === null
                ? null
                : Math.round(timing.recorderStoppedAt - timing.clickedAt),
              clickToStopSent: timing.stopSentAt === null
                ? null
                : Math.round(timing.stopSentAt - timing.clickedAt),
              stopSentToTimeout: timing.stopSentAt === null
                ? null
                : Math.round(timeoutAt - timing.stopSentAt),
              clickToTimeout: Math.round(timeoutAt - timing.clickedAt),
            })
            finalizationTimingRef.current = null
          }
          setServerProcessing(false)
          const mergedText = [confirmedTextRef.current.trim(), interimTextRef.current.trim()]
            .filter(Boolean)
            .join(' ')
            .trim()
          setConfirmedText(mergedText)
          setInterimText('')
          if (mergedText) {
            setErrorMessage(
              'Transcription is taking too long to finalize on the server. Captured text so far has been preserved below.'
            )
            setStatus('completed')
          } else {
            setErrorMessage(
              'Transcription is taking too long to respond on the server. Please try again shortly.'
            )
            setStatus('error')
          }
          showToast('Transcription finalization timed out.', 'error')
          closeWebSocket()
        }
        refreshFinalizationWatchdog()
      } else {
        setServerProcessing(false)
        const mergedText = [confirmedTextRef.current.trim(), interimTextRef.current.trim()]
          .filter(Boolean)
          .join(' ')
          .trim()
        setConfirmedText(mergedText)
        setInterimText('')
        if (mergedText) {
          setStatus('completed')
        } else {
          setErrorMessage(
            'WebSocket disconnected before transcription could be finalized. Please try again.'
          )
          setStatus('error')
        }
      }
    }

    const recorder = mediaRecorderRef.current
    if (recorder && recorder.state !== 'inactive') {
      const originalOnStop = recorder.onstop
      recorder.onstop = async (evt) => {
        if (originalOnStop) originalOnStop.call(recorder, evt)
        const timing = finalizationTimingRef.current
        if (timing) timing.recorderStoppedAt = performance.now()
        stopMediaHardware()
        await sendStopAndFinalize()
      }
      recorder.stop()
    } else {
      const timing = finalizationTimingRef.current
      if (timing) timing.recorderStoppedAt = performance.now()
      stopMediaHardware()
      void sendStopAndFinalize()
    }
  }

  const handleReset = () => {
    manualStopRef.current = true
    clearTimers()
    stopMediaHardware()
    closeWebSocket()
    setStatus('idle')
    setConfirmedText('')
    setInterimText('')
    setDetectedLanguage(languageHint)
    setDetectedLanguages([])
    setLanguageConfidence(0)
    setElapsedSeconds(0)
    accumulatedMsRef.current = 0
    activeSegmentStartMsRef.current = null
    setSavedRecordId(null)
    setErrorMessage(null)
    setPermissionDenied(false)
    setServerProcessing(false)
    setTitle(formatDefaultTitle())
    clientRequestIdRef.current = crypto.randomUUID()
  }

  const handleCopy = async () => {
    if (!combinedTranscript) return
    try {
      await navigator.clipboard.writeText(combinedTranscript)
      setCopied(true)
      showToast('Transcript copied to clipboard.', 'success')
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      showToast('Unable to copy to clipboard.', 'error')
    }
  }

  const handleSave = async () => {
    if (isSaving || savedRecordId) return
    const cleanTranscript = combinedTranscript.trim()
    if (!cleanTranscript) {
      showToast('Cannot save an empty transcript. Speak into the microphone first.', 'error')
      return
    }
    const cleanTitle = title.trim() || formatDefaultTitle()

    const resolvedSaveLanguage =
      detectedLanguage && detectedLanguage !== 'auto'
        ? detectedLanguage
        : languageHint !== 'auto'
          ? languageHint
          : 'unknown'

    setIsSaving(true)
    try {
      const created = await transcriptionsApi.create({
        title: cleanTitle,
        transcript: cleanTranscript,
        language: resolvedSaveLanguage,
        duration: Number(elapsedSeconds.toFixed(2)),
        client_request_id: clientRequestIdRef.current,
      })
      setSavedRecordId(created.id)
      showToast('Transcription saved to PostgreSQL.', 'success')
    } catch (err) {
      if (err instanceof ApiError) {
        showToast(err.detail, 'error')
      } else {
        showToast('Failed to save transcription.', 'error')
      }
    } finally {
      setIsSaving(false)
    }
  }

  const isLiveSession = status === 'recording' || status === 'paused' || status === 'connecting'
  const canSave =
    Boolean(combinedTranscript) &&
    (status === 'completed' || status === 'paused' || status === 'error') &&
    !savedRecordId

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">
            Live Transcription Studio
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Stream microphone audio to Faster-Whisper for near-real-time Hindi, English &amp;
            Hinglish transcription.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* WebSocket connection status */}
          <div
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
              socketStatus === 'connected'
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-900/60 dark:bg-emerald-950/50 dark:text-emerald-300'
                : socketStatus === 'reconnecting' || socketStatus === 'connecting'
                  ? 'border-amber-200 bg-amber-50 text-amber-700 dark:border-amber-900/60 dark:bg-amber-950/50 dark:text-amber-300'
                  : 'border-slate-200 bg-white text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400'
            }`}
          >
            {socketStatus === 'connected' ? (
              <Wifi className="h-3.5 w-3.5" />
            ) : (
              <WifiOff className="h-3.5 w-3.5" />
            )}
            <span>
              {socketStatus === 'connected'
                ? 'WS Connected'
                : socketStatus === 'reconnecting'
                  ? `Reconnecting (${reconnectAttempt}/5)`
                  : socketStatus === 'connecting'
                    ? 'Connecting...'
                    : 'Ready'}
            </span>
          </div>

          <LanguageBadge language={detectedLanguage} />
        </div>
      </div>

      {/* Error / Permission Banner */}
      {errorMessage && (
        <div className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600 dark:text-rose-400" />
          <div className="flex-1">
            <p className="font-medium">
              {permissionDenied ? 'Microphone Permission Required' : 'Session Notice'}
            </p>
            <p className="mt-0.5 leading-relaxed opacity-90">{errorMessage}</p>
          </div>
        </div>
      )}

      {/* Main Studio Card */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6 dark:border-slate-800 dark:bg-slate-900">
        {/* Controls Row */}
        <div className="flex flex-col gap-4 border-b border-slate-100 pb-5 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800">
          <div className="flex flex-wrap items-center gap-2.5">
            {(status === 'idle' || status === 'completed' || status === 'error') && (
              <button
                type="button"
                onClick={handleStart}
                className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-brand-700"
              >
                <Mic className="h-4 w-4" />
                {status === 'completed' ? 'Start New Recording' : 'Start Recording'}
              </button>
            )}

            {status === 'connecting' && (
              <button
                type="button"
                disabled
                className="inline-flex items-center gap-2 rounded-xl bg-brand-600/80 px-4 py-2.5 text-sm font-semibold text-white"
              >
                <Loader2 className="h-4 w-4 animate-spin" />
                Connecting...
              </button>
            )}

            {status === 'recording' && (
              <button
                type="button"
                onClick={handlePause}
                className="inline-flex items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 px-4 py-2.5 text-sm font-semibold text-amber-800 transition hover:bg-amber-100 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-300"
              >
                <Pause className="h-4 w-4" />
                Pause
              </button>
            )}

            {status === 'paused' && (
              <button
                type="button"
                onClick={handleResume}
                className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-emerald-700"
              >
                <Play className="h-4 w-4" />
                Resume
              </button>
            )}

            {isLiveSession && (
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-rose-700"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop
              </button>
            )}

            {status === 'finalizing' && (
              <button
                type="button"
                disabled
                className="inline-flex items-center gap-2 rounded-xl bg-slate-700 px-4 py-2.5 text-sm font-semibold text-white"
              >
                <Loader2 className="h-4 w-4 animate-spin" />
                Finalizing Audio...
              </button>
            )}

            {(status === 'completed' || status === 'error') && (
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              >
                <RotateCcw className="h-4 w-4" />
                Clear
              </button>
            )}
          </div>

          {/* Language Hint + Timer */}
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2">
              <Languages className="h-4 w-4 text-slate-400" />
              <select
                aria-label="Speech language mode"
                disabled={isLiveSession || status === 'finalizing'}
                value={languageHint}
                onChange={(e) => {
                  const nextHint = e.target.value as 'auto' | 'hi-en' | 'hi' | 'en'
                  setLanguageHint(nextHint)
                  if (!isLiveSession && status !== 'finalizing') {
                    setDetectedLanguage(nextHint)
                    setDetectedLanguages([])
                    setLanguageConfidence(0)
                  }
                }}
                className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 outline-none focus:border-brand-500 disabled:opacity-60 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <option value="auto">Auto-Detect (All Languages)</option>
                <option value="hi-en">Hinglish (Hindi + English)</option>
                <option value="hi">Hindi Hint (hi)</option>
                <option value="en">English Hint (en)</option>
              </select>
            </div>

            <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 font-mono text-sm font-semibold text-slate-900 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-100">
              <span
                className={`h-2 w-2 rounded-full ${
                  status === 'recording'
                    ? 'animate-pulse bg-rose-500'
                    : status === 'paused'
                      ? 'bg-amber-500'
                      : 'bg-slate-400'
                }`}
              />
              <span>{formatDuration(elapsedSeconds)}</span>
            </div>
          </div>
        </div>

        {/* Waveform Visualizer */}
        <div className="mt-5">
          <AudioWaveform
            analyser={analyserNode}
            isActive={status === 'recording' || status === 'connecting'}
            isPaused={status === 'paused'}
          />
        </div>

        {/* Live Transcript Display */}
        <div className="mt-5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Live Transcript</span>
              {serverProcessing && (
                <span className="inline-flex items-center gap-1 rounded-md bg-brand-50 px-2 py-0.5 text-brand-700 dark:bg-brand-950/60 dark:text-brand-300">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  Transcribing chunk...
                </span>
              )}
              {detectedLanguages.length > 0 && (
                <span className="text-slate-400 dark:text-slate-500">
                  · Detected: {detectedLanguages.join(' + ')}
                  {languageConfidence > 0 ? ` (${Math.round(languageConfidence * 100)}%)` : ''}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-400 dark:text-slate-500">
                {countWords(combinedTranscript)} words
              </span>
              <button
                type="button"
                onClick={handleCopy}
                disabled={!combinedTranscript}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              >
                {copied ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-600" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy
                  </>
                )}
              </button>
            </div>
          </div>

          <div
            ref={transcriptScrollRef}
            className="custom-scrollbar min-h-[240px] max-h-[380px] overflow-y-auto rounded-2xl border border-slate-200 bg-slate-50/70 p-5 text-base leading-relaxed dark:border-slate-800 dark:bg-slate-950/60"
          >
            {combinedTranscript ? (
              <p className="whitespace-pre-wrap text-slate-900 dark:text-slate-100">
                <span>{confirmedText}</span>
                {confirmedText && interimText ? ' ' : ''}
                {interimText && (
                  <span className="text-slate-500 italic dark:text-slate-400">{interimText}</span>
                )}
              </p>
            ) : (
              <div className="flex h-44 flex-col items-center justify-center text-center text-sm text-slate-400 dark:text-slate-500">
                <Mic className="mb-2 h-6 w-6 opacity-60" />
                <p>
                  {status === 'recording'
                    ? 'Listening to your microphone... Speak naturally in English, Hindi, or mixed Hinglish.'
                    : status === 'completed'
                      ? 'No speech was captured during this recording.'
                      : status === 'error'
                        ? 'Finalization failed before speech could be finalized.'
                        : 'Click "Start Recording" and begin speaking. Near-real-time transcript updates will appear here.'}
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Save Bar */}
        <div className="mt-5 flex flex-col gap-3 border-t border-slate-100 pt-5 sm:flex-row sm:items-end sm:justify-between dark:border-slate-800">
          <div className="flex-1">
            <label
              htmlFor="session-title"
              className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400"
            >
              Transcription Title
            </label>
            <input
              id="session-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              disabled={Boolean(savedRecordId)}
              placeholder="Enter a descriptive title..."
              className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-sm text-slate-900 outline-none focus:border-brand-500 disabled:opacity-60 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
            />
          </div>

          <div className="flex items-center gap-3">
            {savedRecordId ? (
              <div className="flex items-center gap-3">
                <span className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-sm font-medium text-emerald-700 dark:border-emerald-900/60 dark:bg-emerald-950/50 dark:text-emerald-300">
                  <CheckCircle2 className="h-4 w-4" />
                  Saved
                </span>
                <Link
                  to={`/transcriptions/${savedRecordId}`}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2 text-sm font-medium text-white transition hover:bg-slate-800 dark:bg-slate-100 dark:text-slate-900 dark:hover:bg-white"
                >
                  Open Details
                  <ExternalLink className="h-3.5 w-3.5" />
                </Link>
              </div>
            ) : (
              <button
                type="button"
                onClick={handleSave}
                disabled={!canSave || isSaving}
                className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isSaving ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Save className="h-4 w-4" />
                )}
                {isSaving
                  ? 'Saving...'
                  : status === 'error'
                    ? 'Save Partial Transcript'
                    : 'Save Transcription'}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
