import { useEffect, useState } from 'react'
import { Loader2, X } from 'lucide-react'
import { ApiError, transcriptionsApi } from '../../api/client'
import { useToast } from '../../context/ToastContext'
import type { Transcription } from '../../types'

interface TranscriptionEditorModalProps {
  open: boolean
  mode: 'create' | 'edit'
  initialItem?: Transcription | null
  onClose: () => void
  onSaved: (saved: Transcription) => Promise<void> | void
}

export function TranscriptionEditorModal({
  open,
  mode,
  initialItem,
  onClose,
  onSaved,
}: TranscriptionEditorModalProps) {
  const { showToast } = useToast()
  const [title, setTitle] = useState('')
  const [transcript, setTranscript] = useState('')
  const [language, setLanguage] = useState('hi-en')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!open) return
    setError(null)
    if (mode === 'edit' && initialItem) {
      setTitle(initialItem.title)
      setTranscript(initialItem.transcript)
      setLanguage(initialItem.language || 'auto')
    } else {
      setTitle('')
      setTranscript('')
      setLanguage('hi-en')
    }
  }, [open, mode, initialItem])

  if (!open) return null

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    const cleanTitle = title.trim()
    const cleanTranscript = transcript.trim()
    if (!cleanTitle || !cleanTranscript) {
      setError('Both title and transcript text are required.')
      return
    }
    setSaving(true)
    setError(null)
    try {
      const saved =
        mode === 'edit' && initialItem
          ? await transcriptionsApi.update(initialItem.id, {
              title: cleanTitle,
              transcript: cleanTranscript,
              language,
            })
          : await transcriptionsApi.create({
              title: cleanTitle,
              transcript: cleanTranscript,
              language,
              duration: 0,
              client_request_id: crypto.randomUUID(),
            })
      showToast(
        mode === 'edit' ? 'Transcription updated in database.' : 'Transcription saved to database.',
        'success'
      )
      await onSaved(saved)
      onClose()
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : 'Failed to save transcription.')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-xs">
      <div className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white p-6 shadow-xl dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-base font-semibold text-slate-900 dark:text-white">
            {mode === 'edit' ? 'Edit Transcription' : 'Save New Transcription'}
          </h3>
          <button
            type="button"
            onClick={onClose}
            disabled={saving}
            aria-label="Close modal"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-600 dark:hover:bg-slate-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300">
              {error}
            </div>
          )}

          <div>
            <label
              htmlFor="modal-transcript-title"
              className="mb-1 block text-xs font-medium text-slate-600 dark:text-slate-400"
            >
              Title
            </label>
            <input
              id="modal-transcript-title"
              type="text"
              required
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g., Team Standup — Hinglish"
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm text-slate-900 outline-none focus:border-brand-500 focus:bg-white dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
            />
          </div>

          <div>
            <label
              htmlFor="modal-transcript-lang"
              className="mb-1 block text-xs font-medium text-slate-600 dark:text-slate-400"
            >
              Language Tag
            </label>
            <select
              id="modal-transcript-lang"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm text-slate-900 outline-none focus:border-brand-500 focus:bg-white dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
            >
              <option value="hi-en">Hinglish (Hindi + English)</option>
              <option value="hi">Hindi</option>
              <option value="en">English</option>
              <option value="auto">Auto-Detect</option>
            </select>
          </div>

          <div>
            <label
              htmlFor="modal-transcript-text"
              className="mb-1 block text-xs font-medium text-slate-600 dark:text-slate-400"
            >
              Transcript
            </label>
            <textarea
              id="modal-transcript-text"
              rows={5}
              required
              value={transcript}
              onChange={(e) => setTranscript(e.target.value)}
              placeholder="Enter Hindi, English, or mixed Hinglish transcript..."
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm leading-relaxed text-slate-900 outline-none focus:border-brand-500 focus:bg-white dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
            />
          </div>

          <div className="flex items-center justify-end gap-2.5 pt-2">
            <button
              type="button"
              onClick={onClose}
              disabled={saving}
              className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-brand-700 disabled:opacity-60"
            >
              {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              {mode === 'edit' ? 'Save Changes' : 'Create Entry'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
