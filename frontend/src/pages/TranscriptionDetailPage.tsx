import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  AlertCircle,
  ArrowLeft,
  Check,
  Clock,
  Copy,
  Edit3,
  Loader2,
  Save,
  Trash2,
  X,
} from 'lucide-react'
import { ApiError, transcriptionsApi } from '../api/client'
import { ConfirmModal, LanguageBadge, Skeleton } from '../components/ui/Primitives'
import { useToast } from '../context/ToastContext'
import type { Transcription } from '../types'
import { countWords, formatDateTime, formatHumanDuration, getLanguageLabel } from '../utils/format'

export function TranscriptionDetailPage() {
  const { id } = useParams<{ id: string }>()
  const navigate = useNavigate()
  const { showToast } = useToast()

  const [record, setRecord] = useState<Transcription | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [isEditing, setIsEditing] = useState(false)
  const [editTitle, setEditTitle] = useState('')
  const [editTranscript, setEditTranscript] = useState('')
  const [editLanguage, setEditLanguage] = useState('en')
  const [savingEdit, setSavingEdit] = useState(false)

  const [copied, setCopied] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [isDeleting, setIsDeleting] = useState(false)

  useEffect(() => {
    if (!id) return
    let active = true
    setLoading(true)
    setError(null)

    transcriptionsApi
      .getById(id)
      .then((res) => {
        if (!active) return
        setRecord(res)
        setEditTitle(res.title)
        setEditTranscript(res.transcript)
        setEditLanguage(res.language)
      })
      .catch((err) => {
        if (!active) return
        setError(err instanceof ApiError ? err.detail : 'Unable to load transcription.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [id])

  const handleCopy = async () => {
    if (!record) return
    try {
      await navigator.clipboard.writeText(record.transcript)
      setCopied(true)
      showToast('Transcript copied to clipboard.', 'success')
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      showToast('Failed to copy transcript.', 'error')
    }
  }

  const handleSaveEdit = async () => {
    if (!record) return
    const cleanTitle = editTitle.trim()
    const cleanTranscript = editTranscript.trim()
    if (!cleanTitle || !cleanTranscript) {
      showToast('Title and transcript cannot be empty.', 'error')
      return
    }

    setSavingEdit(true)
    try {
      const updated = await transcriptionsApi.update(record.id, {
        title: cleanTitle,
        transcript: cleanTranscript,
        language: editLanguage.trim() || record.language,
      })
      setRecord(updated)
      setIsEditing(false)
      showToast('Transcription updated.', 'success')
    } catch (err) {
      showToast(err instanceof ApiError ? err.detail : 'Update failed.', 'error')
    } finally {
      setSavingEdit(false)
    }
  }

  const handleDelete = async () => {
    if (!record) return
    setIsDeleting(true)
    try {
      await transcriptionsApi.remove(record.id)
      showToast('Transcription deleted.', 'success')
      navigate('/history', { replace: true })
    } catch (err) {
      showToast(err instanceof ApiError ? err.detail : 'Failed to delete.', 'error')
      setIsDeleting(false)
    }
  }

  if (loading) {
    return (
      <div className="space-y-5">
        <Skeleton className="h-8 w-40" />
        <Skeleton className="h-72 w-full rounded-2xl" />
      </div>
    )
  }

  if (error || !record) {
    return (
      <div className="space-y-4">
        <Link
          to="/history"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to History
        </Link>
        <div className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-700 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" />
          <div>
            <p className="font-semibold">Transcription Unavailable</p>
            <p className="mt-1">{error || 'This transcription could not be found.'}</p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          to="/history"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to History
        </Link>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-600" />
                Copied
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                Copy Text
              </>
            )}
          </button>

          {!isEditing && (
            <button
              type="button"
              onClick={() => setIsEditing(true)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Edit3 className="h-3.5 w-3.5" />
              Edit
            </button>
          )}

          <button
            type="button"
            onClick={() => setDeleteOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs font-medium text-rose-700 transition hover:bg-rose-100 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Delete
          </button>
        </div>
      </div>

      {/* Main Content Card */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        {isEditing ? (
          <div className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-3">
              <div className="sm:col-span-2">
                <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                  Title
                </label>
                <input
                  type="text"
                  value={editTitle}
                  onChange={(e) => setEditTitle(e.target.value)}
                  className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-sm text-slate-900 outline-none focus:border-brand-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                  Language Tag
                </label>
                <select
                  value={editLanguage}
                  onChange={(e) => setEditLanguage(e.target.value)}
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 outline-none focus:border-brand-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                >
                  <option value="hi-en">Hindi-English (hi-en)</option>
                  <option value="en">English (en)</option>
                  <option value="hi">Hindi (hi)</option>
                  <option value="mixed">Mixed (mixed)</option>
                  {!['hi-en', 'en', 'hi', 'mixed'].includes(editLanguage) && editLanguage && (
                    <option value={editLanguage}>{getLanguageLabel(editLanguage)}</option>
                  )}
                </select>
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                Transcript Text
              </label>
              <textarea
                rows={12}
                value={editTranscript}
                onChange={(e) => setEditTranscript(e.target.value)}
                className="w-full rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm leading-relaxed text-slate-900 outline-none focus:border-brand-500 focus:bg-white dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
              />
            </div>

            <div className="flex items-center justify-end gap-2.5">
              <button
                type="button"
                disabled={savingEdit}
                onClick={() => {
                  setEditTitle(record.title)
                  setEditTranscript(record.transcript)
                  setEditLanguage(record.language)
                  setIsEditing(false)
                }}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
                Cancel
              </button>
              <button
                type="button"
                disabled={savingEdit}
                onClick={handleSaveEdit}
                className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-4 py-2 text-sm font-semibold text-white hover:bg-brand-700 disabled:opacity-60"
              >
                {savingEdit ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Save className="h-4 w-4" />
                )}
                Save Changes
              </button>
            </div>
          </div>
        ) : (
          <div>
            <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-5 dark:border-slate-800">
              <div>
                <h1 className="text-xl font-semibold text-slate-900 sm:text-2xl dark:text-white">
                  {record.title}
                </h1>
                <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
                  <LanguageBadge language={record.language} />
                  <span className="inline-flex items-center gap-1 font-mono">
                    <Clock className="h-3.5 w-3.5" />
                    {formatHumanDuration(record.duration)}
                  </span>
                  <span>{countWords(record.transcript)} words</span>
                </div>
              </div>

              <div className="text-right text-xs text-slate-400 dark:text-slate-500">
                <p>Created: {formatDateTime(record.created_at)}</p>
                <p className="mt-0.5">Updated: {formatDateTime(record.updated_at)}</p>
              </div>
            </div>

            <div className="mt-6 whitespace-pre-wrap rounded-2xl border border-slate-100 bg-slate-50/60 p-5 text-base leading-relaxed text-slate-900 dark:border-slate-800 dark:bg-slate-950/50 dark:text-slate-100">
              {record.transcript}
            </div>
          </div>
        )}
      </div>

      <ConfirmModal
        open={deleteOpen}
        title="Delete Transcription"
        description={`Are you sure you want to permanently delete "${record.title}"?`}
        confirmLabel="Delete"
        danger
        isBusy={isDeleting}
        onConfirm={handleDelete}
        onCancel={() => setDeleteOpen(false)}
      />
    </div>
  )
}
