import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  Copy,
  Eye,
  FileText,
  Mic,
  Pencil,
  Search,
  Trash2,
} from 'lucide-react'
import { ApiError, transcriptionsApi } from '../api/client'
import { TranscriptionEditorModal } from '../components/transcription/TranscriptionEditorModal'
import {
  ConfirmModal,
  EmptyState,
  LanguageBadge,
  Skeleton,
} from '../components/ui/Primitives'
import { useToast } from '../context/ToastContext'
import type { Transcription, TranscriptionListResponse } from '../types'
import {
  countWords,
  formatDateTime,
  formatHumanDuration,
  getLanguageLabel,
} from '../utils/format'

export function HistoryPage() {
  const { showToast } = useToast()

  const [searchInput, setSearchInput] = useState('')
  const [debouncedSearch, setDebouncedSearch] = useState('')
  const [languageFilter, setLanguageFilter] = useState('all')
  const [sortOption, setSortOption] = useState('created_at:desc')
  const [page, setPage] = useState(1)
  const pageSize = 8

  const [data, setData] = useState<TranscriptionListResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [editTarget, setEditTarget] = useState<Transcription | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<Transcription | null>(null)
  const [isDeleting, setIsDeleting] = useState(false)

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedSearch(searchInput)
      setPage(1)
    }, 300)
    return () => window.clearTimeout(timer)
  }, [searchInput])

  const loadTranscriptions = useCallback(async () => {
    setLoading(true)
    setError(null)
    const [sortBy, sortOrder] = sortOption.split(':') as [
      'created_at' | 'updated_at' | 'duration' | 'title',
      'asc' | 'desc',
    ]

    try {
      const response = await transcriptionsApi.list({
        search: debouncedSearch,
        language: languageFilter,
        sort_by: sortBy,
        sort_order: sortOrder,
        page,
        page_size: pageSize,
      })
      setData(response)
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : 'Failed to load transcription history.')
    } finally {
      setLoading(false)
    }
  }, [debouncedSearch, languageFilter, sortOption, page])

  useEffect(() => {
    void loadTranscriptions()
  }, [loadTranscriptions])

  const handleCopy = async (item: Transcription) => {
    try {
      await navigator.clipboard.writeText(item.transcript)
      showToast('Transcript copied to clipboard.', 'success')
    } catch {
      showToast('Failed to copy text.', 'error')
    }
  }

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return
    setIsDeleting(true)
    try {
      await transcriptionsApi.remove(deleteTarget.id)
      showToast('Transcription deleted.', 'success')
      setDeleteTarget(null)
      await loadTranscriptions()
    } catch (err) {
      showToast(err instanceof ApiError ? err.detail : 'Failed to delete transcription.', 'error')
    } finally {
      setIsDeleting(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">
            Transcription History
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Search, filter by detected language, review, and manage your saved sessions.
          </p>
        </div>

        <Link
          to="/transcribe"
          className="inline-flex items-center justify-center gap-2 rounded-xl bg-brand-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-brand-700"
        >
          <Mic className="h-4 w-4" />
          New Recording
        </Link>
      </div>

      {/* Filters Toolbar */}
      <div className="flex flex-col gap-3 rounded-2xl border border-slate-200 bg-white p-4 sm:flex-row sm:items-center dark:border-slate-800 dark:bg-slate-900">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            placeholder="Search by title or transcript words..."
            className="w-full rounded-xl border border-slate-200 bg-slate-50 py-2 pl-10 pr-3.5 text-sm text-slate-900 outline-none focus:border-brand-500 focus:bg-white dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            aria-label="Filter by language"
            value={languageFilter}
            onChange={(e) => {
              setLanguageFilter(e.target.value)
              setPage(1)
            }}
            className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-700 outline-none focus:border-brand-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
          >
            <option value="all">All Languages</option>
            {data?.available_languages.map((lang) => (
              <option key={lang} value={lang}>
                {getLanguageLabel(lang)}
              </option>
            ))}
          </select>

          <select
            aria-label="Sort transcriptions"
            value={sortOption}
            onChange={(e) => {
              setSortOption(e.target.value)
              setPage(1)
            }}
            className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-700 outline-none focus:border-brand-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
          >
            <option value="created_at:desc">Newest First</option>
            <option value="created_at:asc">Oldest First</option>
            <option value="updated_at:desc">Recently Updated</option>
            <option value="duration:desc">Longest Duration</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="flex items-center justify-between gap-4 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={loadTranscriptions}
            className="rounded-lg bg-white px-3 py-1 text-xs font-semibold text-rose-700 dark:bg-slate-900 dark:text-rose-300"
          >
            Retry
          </button>
        </div>
      )}

      {/* Results List */}
      {loading ? (
        <div className="space-y-3">
          {Array.from({ length: 4 }).map((_, idx) => (
            <Skeleton key={idx} className="h-24 w-full rounded-2xl" />
          ))}
        </div>
      ) : data && data.items.length > 0 ? (
        <div className="space-y-3">
          {data.items.map((item) => (
            <div
              key={item.id}
              className="rounded-2xl border border-slate-200 bg-white p-5 transition hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-slate-700"
            >
              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <Link
                      to={`/transcriptions/${item.id}`}
                      className="text-base font-semibold text-slate-900 hover:text-brand-600 dark:text-white dark:hover:text-brand-400"
                    >
                      {item.title}
                    </Link>
                    <LanguageBadge language={item.language} />
                  </div>

                  <p className="mt-2 line-clamp-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                    {item.transcript}
                  </p>

                  <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-slate-400 dark:text-slate-500">
                    <span>{formatDateTime(item.created_at)}</span>
                    <span className="font-mono">{formatHumanDuration(item.duration)}</span>
                    <span>{countWords(item.transcript)} words</span>
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-1.5">
                  <Link
                    to={`/transcriptions/${item.id}`}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    View
                  </Link>
                  <button
                    type="button"
                    onClick={() => setEditTarget(item)}
                    className="rounded-xl border border-slate-200 p-2 text-slate-600 transition hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    title="Edit transcription"
                    aria-label={`Edit ${item.title}`}
                  >
                    <Pencil className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleCopy(item)}
                    className="rounded-xl border border-slate-200 p-2 text-slate-600 transition hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    title="Copy transcript"
                    aria-label={`Copy transcript ${item.title}`}
                  >
                    <Copy className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setDeleteTarget(item)}
                    className="rounded-xl border border-slate-200 p-2 text-rose-600 transition hover:bg-rose-50 dark:border-slate-700 dark:text-rose-400 dark:hover:bg-rose-950/40"
                    title="Delete transcription"
                    aria-label={`Delete ${item.title}`}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </div>
          ))}

          {/* Pagination */}
          <div className="flex flex-col items-center justify-between gap-3 pt-2 sm:flex-row">
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Showing page {data.page} of {data.total_pages} ({data.total} total)
            </p>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={data.page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
              >
                <ChevronLeft className="h-4 w-4" />
                Previous
              </button>
              <button
                type="button"
                disabled={data.page >= data.total_pages}
                onClick={() => setPage((p) => p + 1)}
                className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
              >
                Next
                <ChevronRight className="h-4 w-4" />
              </button>
            </div>
          </div>
        </div>
      ) : (
        <EmptyState
          icon={<FileText className="h-6 w-6" />}
          title={
            debouncedSearch || languageFilter !== 'all'
              ? 'No matching transcriptions'
              : 'Your history is empty'
          }
          description={
            debouncedSearch || languageFilter !== 'all'
              ? 'Try clearing your search terms or switching the language filter.'
              : 'Record and save your first live transcription to build your searchable archive.'
          }
          action={
            debouncedSearch || languageFilter !== 'all' ? (
              <button
                type="button"
                onClick={() => {
                  setSearchInput('')
                  setDebouncedSearch('')
                  setLanguageFilter('all')
                }}
                className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                Reset Filters
              </button>
            ) : (
              <Link
                to="/transcribe"
                className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700"
              >
                <Mic className="h-4 w-4" />
                Go to Live Studio
              </Link>
            )
          }
        />
      )}

      <TranscriptionEditorModal
        open={Boolean(editTarget)}
        mode="edit"
        initialItem={editTarget}
        onClose={() => setEditTarget(null)}
        onSaved={loadTranscriptions}
      />

      <ConfirmModal
        open={Boolean(deleteTarget)}
        title="Delete Transcription"
        description={`Are you sure you want to permanently delete "${deleteTarget?.title}"? This action cannot be undone.`}
        confirmLabel="Delete"
        danger
        isBusy={isDeleting}
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  )
}
