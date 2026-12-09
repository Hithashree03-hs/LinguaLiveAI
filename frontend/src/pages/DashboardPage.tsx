import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertCircle,
  ArrowRight,
  Clock,
  FileText,
  Languages,
  Mic,
  TrendingUp,
} from 'lucide-react'
import { ApiError, transcriptionsApi } from '../api/client'
import { EmptyState, LanguageBadge, Skeleton } from '../components/ui/Primitives'
import { useAuth } from '../context/AuthContext'
import type { TranscriptionStatsResponse } from '../types'
import {
  formatHumanDuration,
  formatRelativeDate,
  getLanguageLabel,
} from '../utils/format'

export function DashboardPage() {
  const { user } = useAuth()
  const [stats, setStats] = useState<TranscriptionStatsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const fetchStats = async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await transcriptionsApi.stats()
      setStats(data)
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : 'Failed to load dashboard metrics.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void fetchStats()
  }, [])

  const maxDailyCount = stats
    ? Math.max(1, ...stats.daily_activity.map((d) => d.count))
    : 1

  const topLanguage = stats?.languages_breakdown[0]?.language || 'None yet'

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">
            Welcome back, {user?.name?.split(' ')[0]}
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Overview of your multilingual speech recordings and recent transcription activity.
          </p>
        </div>

        <Link
          to="/transcribe"
          className="inline-flex items-center justify-center gap-2 rounded-xl bg-brand-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-brand-700"
        >
          <Mic className="h-4 w-4" />
          New Live Transcription
        </Link>
      </div>

      {error && (
        <div className="flex items-center justify-between gap-4 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300">
          <div className="flex items-center gap-2.5">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={fetchStats}
            className="rounded-lg bg-white px-3 py-1.5 text-xs font-semibold text-rose-700 shadow-xs dark:bg-slate-900 dark:text-rose-300"
          >
            Retry
          </button>
        </div>
      )}

      {/* KPI Grid */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {loading ? (
          Array.from({ length: 4 }).map((_, i) => (
            <div
              key={i}
              className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900"
            >
              <Skeleton className="h-4 w-24" />
              <Skeleton className="mt-3 h-8 w-16" />
            </div>
          ))
        ) : (
          <>
            <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
                <span className="text-xs font-medium uppercase tracking-wide">
                  Total Transcriptions
                </span>
                <FileText className="h-4 w-4 text-brand-600 dark:text-brand-400" />
              </div>
              <p className="mt-3 text-2xl font-semibold text-slate-900 dark:text-white">
                {stats?.total_transcriptions ?? 0}
              </p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                {stats?.total_words ?? 0} words captured
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
                <span className="text-xs font-medium uppercase tracking-wide">
                  Audio Duration
                </span>
                <Clock className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
              </div>
              <p className="mt-3 text-2xl font-semibold text-slate-900 dark:text-white">
                {formatHumanDuration(stats?.total_duration_seconds ?? 0)}
              </p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Total transcribed audio
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
                <span className="text-xs font-medium uppercase tracking-wide">
                  Last 7 Days
                </span>
                <TrendingUp className="h-4 w-4 text-amber-600 dark:text-amber-400" />
              </div>
              <p className="mt-3 text-2xl font-semibold text-slate-900 dark:text-white">
                {stats?.transcriptions_last_7_days ?? 0}
              </p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Recent weekly sessions
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
                <span className="text-xs font-medium uppercase tracking-wide">
                  Primary Language
                </span>
                <Languages className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
              </div>
              <p className="mt-3 truncate text-2xl font-semibold text-slate-900 dark:text-white">
                {topLanguage === 'None yet' ? '—' : getLanguageLabel(topLanguage)}
              </p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                {stats?.languages_breakdown.length ?? 0} language tags active
              </p>
            </div>
          </>
        )}
      </div>

      {/* Activity & Language Breakdown */}
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 lg:col-span-2 dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-5 flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-white">
                7-Day Transcription Activity
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Saved sessions per day across the past week
              </p>
            </div>
          </div>

          {loading ? (
            <Skeleton className="h-40 w-full" />
          ) : (
            <div className="grid h-44 grid-cols-7 items-end gap-3 pt-4">
              {stats?.daily_activity.map((point) => {
                const heightPct =
                  point.count > 0 ? Math.max(16, (point.count / maxDailyCount) * 100) : 6
                const dayLabel = new Intl.DateTimeFormat(undefined, {
                  weekday: 'short',
                }).format(new Date(`${point.date}T00:00:00Z`))

                return (
                  <div key={point.date} className="flex h-full flex-col items-center justify-end gap-2">
                    <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      {point.count > 0 ? point.count : ''}
                    </span>
                    <div className="flex w-full flex-1 items-end justify-center">
                      <div
                        title={`${point.date}: ${point.count} transcriptions (${formatHumanDuration(
                          point.duration_seconds
                        )})`}
                        style={{ height: `${heightPct}%` }}
                        className={`w-full max-w-[36px] rounded-t-lg transition-all ${
                          point.count > 0
                            ? 'bg-brand-600 dark:bg-brand-500'
                            : 'bg-slate-100 dark:bg-slate-800'
                        }`}
                      />
                    </div>
                    <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                      {dayLabel}
                    </span>
                  </div>
                )
              })}
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-base font-semibold text-slate-900 dark:text-white">
            Language Distribution
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Detected languages across saved recordings
          </p>

          {loading ? (
            <div className="mt-5 space-y-3">
              <Skeleton className="h-6 w-full" />
              <Skeleton className="h-6 w-4/5" />
            </div>
          ) : stats && stats.languages_breakdown.length > 0 ? (
            <div className="mt-5 space-y-3.5">
              {stats.languages_breakdown.map((item) => {
                const pct = Math.round((item.count / stats.total_transcriptions) * 100)
                return (
                  <div key={item.language}>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700 dark:text-slate-200">
                        {getLanguageLabel(item.language)}
                      </span>
                      <span className="font-mono text-slate-500 dark:text-slate-400">
                        {item.count} ({pct}%)
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                      <div
                        style={{ width: `${pct}%` }}
                        className="h-full rounded-full bg-brand-600 dark:bg-brand-500"
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          ) : (
            <p className="mt-8 text-sm text-slate-400 dark:text-slate-500">
              No saved recordings yet.
            </p>
          )}
        </div>
      </div>

      {/* Recent Recordings */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900 dark:text-white">
            Recent Recordings
          </h2>
          <Link
            to="/history"
            className="inline-flex items-center gap-1 text-xs font-medium text-brand-600 hover:text-brand-700 dark:text-brand-400"
          >
            View all history
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        {loading ? (
          <div className="space-y-3">
            {Array.from({ length: 3 }).map((_, idx) => (
              <Skeleton key={idx} className="h-16 w-full" />
            ))}
          </div>
        ) : stats && stats.recent_transcriptions.length > 0 ? (
          <div className="divide-y divide-slate-100 dark:divide-slate-800">
            {stats.recent_transcriptions.map((item) => (
              <Link
                key={item.id}
                to={`/transcriptions/${item.id}`}
                className="flex flex-col gap-2 py-3.5 transition hover:bg-slate-50/80 sm:flex-row sm:items-center sm:justify-between sm:rounded-xl sm:px-3 dark:hover:bg-slate-800/40"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="truncate text-sm font-medium text-slate-900 dark:text-slate-100">
                      {item.title}
                    </p>
                    <LanguageBadge language={item.language} />
                  </div>
                  <p className="mt-1 truncate text-xs text-slate-500 dark:text-slate-400">
                    {item.transcript}
                  </p>
                </div>

                <div className="flex shrink-0 items-center gap-4 text-xs text-slate-500 dark:text-slate-400">
                  <span className="font-mono">{formatHumanDuration(item.duration)}</span>
                  <span>{formatRelativeDate(item.created_at)}</span>
                </div>
              </Link>
            ))}
          </div>
        ) : (
          <EmptyState
            icon={<Mic className="h-6 w-6" />}
            title="No transcriptions yet"
            description="Record your first English, Hindi, or mixed Hinglish speech session to see your history here."
            action={
              <Link
                to="/transcribe"
                className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700"
              >
                <Mic className="h-4 w-4" />
                Start Recording
              </Link>
            }
          />
        )}
      </div>
    </div>
  )
}
