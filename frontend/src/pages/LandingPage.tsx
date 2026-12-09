import { Link } from 'react-router-dom'
import {
  ArrowRight,
  AudioLines,
  Database,
  Globe2,
  Languages,
  Lock,
  Mic,
  Moon,
  ShieldCheck,
  Sparkles,
  Sun,
} from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { useTheme } from '../context/ThemeContext'

const FEATURES = [
  {
    icon: Mic,
    title: 'Near-Real-Time Streaming',
    description:
      'Captures browser microphone audio via MediaRecorder and streams chunks over WebSockets to a self-hosted Faster-Whisper service.',
  },
  {
    icon: Languages,
    title: 'Hindi-English Code-Switching',
    description:
      'Built for natural multilingual conversations—preserving Hindi and English words side-by-side without forced translation.',
  },
  {
    icon: Sparkles,
    title: 'Overlapping Window Stabilization',
    description:
      'Uses Silero VAD and sliding-window prefix agreement so words are not dropped or duplicated across chunk boundaries.',
  },
  {
    icon: Database,
    title: 'PostgreSQL Persistence & CRUD',
    description:
      'Save finished transcripts once, search by title or content, filter by detected language, and edit or delete anytime.',
  },
  {
    icon: Lock,
    title: 'Private User Isolation',
    description:
      'Protected by bcrypt password hashing and JWT authentication so every recording belongs strictly to its owner.',
  },
  {
    icon: ShieldCheck,
    title: 'Self-Hosted Open-Source AI',
    description:
      'Runs 100% open-source Faster-Whisper (CTranslate2) on your own server with no third-party speech API lock-in.',
  },
]

const SUPPORTED_LANGUAGES = [
  {
    badge: 'HI + EN',
    name: 'Hindi-English (Code-Switching)',
    sample: '“Hello team, आज हमारी sprint review meeting 4 PM को schedule है।”',
  },
  {
    badge: 'EN',
    name: 'English',
    sample: '“Let us finalize the database schema and deploy the WebSocket worker.”',
  },
  {
    badge: 'HI',
    name: 'Hindi (हिन्दी)',
    sample: '“आज हम रियल-टाइम स्पीच रिकग्निशन सिस्टम की टेस्टिंग कर रहे हैं।”',
  },
]

export function LandingPage() {
  const { isAuthenticated } = useAuth()
  const { resolvedTheme, toggleTheme } = useTheme()

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur-sm dark:border-slate-800/80 dark:bg-slate-950/90">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
          <Link to="/" className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-600 text-white">
              <AudioLines className="h-4 w-4" />
            </div>
            <span className="text-base font-semibold tracking-tight">LinguaLive</span>
          </Link>

          <div className="flex items-center gap-2 sm:gap-3">
            <button
              type="button"
              onClick={toggleTheme}
              className="rounded-lg p-2 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100"
              aria-label="Toggle color theme"
            >
              {resolvedTheme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            {isAuthenticated ? (
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-brand-700"
              >
                Open Dashboard
                <ArrowRight className="h-4 w-4" />
              </Link>
            ) : (
              <>
                <Link
                  to="/login"
                  className="rounded-xl px-3.5 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  Login
                </Link>
                <Link
                  to="/register"
                  className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-brand-700"
                >
                  Get Started
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </>
            )}
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="mx-auto max-w-6xl px-4 pb-16 pt-16 sm:px-6 sm:pt-24">
        <div className="mx-auto max-w-3xl text-center">
          <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-slate-200 bg-white px-3.5 py-1 text-xs font-medium text-slate-700 shadow-xs dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
            <Globe2 className="h-3.5 w-3.5 text-brand-600 dark:text-brand-400" />
            Powered by Self-Hosted Faster-Whisper &amp; FastAPI WebSockets
          </div>

          <h1 className="text-4xl font-bold tracking-tight text-slate-900 sm:text-5xl dark:text-white">
            Real-time multilingual speech-to-text built for mixed Hindi &amp; English.
          </h1>

          <p className="mt-5 text-base leading-relaxed text-slate-600 sm:text-lg dark:text-slate-400">
            Capture live microphone speech, stream audio chunks to an open-source Whisper engine,
            preserve natural code-switching without forced translation, and manage your encrypted
            transcription history in one clean workspace.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <Link
              to={isAuthenticated ? '/transcribe' : '/register'}
              className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-5 py-3 text-sm font-semibold text-white shadow-xs transition hover:bg-brand-700"
            >
              <Mic className="h-4 w-4" />
              {isAuthenticated ? 'Start Live Transcription' : 'Get Started Free'}
            </Link>
            <Link
              to={isAuthenticated ? '/dashboard' : '/login'}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-5 py-3 text-sm font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {isAuthenticated ? 'Go to Dashboard' : 'Sign In to Workspace'}
            </Link>
          </div>
        </div>
      </section>

      {/* Supported Languages */}
      <section className="border-y border-slate-200 bg-white py-16 dark:border-slate-800 dark:bg-slate-900/50">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="mb-10 max-w-2xl">
            <h2 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">
              Multilingual &amp; Code-Switching Support
            </h2>
            <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
              Automatic language detection preserves spoken Hindi, English, and Hinglish phrases
              verbatim without translating away original terms.
            </p>
          </div>

          <div className="grid gap-5 md:grid-cols-3">
            {SUPPORTED_LANGUAGES.map((item) => (
              <div
                key={item.name}
                className="rounded-2xl border border-slate-200 bg-slate-50/70 p-6 dark:border-slate-800 dark:bg-slate-900"
              >
                <span className="inline-block rounded-md bg-brand-50 px-2.5 py-1 font-mono text-xs font-semibold text-brand-700 dark:bg-brand-950/60 dark:text-brand-300">
                  {item.badge}
                </span>
                <h3 className="mt-4 text-base font-semibold text-slate-900 dark:text-white">
                  {item.name}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                  {item.sample}
                </p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Feature Grid */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-20">
        <div className="mb-10 max-w-2xl">
          <h2 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">
            Engineered for reliable production speech workflows
          </h2>
          <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
            Every component—from Web Audio waveform rendering to PostgreSQL migrations—is built for
            transparency, data isolation, and low-latency feedback.
          </p>
        </div>

        <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {FEATURES.map(({ icon: Icon, title, description }) => (
            <div
              key={title}
              className="rounded-2xl border border-slate-200 bg-white p-6 transition hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-slate-700"
            >
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-brand-50 text-brand-600 dark:bg-brand-950/60 dark:text-brand-400">
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="mt-4 text-base font-semibold text-slate-900 dark:text-white">
                {title}
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                {description}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-8 dark:border-slate-800 dark:bg-slate-950">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-4 text-xs text-slate-500 sm:flex-row sm:px-6 dark:text-slate-400">
          <p>LinguaLive — Real-Time Multilingual Speech-to-Text Workspace</p>
          <p>Built with React, TypeScript, FastAPI, PostgreSQL &amp; Faster-Whisper</p>
        </div>
      </footer>
    </div>
  )
}
