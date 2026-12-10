import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Loader2, LogOut, Monitor, Moon, Save, Sun, User } from 'lucide-react'
import { ApiError } from '../api/client'
import { useAuth } from '../context/AuthContext'
import { useTheme } from '../context/ThemeContext'
import { useToast } from '../context/ToastContext'
import type { ThemeMode } from '../types'
import { formatDateTime } from '../utils/format'

const THEME_OPTIONS: { value: ThemeMode; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { value: 'light', label: 'Light', icon: Sun },
  { value: 'dark', label: 'Dark', icon: Moon },
  { value: 'system', label: 'System', icon: Monitor },
]

export function SettingsPage() {
  const { user, updateProfile, logout } = useAuth()
  const { theme, setTheme } = useTheme()
  const { showToast } = useToast()
  const navigate = useNavigate()

  const [name, setName] = useState(user?.name || '')
  const [defaultLanguage, setDefaultLanguage] = useState(
    () => localStorage.getItem('lingualive_default_lang') || 'auto'
  )
  const [saving, setSaving] = useState(false)

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault()
    const cleanName = name.trim()
    if (cleanName.length < 2) {
      showToast('Name must be at least 2 characters.', 'error')
      return
    }
    setSaving(true)
    try {
      await updateProfile({ name: cleanName, preferred_theme: theme })
      showToast('Profile settings saved.', 'success')
    } catch (err) {
      showToast(err instanceof ApiError ? err.detail : 'Failed to update profile.', 'error')
    } finally {
      setSaving(false)
    }
  }

  const handleThemeChange = async (mode: ThemeMode) => {
    setTheme(mode)
    try {
      await updateProfile({ preferred_theme: mode })
      showToast(`Theme switched to ${mode}.`, 'success')
    } catch {
      // Local theme still applied even if offline
    }
  }

  const handleLanguageDefaultChange = (val: string) => {
    setDefaultLanguage(val)
    localStorage.setItem('lingualive_default_lang', val)
    showToast('Default speech recognition mode updated.', 'success')
  }

  const handleLogout = () => {
    logout()
    navigate('/login')
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">
          Settings
        </h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Manage your profile details, appearance theme, and default studio behavior.
        </p>
      </div>

      {/* User Profile Card */}
      <form
        onSubmit={handleSaveProfile}
        className="rounded-2xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="flex items-center gap-3 border-b border-slate-100 pb-4 dark:border-slate-800">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-brand-50 text-brand-600 dark:bg-brand-950/60 dark:text-brand-400">
            <User className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Account Profile
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Member since {user?.created_at ? formatDateTime(user.created_at) : '—'}
            </p>
          </div>
        </div>

        <div className="mt-5 grid gap-4 sm:grid-cols-2">
          <div>
            <label
              htmlFor="settings-name"
              className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400"
            >
              Display Name
            </label>
            <input
              id="settings-name"
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-sm text-slate-900 outline-none focus:border-brand-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
            />
          </div>

          <div>
            <label
              htmlFor="settings-email"
              className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400"
            >
              Email Address
            </label>
            <input
              id="settings-email"
              type="email"
              disabled
              value={user?.email || ''}
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-400"
            />
          </div>
        </div>

        <div className="mt-5 flex justify-end">
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-brand-700 disabled:opacity-60"
          >
            {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
            Save Profile
          </button>
        </div>
      </form>

      {/* Theme & Language Preferences */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-base font-semibold text-slate-900 dark:text-white">
          Appearance &amp; Studio Defaults
        </h2>
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
          Customize interface theme and initial language detection setting.
        </p>

        <div className="mt-5">
          <span className="mb-2 block text-xs font-medium text-slate-600 dark:text-slate-400">
            Color Theme
          </span>
          <div className="grid grid-cols-3 gap-3">
            {THEME_OPTIONS.map(({ value, label, icon: Icon }) => {
              const selected = theme === value
              return (
                <button
                  key={value}
                  type="button"
                  onClick={() => handleThemeChange(value)}
                  className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-sm font-medium transition ${
                    selected
                      ? 'border-brand-600 bg-brand-50 text-brand-700 dark:border-brand-500 dark:bg-brand-950/60 dark:text-brand-300'
                      : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-300 dark:hover:bg-slate-800'
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </button>
              )
            })}
          </div>
        </div>

        <div className="mt-5">
          <label
            htmlFor="default-lang-select"
            className="mb-2 block text-xs font-medium text-slate-600 dark:text-slate-400"
          >
            Default Language Mode in Live Studio
          </label>
          <select
            id="default-lang-select"
            value={defaultLanguage}
            onChange={(e) => handleLanguageDefaultChange(e.target.value)}
            className="w-full max-w-xs rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-sm text-slate-900 outline-none focus:border-brand-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          >
            <option value="auto">Auto-Detect (All Languages)</option>
            <option value="hi-en">Hinglish (Hindi + English)</option>
            <option value="hi">Hindi (hi)</option>
            <option value="en">English (en)</option>
          </select>
        </div>
      </div>

      {/* Session / Logout */}
      <div className="flex items-center justify-between rounded-2xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
        <div>
          <h2 className="text-base font-semibold text-slate-900 dark:text-white">Session</h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Sign out of your account on this browser.
          </p>
        </div>

        <button
          type="button"
          onClick={handleLogout}
          className="inline-flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2 text-sm font-semibold text-rose-700 transition hover:bg-rose-100 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300"
        >
          <LogOut className="h-4 w-4" />
          Log out
        </button>
      </div>
    </div>
  )
}
