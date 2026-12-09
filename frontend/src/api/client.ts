import type {
  AuthTokenResponse,
  ThemeMode,
  Transcription,
  TranscriptionListResponse,
  TranscriptionStatsResponse,
  User,
} from '../types'

const rawApiUrl = (import.meta.env.VITE_API_URL as string | undefined)?.trim() || ''
const API_BASE = rawApiUrl ? `${rawApiUrl.replace(/\/$/, '')}/api` : '/api'

const TOKEN_STORAGE_KEY = 'lingualive_access_token'

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_STORAGE_KEY)
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token)
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY)
  }
}

export function buildWsTranscribeUrl(languageHint: string): string {
  const rawWs = (import.meta.env.VITE_WS_URL as string | undefined)?.trim() || ''
  const encodedLang = encodeURIComponent(languageHint)

  if (rawWs) {
    const cleanWs = rawWs.replace(/\/$/, '')
    return `${cleanWs}/api/ws/transcribe?language=${encodedLang}`
  }

  if (rawApiUrl) {
    const wsFromApi = rawApiUrl
      .replace(/^https:\/\//i, 'wss://')
      .replace(/^http:\/\//i, 'ws://')
      .replace(/\/$/, '')
    return `${wsFromApi}/api/ws/transcribe?language=${encodedLang}`
  }

  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}/api/ws/transcribe?language=${encodedLang}`
}

export class ApiError extends Error {
  status: number
  detail: string

  constructor(status: number, detail: string) {
    super(detail)
    this.status = status
    this.detail = detail
  }
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getStoredToken()
  const headers = new Headers(options.headers)

  if (!headers.has('Content-Type') && options.body) {
    headers.set('Content-Type', 'application/json')
  }
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers,
    })
  } catch {
    throw new ApiError(0, 'Unable to reach the server. Please check your connection.')
  }

  if (response.status === 204) {
    return undefined as T
  }

  let data: unknown = null
  const text = await response.text()
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = { detail: text }
    }
  }

  if (!response.ok) {
    const payload = data as { detail?: unknown } | null
    let message = `Request failed (${response.status})`
    if (payload?.detail) {
      if (typeof payload.detail === 'string') {
        message = payload.detail
      } else if (Array.isArray(payload.detail)) {
        message = payload.detail
          .map((entry: { msg?: string }) => entry.msg || 'Validation error')
          .join(', ')
      }
    }
    throw new ApiError(response.status, message)
  }

  return data as T
}

export const authApi = {
  register(payload: { name: string; email: string; password: string }) {
    return request<AuthTokenResponse>('/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  },

  login(payload: { email: string; password: string }) {
    return request<AuthTokenResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  },

  me() {
    return request<User>('/auth/me')
  },

  updateMe(payload: { name?: string; preferred_theme?: ThemeMode }) {
    return request<User>('/auth/me', {
      method: 'PATCH',
      body: JSON.stringify(payload),
    })
  },
}

export interface ListTranscriptionsParams {
  search?: string
  language?: string
  sort_by?: 'created_at' | 'updated_at' | 'duration' | 'title'
  sort_order?: 'asc' | 'desc'
  page?: number
  page_size?: number
}

export const transcriptionsApi = {
  stats() {
    return request<TranscriptionStatsResponse>('/transcriptions/stats')
  },

  list(params: ListTranscriptionsParams = {}) {
    const query = new URLSearchParams()
    if (params.search?.trim()) query.set('search', params.search.trim())
    if (params.language && params.language !== 'all') query.set('language', params.language)
    if (params.sort_by) query.set('sort_by', params.sort_by)
    if (params.sort_order) query.set('sort_order', params.sort_order)
    if (params.page) query.set('page', String(params.page))
    if (params.page_size) query.set('page_size', String(params.page_size))

    const qs = query.toString()
    return request<TranscriptionListResponse>(`/transcriptions${qs ? `?${qs}` : ''}`)
  },

  create(payload: {
    title: string
    transcript: string
    language: string
    duration: number
    client_request_id?: string
  }) {
    return request<Transcription>('/transcriptions', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  },

  getById(id: string) {
    return request<Transcription>(`/transcriptions/${encodeURIComponent(id)}`)
  },

  update(
    id: string,
    payload: { title?: string; transcript?: string; language?: string }
  ) {
    return request<Transcription>(`/transcriptions/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    })
  },

  remove(id: string) {
    return request<void>(`/transcriptions/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    })
  },
}
