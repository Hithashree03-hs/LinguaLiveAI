export type ThemeMode = 'light' | 'dark' | 'system'

export interface User {
  id: string
  name: string
  email: string
  preferred_theme: ThemeMode
  created_at: string
}

export interface AuthTokenResponse {
  access_token: string
  token_type: string
  user: User
}

export interface Transcription {
  id: string
  user_id: string
  title: string
  transcript: string
  language: string
  duration: number
  created_at: string
  updated_at: string
}

export interface TranscriptionListResponse {
  items: Transcription[]
  total: number
  page: number
  page_size: number
  total_pages: number
  available_languages: string[]
}

export interface DailyActivityPoint {
  date: string
  count: number
  duration_seconds: number
}

export interface LanguageBreakdownItem {
  language: string
  count: number
}

export interface TranscriptionStatsResponse {
  total_transcriptions: number
  total_duration_seconds: number
  total_words: number
  transcriptions_last_7_days: number
  languages_breakdown: LanguageBreakdownItem[]
  daily_activity: DailyActivityPoint[]
  recent_transcriptions: Transcription[]
}

export interface TranscriptSegment {
  start: number
  end: number
  text: string
  language: string
}

export interface LiveTranscriptMessage {
  type: 'ready' | 'transcript_update' | 'status' | 'final' | 'error' | 'pong'
  confirmed_text?: string
  interim_text?: string
  full_text?: string
  transcript?: string
  language?: string
  detected_languages?: string[]
  language_probability?: number
  duration?: number
  is_final?: boolean
  has_speech?: boolean
  segments?: TranscriptSegment[]
  status?: string
  model?: string
  language_hint?: string
  code?: string
  message?: string
}
