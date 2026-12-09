import React, { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { authApi, getStoredToken, setStoredToken } from '../api/client'
import type { ThemeMode, User } from '../types'
import { useTheme } from './ThemeContext'

interface AuthContextValue {
  user: User | null
  token: string | null
  isLoading: boolean
  isAuthenticated: boolean
  login: (email: string, password: string) => Promise<void>
  register: (name: string, email: string, password: string) => Promise<void>
  logout: () => void
  refreshUser: () => Promise<void>
  updateProfile: (payload: { name?: string; preferred_theme?: ThemeMode }) => Promise<User>
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined)

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [token, setToken] = useState<string | null>(() => getStoredToken())
  const [isLoading, setIsLoading] = useState<boolean>(() => Boolean(getStoredToken()))
  const { setTheme } = useTheme()

  const syncThemeFromUser = useCallback(
    (loadedUser: User) => {
      if (
        loadedUser.preferred_theme === 'light' ||
        loadedUser.preferred_theme === 'dark' ||
        loadedUser.preferred_theme === 'system'
      ) {
        if (!localStorage.getItem('lingualive_theme')) {
          setTheme(loadedUser.preferred_theme)
        }
      }
    },
    [setTheme]
  )

  const refreshUser = useCallback(async () => {
    const existingToken = getStoredToken()
    if (!existingToken) {
      setUser(null)
      setToken(null)
      setIsLoading(false)
      return
    }
    try {
      const me = await authApi.me()
      setUser(me)
      setToken(existingToken)
      syncThemeFromUser(me)
    } catch {
      setStoredToken(null)
      setUser(null)
      setToken(null)
    } finally {
      setIsLoading(false)
    }
  }, [syncThemeFromUser])

  useEffect(() => {
    refreshUser()
  }, [refreshUser])

  const login = async (email: string, password: string) => {
    const res = await authApi.login({ email, password })
    setStoredToken(res.access_token)
    setToken(res.access_token)
    setUser(res.user)
    syncThemeFromUser(res.user)
  }

  const register = async (name: string, email: string, password: string) => {
    const res = await authApi.register({ name, email, password })
    setStoredToken(res.access_token)
    setToken(res.access_token)
    setUser(res.user)
    syncThemeFromUser(res.user)
  }

  const logout = () => {
    setStoredToken(null)
    setToken(null)
    setUser(null)
  }

  const updateProfile = async (payload: { name?: string; preferred_theme?: ThemeMode }) => {
    const updated = await authApi.updateMe(payload)
    setUser(updated)
    return updated
  }

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isLoading,
        isAuthenticated: Boolean(user && token),
        login,
        register,
        logout,
        refreshUser,
        updateProfile,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const ctx = useContext(AuthContext)
  if (!ctx) {
    throw new Error('useAuth must be used within an AuthProvider')
  }
  return ctx
}
