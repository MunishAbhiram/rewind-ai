import { useCallback, useEffect, useState } from 'react'
import { api, ApiError, isBusy, type Health, type Project } from './api'

/** Backend health, re-checked every 10 s (and every 3 s while models are still loading or the backend is down). */
export function useHealth() {
  const [health, setHealth] = useState<Health | null>(null)
  const [offline, setOffline] = useState(false)
  useEffect(() => {
    let alive = true
    let timer: number
    const tick = async () => {
      let next = 10000
      try {
        const h = await api.health()
        if (!alive) return
        setHealth(h)
        setOffline(false)
        const loading = (h.required ?? []).some((n) => !h.models[n]?.loaded && !h.models[n]?.error)
        if (loading) next = 3000
      } catch {
        if (!alive) return
        setOffline(true)
        next = 3000
      }
      timer = window.setTimeout(tick, next)
    }
    tick()
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [])
  return { health, offline }
}

/** One project, polled every 700 ms while a restoration is queued or running. */
export function useProject(id: string) {
  const [project, setProject] = useState<Project | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [generation, setGeneration] = useState(0)     // bump to (re)start polling

  useEffect(() => {
    let alive = true
    let timer: number | undefined
    const load = async () => {
      try {
        const p = await api.get(id)
        if (!alive) return
        setProject(p)
        setError(null)
        if (isBusy(p)) timer = window.setTimeout(load, 700)
      } catch (e) {
        if (!alive) return
        const err = e as ApiError
        setError(err)
        if (err.status === 0) timer = window.setTimeout(load, 2000)   // backend down: keep trying
      }
    }
    load()
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [id, generation])

  const reload = useCallback(() => setGeneration((g) => g + 1), [])
  return { project, setProject, error, reload }
}
