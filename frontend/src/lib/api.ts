// Typed client for the Flask API (see docs/phase2_backend.md).
// Dev: requests go to /api and Vite proxies them to http://127.0.0.1:5050.
// Separate hosting: build with VITE_API_URL=https://your-backend (no trailing slash).

export const API_BASE = (import.meta.env.VITE_API_URL ?? '').replace(/\/$/, '')

export type StepStatus = 'pending' | 'running' | 'done' | 'skipped' | 'failed'
export type ProjectStatus = 'uploaded' | 'queued' | 'processing' | 'done' | 'failed'

export interface Step {
  key: string
  label: string
  status: StepStatus
  detail: string | null
  seconds: number | null
}

export interface RestoreOptions {
  auto_detect: boolean
  inpaint: boolean
  tone: boolean
  faces: boolean
  enhance: boolean
  upscale: 1 | 2
  colorize: boolean
  color_model: 'fast' | 'quality'
  face_strength: number
}

export const DEFAULT_OPTIONS: RestoreOptions = {
  auto_detect: true, inpaint: true, tone: true, faces: true, enhance: true,
  upscale: 2, colorize: false, color_model: 'fast', face_strength: 1,
}

export interface Project {
  id: string
  filename: string
  created_at: number
  updated_at: number
  status: ProjectStatus
  info: { width: number; height: number; format: string; mode: string; size_bytes: number; is_monochrome: boolean }
  options: RestoreOptions | null
  steps: Step[]
  progress: number
  current_step?: string | null
  result: { width: number; height: number; seconds: number; device: string; has_mask: boolean } | null
  error: string | null
  warnings: string[]
  failed_steps?: string[]
}

export interface ModelStatus { description: string; weights_present: boolean; loaded: boolean; error: string | null }
export interface Health {
  status: string
  device: string
  torch: string
  ready: boolean
  required: string[]
  models: Record<string, ModelStatus>
  queue: number
  limits: { max_upload_mb: number; allowed_extensions: string[]; min_side: number; max_side: number }
}

export type ImageKind = 'original' | 'result' | 'mask' | 'thumb' | 'result_thumb'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(API_BASE + path, init)
  } catch {
    throw new ApiError(0, 'Cannot reach the Rewind AI backend. Is it running on port 5050?')
  }
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new ApiError(res.status, body.error ?? `Request failed (${res.status})`)
  return body as T
}

export const api = {
  health: () => call<Health>('/api/health'),
  list: (limit = 50) => call<{ projects: Project[] }>(`/api/projects?limit=${limit}`).then((r) => r.projects),
  get: (id: string) => call<Project>(`/api/projects/${id}`),
  upload: (file: File) => {
    const fd = new FormData()
    fd.append('image', file)
    return call<Project>('/api/projects', { method: 'POST', body: fd })
  },
  restore: (id: string, options: RestoreOptions, mask?: Blob | null) => {
    if (mask) {
      const fd = new FormData()
      fd.append('options', JSON.stringify(options))
      fd.append('mask', mask, 'mask.png')
      return call<Project>(`/api/projects/${id}/restore`, { method: 'POST', body: fd })
    }
    return call<Project>(`/api/projects/${id}/restore`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(options),
    })
  },
  remove: (id: string) => call<{ deleted: string }>(`/api/projects/${id}`, { method: 'DELETE' }),
  removeAll: () => call<{ deleted: number }>('/api/projects', { method: 'DELETE' }),
  imageUrl: (p: Pick<Project, 'id' | 'updated_at'>, kind: ImageKind, download = false) =>
    `${API_BASE}/api/projects/${p.id}/images/${kind}?v=${Math.floor((p.updated_at ?? 0) * 1000)}${download ? '&download=1' : ''}`,
}

export const isBusy = (p?: Project | null) => p?.status === 'queued' || p?.status === 'processing'

export function formatBytes(n: number) {
  if (n < 1024) return `${n} B`
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`
  return `${(n / 1024 ** 2).toFixed(1)} MB`
}

export function timeAgo(ts: number) {
  const s = Math.max(0, Date.now() / 1000 - ts)
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  return `${Math.floor(s / 86400)} d ago`
}
