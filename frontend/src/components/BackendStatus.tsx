import { useState } from 'react'
import type { Health } from '../lib/api'
import { Icon } from './Icon'

/** Small status pill in the header; click for per-model details. */
export function BackendStatus({ health, offline }: { health: Health | null; offline: boolean }) {
  const [open, setOpen] = useState(false)
  const models = health ? Object.entries(health.models) : []
  const loading = !!health && (health.required ?? []).some((n) => !health.models[n]?.loaded && !health.models[n]?.error)

  let tone = 'bg-ivory-700', label = 'Connecting…'
  if (offline) { tone = 'bg-rust-400'; label = 'Backend offline' }
  else if (health && !health.ready) { tone = 'bg-rust-400'; label = 'Models missing' }
  else if (health && loading) { tone = 'bg-gold-500 animate-pulse'; label = 'Loading models' }
  else if (health) { tone = 'bg-sage-400'; label = `Ready · ${health.device.toUpperCase()}` }

  return (
    <div className="relative">
      <button onClick={() => setOpen((v) => !v)} className="chip hover:border-gold-500/40" aria-expanded={open}>
        <span className={`size-1.5 rounded-full ${tone}`} />
        {label}
      </button>
      {open && (
        <div className="panel absolute right-0 top-11 w-80 p-4 animate-fade-up" role="dialog" aria-label="Backend status">
          {offline || !health ? (
            <p className="text-sm text-ivory-300">
              Start the backend with <code className="text-gold-400">.venv/bin/python app.py</code> in <code>backend/</code>.
            </p>
          ) : (
            <>
              <p className="eyebrow mb-3">Models · PyTorch {health.torch}</p>
              <ul className="space-y-2">
                {models.map(([key, m]) => (
                  <li key={key} className="flex items-start gap-2 text-sm">
                    <span className={`mt-1.5 size-1.5 shrink-0 rounded-full ${
                      m.error ? 'bg-rust-400' : m.loaded ? 'bg-sage-400' : m.weights_present ? 'bg-ivory-700' : 'bg-transparent ring-1 ring-ivory-700'}`} />
                    <span className="text-ivory-300">
                      {m.description}
                      <span className="block text-xs text-ivory-700">
                        {m.error ?? (m.loaded ? 'loaded' : m.weights_present ? 'loads on first use' : 'not downloaded')}
                      </span>
                    </span>
                  </li>
                ))}
              </ul>
            </>
          )}
          <button onClick={() => setOpen(false)} className="absolute right-3 top-3 text-ivory-500 hover:text-ivory-100" aria-label="Close">
            <Icon name="x" />
          </button>
        </div>
      )}
    </div>
  )
}
