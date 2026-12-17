import type { ReactNode } from 'react'
import type { Step } from '../lib/api'
import { Icon, Spinner } from './Icon'

export function Toggle({ label, hint, checked, onChange, disabled, children }: {
  label: string; hint?: string; checked: boolean; onChange: (v: boolean) => void; disabled?: boolean; children?: ReactNode
}) {
  return (
    <div className={`rounded-xl border px-3.5 py-3 transition ${checked ? 'border-gold-500/25 bg-gold-500/[0.04]' : 'border-white/[0.06] bg-transparent'} ${disabled ? 'opacity-50' : ''}`}>
      <label className="flex cursor-pointer items-center gap-3">
        <span className="min-w-0 flex-1">
          <span className="block text-sm text-ivory-100">{label}</span>
          {hint && <span className="mt-0.5 block text-xs leading-snug text-ivory-500">{hint}</span>}
        </span>
        <input type="checkbox" role="switch" aria-label={label} className="peer sr-only" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
        <span className="relative h-5 w-9 shrink-0 rounded-full bg-ink-600 transition peer-checked:bg-gold-500 peer-focus-visible:outline-2 peer-focus-visible:outline-gold-500
          after:absolute after:left-0.5 after:top-0.5 after:size-4 after:rounded-full after:bg-ivory-100 after:transition peer-checked:after:translate-x-4 peer-checked:after:bg-ink-950" />
      </label>
      {checked && children && <div className="mt-3 animate-fade-up">{children}</div>}
    </div>
  )
}

export function Segmented<T extends string | number>({ value, options, onChange, disabled }: {
  value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; disabled?: boolean
}) {
  return (
    <div className="grid rounded-lg border border-white/[0.08] bg-ink-950/50 p-0.5" style={{ gridTemplateColumns: `repeat(${options.length}, 1fr)` }}>
      {options.map((o) => (
        <button key={String(o.value)} type="button" disabled={disabled} onClick={() => onChange(o.value)}
          className={`rounded-md px-2 py-1.5 text-xs transition ${o.value === value ? 'bg-ink-700 text-ivory-50 shadow' : 'text-ivory-500 hover:text-ivory-100'}`}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

const DOT: Record<Step['status'], ReactNode> = {
  pending: <span className="size-1.5 rounded-full bg-ink-600" />,
  running: <Spinner className="size-4 text-gold-400" />,
  done: <Icon name="check" className="size-3.5 text-sage-400" strokeWidth={2} />,
  skipped: <Icon name="dash" className="size-3.5 text-ivory-700" strokeWidth={2} />,
  failed: <Icon name="x" className="size-3.5 text-rust-400" strokeWidth={2} />,
}

export function Steps({ steps }: { steps: Step[] }) {
  return (
    <ol className="relative space-y-0.5">
      {steps.map((s) => (
        <li key={s.key} className={`flex gap-3 rounded-lg px-2 py-2 transition ${s.status === 'running' ? 'bg-gold-500/[0.06]' : ''}`}>
          <span className="mt-0.5 grid size-4 shrink-0 place-items-center">{DOT[s.status]}</span>
          <div className="min-w-0 flex-1">
            <div className="flex items-baseline justify-between gap-2">
              <span className={`text-sm ${s.status === 'pending' ? 'text-ivory-700' : s.status === 'skipped' ? 'text-ivory-500' : 'text-ivory-100'}`}>
                {s.label}
              </span>
              {s.seconds != null && <span className="shrink-0 text-[11px] tabular-nums text-ivory-700">{s.seconds.toFixed(2)} s</span>}
            </div>
            {s.detail && (
              <p className={`mt-0.5 text-xs leading-snug ${s.status === 'failed' ? 'text-rust-400' : 'text-ivory-500'}`}>{s.detail}</p>
            )}
          </div>
        </li>
      ))}
    </ol>
  )
}

export function Card({ title, right, children, className = '' }: { title: string; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`panel p-4 ${className}`}>
      <div className="mb-3 flex items-center justify-between gap-2">
        <h3 className="eyebrow">{title}</h3>
        {right}
      </div>
      {children}
    </section>
  )
}

export function InfoRow({ k, v }: { k: string; v: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5 text-sm">
      <dt className="text-ivory-500">{k}</dt>
      <dd className="truncate text-right tabular-nums text-ivory-100">{v}</dd>
    </div>
  )
}
