import type { ReactNode } from 'react'
import { Icon } from './Icon'

export function Banner({ tone, children, onClose }: { tone: 'warn' | 'error' | 'info'; children: ReactNode; onClose?: () => void }) {
  const cls = tone === 'info' ? 'border-white/10 text-ivory-300' : tone === 'warn' ? 'border-gold-500/30 text-gold-300' : 'border-rust-400/40 text-rust-400'
  return (
    <div role={tone === 'error' ? 'alert' : 'status'} className={`mt-3 flex items-start gap-2 rounded-xl border bg-ink-900/80 px-4 py-3 text-sm animate-fade-up ${cls}`}>
      <Icon name={tone === 'info' ? 'info' : 'alert'} className="mt-0.5 size-4 shrink-0" />
      <div className="flex-1 [&_code]:text-ivory-100">{children}</div>
      {onClose && <button onClick={onClose} aria-label="Dismiss" className="opacity-60 hover:opacity-100"><Icon name="x" /></button>}
    </div>
  )
}
