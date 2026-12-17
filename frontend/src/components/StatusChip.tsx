import type { ProjectStatus } from '../lib/api'
import { Spinner } from './Icon'

const STYLE: Record<ProjectStatus, [string, string]> = {
  uploaded: ['Ready to restore', 'text-ivory-300 border-white/10'],
  queued: ['Queued', 'text-gold-400 border-gold-500/30'],
  processing: ['Restoring', 'text-gold-400 border-gold-500/30'],
  done: ['Restored', 'text-sage-400 border-sage-400/30'],
  failed: ['Failed', 'text-rust-400 border-rust-400/30'],
}

export function StatusChip({ status, className = '' }: { status: ProjectStatus; className?: string }) {
  const [label, cls] = STYLE[status]
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border bg-ink-950/60 px-2 py-0.5 text-[11px] font-medium backdrop-blur ${cls} ${className}`}>
      {(status === 'queued' || status === 'processing') && <Spinner className="size-3" />}
      {label}
    </span>
  )
}
