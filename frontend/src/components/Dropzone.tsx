import { forwardRef, useImperativeHandle, useRef, useState, type DragEvent } from 'react'
import { Icon, Spinner } from './Icon'

export interface DropzoneHandle { open: () => void }

interface Props {
  onFile: (f: File) => void
  busy?: boolean
  disabled?: boolean
  accept: string[]
  maxMb: number
}

/** Large drag-and-drop target. The parent can also open the file picker through the ref. */
export const Dropzone = forwardRef<DropzoneHandle, Props>(function Dropzone({ onFile, busy, disabled, accept, maxMb }, ref) {
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  useImperativeHandle(ref, () => ({ open: () => input.current?.click() }))

  const drop = (e: DragEvent) => {
    e.preventDefault()
    setOver(false)
    const f = e.dataTransfer.files?.[0]
    if (f && !busy && !disabled) onFile(f)
  }

  return (
    <div
      role="button"
      tabIndex={0}
      aria-disabled={disabled || busy}
      onClick={() => !busy && !disabled && input.current?.click()}
      onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && !busy && !disabled && input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true) }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
      className={`group relative flex min-h-[260px] cursor-pointer flex-col items-center justify-center overflow-hidden rounded-3xl border
        border-dashed px-6 py-12 text-center transition duration-300
        ${over ? 'border-gold-500 bg-gold-500/[0.06]' : 'border-white/15 bg-ink-850/40 hover:border-gold-500/50 hover:bg-ink-850/70'}
        ${disabled ? 'pointer-events-none opacity-50' : ''}`}
    >
      {/* photo-corner mounts, a nod to album prints */}
      {['left-4 top-4 border-l border-t', 'right-4 top-4 border-r border-t', 'left-4 bottom-4 border-l border-b', 'right-4 bottom-4 border-r border-b'].map((c) => (
        <span key={c} className={`pointer-events-none absolute size-5 border-gold-500/40 transition group-hover:border-gold-500/80 ${c}`} />
      ))}

      <div className={`mb-5 grid size-14 place-items-center rounded-2xl border border-gold-500/30 bg-gold-500/10 text-gold-400 transition duration-300
        ${over ? 'scale-110' : 'group-hover:-translate-y-0.5'}`}>
        {busy ? <Spinner className="size-6" /> : <Icon name="upload" className="size-6" />}
      </div>
      <p className="font-display text-2xl text-ivory-50">{busy ? 'Uploading…' : over ? 'Release to upload' : 'Drop a photograph here'}</p>
      <p className="mt-2 text-sm text-ivory-500">
        or <span className="text-gold-400 underline decoration-gold-500/40 underline-offset-4">browse your files</span>
      </p>
      <p className="mt-5 text-xs text-ivory-700">
        {accept.map((a) => a.replace('.', '').toUpperCase()).filter((a, i, l) => l.indexOf(a) === i && a !== 'JPEG' && a !== 'TIF').join(' · ')} · up to {maxMb} MB
      </p>
      <input
        ref={input}
        type="file"
        accept={accept.join(',')}
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) onFile(f)
          e.target.value = ''
        }}
      />
    </div>
  )
})
