import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode, type RefObject } from 'react'
import { Icon } from './Icon'

export type ViewMode = 'compare' | 'original' | 'result' | 'mask' | 'paint'

interface Props {
  originalUrl: string
  resultUrl: string | null
  maskUrl: string | null
  width: number            // natural size of the original photo
  height: number
  mode: ViewMode
  scanning: boolean
  paintCanvas: RefObject<HTMLCanvasElement | null>
  paintSize: { w: number; h: number }
  brush: number            // brush diameter in screen pixels
  erase: boolean
  onPaint: () => void
}

const MIN_ZOOM = 1
const MAX_ZOOM = 10

/**
 * Large image stage. Every layer (original, restored, damage map, brush canvas) sits in one
 * box that shares a single zoom/pan transform, so they always line up pixel for pixel.
 */
export function Viewer(props: Props) {
  const { originalUrl, resultUrl, maskUrl, width, height, mode, scanning, paintCanvas, paintSize, brush, erase, onPaint } = props
  const stage = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [view, setView] = useState({ s: 1, x: 0, y: 0 })
  const [split, setSplit] = useState(0.5)              // compare divider, fraction of stage width
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null)
  const [spaceDown, setSpaceDown] = useState(false)
  const [panning, setPanning] = useState(false)
  const drag = useRef<null | { kind: 'split' | 'pan' | 'paint'; x: number; y: number; vx: number; vy: number; last?: { x: number; y: number } }>(null)

  useLayoutEffect(() => {
    const el = stage.current!
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // geometry: the photo is fitted inside the stage, then scaled by view.s and moved by view.x/y
  const fit = size.w && size.h ? Math.min(size.w / width, size.h / height) * 0.96 : 0
  const dw = width * fit * view.s
  const dh = height * fit * view.s
  const left = (size.w - dw) / 2 + view.x
  const top = (size.h - dh) / 2 + view.y

  const clampView = useCallback((s: number, x: number, y: number) => {
    const w = width * fit * s, h = height * fit * s
    const mx = Math.max(0, (w - size.w) / 2 + 40), my = Math.max(0, (h - size.h) / 2 + 40)
    return { s, x: s === 1 ? 0 : Math.min(mx, Math.max(-mx, x)), y: s === 1 ? 0 : Math.min(my, Math.max(-my, y)) }
  }, [width, height, fit, size.w, size.h])

  const zoomAt = useCallback((factor: number, px = size.w / 2, py = size.h / 2) => {
    setView((v) => {
      const s = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, v.s * factor))
      const w0 = width * fit * v.s, h0 = height * fit * v.s
      const l0 = (size.w - w0) / 2 + v.x, t0 = (size.h - h0) / 2 + v.y
      const u = (px - l0) / w0, t = (py - t0) / h0          // keep the point under the cursor fixed
      const w1 = width * fit * s, h1 = height * fit * s
      return clampView(s, px - u * w1 - (size.w - w1) / 2, py - t * h1 - (size.h - h1) / 2)
    })
  }, [size.w, size.h, width, height, fit, clampView])

  // wheel zoom needs a non-passive listener to stop the page from scrolling
  useEffect(() => {
    const el = stage.current!
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const r = el.getBoundingClientRect()
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top)
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [zoomAt])

  // hold Space to pan while painting
  useEffect(() => {
    const down = (e: KeyboardEvent) => { if (e.code === 'Space' && mode === 'paint' && e.target === document.body) { e.preventDefault(); setSpaceDown(true) } }
    const up = (e: KeyboardEvent) => { if (e.code === 'Space') setSpaceDown(false) }
    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up) }
  }, [mode])

  const local = (e: PointerEvent) => {
    const r = stage.current!.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top }
  }

  const paintTo = (p: { x: number; y: number }, from?: { x: number; y: number }) => {
    const c = paintCanvas.current
    if (!c || dw === 0) return
    const k = paintSize.w / dw                                 // screen px -> canvas px
    const ctx = c.getContext('2d')!
    ctx.globalCompositeOperation = erase ? 'destination-out' : 'source-over'
    ctx.strokeStyle = ctx.fillStyle = '#e2c98f'
    ctx.lineWidth = Math.max(1, brush * k)
    ctx.lineCap = ctx.lineJoin = 'round'
    const a = from ?? p
    ctx.beginPath()
    ctx.moveTo((a.x - left) * k, (a.y - top) * k)
    ctx.lineTo((p.x - left) * k, (p.y - top) * k)
    ctx.stroke()
    onPaint()
  }

  const onDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.button !== 1 && e.button !== 2) return
    const p = local(e)
    const onHandle = (e.target as HTMLElement).dataset.handle === 'split'
    let kind: 'split' | 'pan' | 'paint'
    if (mode === 'paint' && e.button === 0 && !spaceDown) kind = 'paint'
    else if (mode === 'compare' && e.button === 0 && (onHandle || view.s === 1)) kind = 'split'
    else kind = 'pan'
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { kind, x: p.x, y: p.y, vx: view.x, vy: view.y, last: p }
    setPanning(kind === 'pan')
    if (kind === 'split') setSplit(Math.min(1, Math.max(0, p.x / size.w)))
    if (kind === 'paint') paintTo(p)
  }

  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    const p = local(e)
    setCursor(p)
    const d = drag.current
    if (!d) return
    if (d.kind === 'split') setSplit(Math.min(1, Math.max(0, p.x / size.w)))
    else if (d.kind === 'pan') setView((v) => clampView(v.s, d.vx + p.x - d.x, d.vy + p.y - d.y))
    else { paintTo(p, d.last); d.last = p }
  }

  const onUp = () => {
    drag.current = null
    setPanning(false)
  }

  const showResult = resultUrl && (mode === 'compare' || mode === 'result')
  const clipLeft = Math.min(dw, Math.max(0, split * size.w - left))
  const cursorStyle = mode === 'paint' && !spaceDown ? 'none'
    : panning ? 'grabbing' : view.s > 1 ? 'grab' : mode === 'compare' && resultUrl ? 'ew-resize' : 'default'

  return (
    <div
      ref={stage}
      className="checker relative size-full touch-none select-none overflow-hidden rounded-2xl"
      style={{ cursor: cursorStyle }}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onUp}
      onPointerCancel={onUp}
      onPointerLeave={() => setCursor(null)}
      onDoubleClick={() => mode !== 'paint' && setView({ s: 1, x: 0, y: 0 })}
      onContextMenu={(e) => e.preventDefault()}
    >
      {fit > 0 && (
        <div className="absolute shadow-[0_30px_80px_-30px_rgba(0,0,0,0.9)] transition-[filter] duration-500"
          style={{ left, top, width: dw, height: dh, filter: scanning ? 'brightness(0.75) saturate(0.8)' : undefined }}>
          <img src={originalUrl} alt="Original photograph" draggable={false} className="absolute inset-0 size-full" />
          {showResult && (
            <img src={resultUrl!} alt="Restored photograph" draggable={false}
              className="absolute inset-0 size-full animate-[fade-up_0.6s_ease-out_both]"
              style={mode === 'compare' ? { clipPath: `inset(0 0 0 ${clipLeft}px)` } : undefined} />
          )}
          {mode === 'mask' && maskUrl && (
            <div className="absolute inset-0 bg-rust-400"
              style={{ maskImage: `url(${maskUrl})`, WebkitMaskImage: `url(${maskUrl})`, maskMode: 'luminance',
                maskSize: '100% 100%', WebkitMaskSize: '100% 100%' } as CSSProperties} />
          )}
          <canvas ref={paintCanvas} width={paintSize.w} height={paintSize.h}
            className="absolute inset-0 size-full mix-blend-screen"
            style={{ opacity: mode === 'paint' ? 0.75 : 0, transition: 'opacity .2s' }} />
          {scanning && <Scan />}
        </div>
      )}

      {/* compare divider */}
      {mode === 'compare' && resultUrl && fit > 0 && (
        <>
          <div className="pointer-events-none absolute inset-y-0 w-px bg-ivory-50/80 shadow-[0_0_12px_rgba(239,230,210,0.5)]" style={{ left: split * size.w }} />
          <div data-handle="split" role="slider" aria-label="Comparison divider" aria-valuenow={Math.round(split * 100)}
            aria-valuemin={0} aria-valuemax={100} tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'ArrowLeft') setSplit((s) => Math.max(0, s - 0.02))
              if (e.key === 'ArrowRight') setSplit((s) => Math.min(1, s + 0.02))
            }}
            className="absolute top-1/2 grid size-10 -translate-x-1/2 -translate-y-1/2 cursor-ew-resize place-items-center rounded-full border border-ivory-50/70 bg-ink-950/70 text-ivory-50 backdrop-blur transition hover:scale-110"
            style={{ left: split * size.w }}>
            <svg viewBox="0 0 24 24" className="pointer-events-none size-4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
              <path d="M9 7l-5 5 5 5M15 7l5 5-5 5" />
            </svg>
          </div>
          <Tag className="left-4">Original</Tag>
          <Tag className="right-4">Restored</Tag>
        </>
      )}
      {mode === 'mask' && <Tag className="left-4">{maskUrl ? 'Detected damage' : 'No damage map yet'}</Tag>}
      {mode === 'paint' && <Tag className="left-4">Paint over damage · hold Space to pan</Tag>}

      {/* brush cursor */}
      {mode === 'paint' && cursor && !spaceDown && (
        <div className={`pointer-events-none absolute rounded-full border ${erase ? 'border-ivory-50 border-dashed' : 'border-gold-300'} shadow-[0_0_0_1px_rgba(0,0,0,0.6)]`}
          style={{ width: brush, height: brush, left: cursor.x - brush / 2, top: cursor.y - brush / 2 }} />
      )}

      {/* zoom controls */}
      <div className="absolute bottom-4 right-4 flex items-center gap-1 rounded-xl border border-white/10 bg-ink-950/75 p-1 backdrop-blur"
        onPointerDown={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}>
        <ZoomBtn label="Zoom out" icon="zoomOut" onClick={() => zoomAt(1 / 1.5)} disabled={view.s <= MIN_ZOOM} />
        <span className="w-12 text-center text-xs tabular-nums text-ivory-300">{Math.round(view.s * fit * 100)}%</span>
        <ZoomBtn label="Zoom in" icon="zoomIn" onClick={() => zoomAt(1.5)} disabled={view.s >= MAX_ZOOM} />
        <ZoomBtn label="Fit to screen" icon="fit" onClick={() => setView({ s: 1, x: 0, y: 0 })} disabled={view.s === 1} />
      </div>
    </div>
  )
}

function Scan() {
  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      <div className="absolute inset-x-0 h-1/3 animate-scan bg-gradient-to-b from-transparent via-gold-400/25 to-transparent">
        <div className="absolute inset-x-0 bottom-1/2 h-px bg-gold-300/80 shadow-[0_0_16px_2px_rgba(226,201,143,0.6)]" />
      </div>
      <div className="absolute inset-0 bg-[linear-gradient(rgba(239,230,210,0.04)_1px,transparent_1px)] bg-[length:100%_4px]" />
    </div>
  )
}

function Tag({ children, className }: { children: ReactNode; className: string }) {
  return (
    <span className={`pointer-events-none absolute top-4 rounded-full border border-white/10 bg-ink-950/70 px-3 py-1 text-[11px] uppercase tracking-[0.14em] text-ivory-300 backdrop-blur ${className}`}>
      {children}
    </span>
  )
}

function ZoomBtn({ label, icon, onClick, disabled }: { label: string; icon: string; onClick: () => void; disabled?: boolean }) {
  return (
    <button onClick={onClick} disabled={disabled} aria-label={label} title={label}
      className="grid size-8 place-items-center rounded-lg text-ivory-300 transition hover:bg-white/10 hover:text-ivory-50 disabled:opacity-30">
      <Icon name={icon} />
    </button>
  )
}
