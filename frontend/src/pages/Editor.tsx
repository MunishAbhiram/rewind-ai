import { useMemo, useRef, useState } from 'react'
import { Banner } from '../components/Banner'
import { Card, InfoRow, Segmented, Steps, Toggle } from '../components/Controls'
import { Icon, Spinner } from '../components/Icon'
import { StatusChip } from '../components/StatusChip'
import { Viewer, type ViewMode } from '../components/Viewer'
import { api, DEFAULT_OPTIONS, formatBytes, isBusy, type Health, type RestoreOptions } from '../lib/api'
import { useProject } from '../lib/hooks'
import { takePreset } from '../lib/presets'
import { navigate } from '../lib/router'

const PAINT_MAX_SIDE = 2048

export default function Editor({ id, health }: { id: string; health: Health | null }) {
  const { project, setProject, error: loadError, reload } = useProject(id)
  const [options, setOptions] = useState<RestoreOptions>(DEFAULT_OPTIONS)
  const [mode, setMode] = useState<ViewMode>('original')
  const [starting, setStarting] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [brush, setBrush] = useState(28)
  const [erase, setErase] = useState(false)
  const [hasPaint, setHasPaint] = useState(false)
  const paintCanvas = useRef<HTMLCanvasElement>(null)
  // "adjust state while rendering" (React docs pattern) instead of effects:
  // first load takes options from the last run, else a dashboard tool preset, else defaults;
  // when a restoration finishes, switch to the comparison view.
  const [seenStatus, setSeenStatus] = useState<string | null>(null)
  if (project && project.status !== seenStatus) {
    if (seenStatus === null) {
      setOptions(project.options ?? takePreset(project.id) ?? DEFAULT_OPTIONS)
      if (project.status === 'done') setMode('compare')
    } else if (project.status === 'done') {
      setMode('compare')
    }
    setSeenStatus(project.status)
  }

  const paintSize = useMemo(() => {
    if (!project) return { w: 1, h: 1 }
    const { width: w, height: h } = project.info
    const k = Math.min(1, PAINT_MAX_SIDE / Math.max(w, h))
    return { w: Math.round(w * k), h: Math.round(h * k) }
  }, [project])

  if (loadError && !project) {
    return (
      <div className="mx-auto max-w-lg px-6 py-24 text-center">
        <Icon name="image" className="mx-auto size-10 text-ivory-700" />
        <h1 className="mt-4 font-display text-3xl">{loadError.status === 404 ? 'Project not found' : 'Cannot load this project'}</h1>
        <p className="mt-2 text-sm text-ivory-500">
          {loadError.status === 404 ? 'It may have been deleted or expired after 72 hours.' : loadError.message}
        </p>
        <a href="#/" className="btn-ghost mt-6">Back to studio</a>
      </div>
    )
  }
  if (!project) {
    return <div className="grid h-[70vh] place-items-center text-ivory-500"><Spinner className="size-6" /></div>
  }

  const busy = isBusy(project) || starting
  const done = project.status === 'done' && !!project.result
  const resultUrl = done ? api.imageUrl(project, 'result') : null
  const maskUrl = done && project.result?.has_mask ? api.imageUrl(project, 'mask') : null
  const set = <K extends keyof RestoreOptions>(k: K, v: RestoreOptions[K]) => setOptions((o) => ({ ...o, [k]: v }))
  const colorQualityAvailable = health?.models.colorizer_quality?.weights_present ?? false

  const exportMask = (): Promise<Blob | null> => {
    const c = paintCanvas.current
    if (!c || !hasPaint) return Promise.resolve(null)
    const src = c.getContext('2d')!.getImageData(0, 0, c.width, c.height)
    const out = document.createElement('canvas')
    out.width = c.width
    out.height = c.height
    const ctx = out.getContext('2d')!
    const img = ctx.createImageData(c.width, c.height)
    for (let i = 0; i < src.data.length; i += 4) {            // painted -> white, everything else -> black
      const v = src.data[i + 3] > 20 ? 255 : 0
      img.data[i] = img.data[i + 1] = img.data[i + 2] = v
      img.data[i + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
    return new Promise((res) => out.toBlob(res, 'image/png'))
  }

  const clearPaint = () => {
    const c = paintCanvas.current
    c?.getContext('2d')!.clearRect(0, 0, c.width, c.height)
    setHasPaint(false)
  }

  const start = async () => {
    setActionError(null)
    setStarting(true)
    try {
      const mask = await exportMask()
      // painted areas are always repaired, even with automatic repair switched off
      const opts = { ...options, inpaint: options.inpaint || !!mask }
      const p = await api.restore(project.id, opts, mask)
      setProject(p)
      if (mode === 'paint') setMode('original')
      reload()
    } catch (e) {
      setActionError((e as Error).message)
    } finally {
      setStarting(false)
    }
  }

  const reset = () => {
    setOptions(DEFAULT_OPTIONS)
    clearPaint()
    setErase(false)
    setMode(done ? 'compare' : 'original')
  }

  const remove = async () => {
    if (!window.confirm(`Delete "${project.filename}" and its restored version from the server?`)) return
    try {
      await api.remove(project.id)
      navigate('/')
    } catch (e) {
      setActionError((e as Error).message)
    }
  }

  const tabs: { value: ViewMode; label: string; disabled?: boolean }[] = [
    { value: 'compare', label: 'Compare', disabled: !done },
    { value: 'original', label: 'Original' },
    { value: 'result', label: 'Restored', disabled: !done },
    { value: 'mask', label: 'Damage map', disabled: !maskUrl },
    { value: 'paint', label: 'Mark damage', disabled: busy },
  ]

  return (
    <div className="mx-auto max-w-[1600px] px-4 pb-10 pt-5 lg:px-8">
      {/* title bar */}
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <a href="#/" className="btn-ghost px-3 py-2"><Icon name="back" /> Studio</a>
        <h1 className="min-w-0 flex-1 truncate font-display text-2xl text-ivory-50" title={project.filename}>{project.filename}</h1>
        <StatusChip status={starting ? 'queued' : project.status} />
      </div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_380px]">
        {/* left: image */}
        <div className="flex min-w-0 flex-col gap-3">
          <div className="flex flex-wrap items-center gap-1 rounded-xl border border-white/[0.07] bg-ink-900/70 p-1" role="tablist" aria-label="View">
            {tabs.map((t) => (
              <button key={t.value} role="tab" aria-selected={mode === t.value} disabled={t.disabled}
                onClick={() => setMode(t.value)}
                className={`rounded-lg px-3 py-1.5 text-sm transition disabled:cursor-not-allowed disabled:opacity-30 ${
                  mode === t.value ? 'bg-ink-700 text-ivory-50 shadow' : 'text-ivory-500 hover:text-ivory-100'}`}>
                {t.label}
                {t.value === 'paint' && hasPaint && <span className="ml-1.5 inline-block size-1.5 rounded-full bg-gold-500 align-middle" />}
              </button>
            ))}
          </div>

          <div className="h-[60vh] min-h-[360px] lg:h-[calc(100vh-12.5rem)]">
            <Viewer
              originalUrl={api.imageUrl({ id: project.id, updated_at: project.created_at }, 'original')}
              resultUrl={resultUrl}
              maskUrl={maskUrl}
              width={project.info.width}
              height={project.info.height}
              mode={mode}
              scanning={busy}
              paintCanvas={paintCanvas}
              paintSize={paintSize}
              brush={brush}
              erase={erase}
              onPaint={() => !hasPaint && setHasPaint(true)}
            />
          </div>

          {mode === 'paint' && (
            <div className="panel flex flex-wrap items-center gap-4 px-4 py-3 animate-fade-up">
              <Segmented value={erase ? 'erase' : 'paint'} onChange={(v) => setErase(v === 'erase')}
                options={[{ value: 'paint', label: 'Brush' }, { value: 'erase', label: 'Eraser' }]} />
              <label className="flex flex-1 items-center gap-3 text-xs text-ivory-500">
                Size
                <input type="range" min={4} max={120} value={brush} onChange={(e) => setBrush(+e.target.value)}
                  className="w-full max-w-56 accent-gold-500" aria-label="Brush size" />
                <span className="w-10 tabular-nums text-ivory-300">{brush}px</span>
              </label>
              <button className="btn-ghost px-3 py-1.5 text-xs" onClick={clearPaint} disabled={!hasPaint}>Clear marks</button>
              <p className="w-full text-xs text-ivory-500">
                Paint over tears, stains or anything the automatic detector missed. Marked areas are rebuilt by LaMa on the next restore.
              </p>
            </div>
          )}
        </div>

        {/* right: controls */}
        <aside className="flex flex-col gap-4 lg:sticky lg:top-20 lg:max-h-[calc(100vh-6rem)] lg:self-start lg:overflow-y-auto lg:pr-1">
          <section className="panel p-4">
            <button onClick={start} disabled={busy || !health?.ready} className="btn-primary w-full py-3 text-[15px]">
              {busy ? <><Spinner /> Restoring… {project.progress ?? 0}%</>
                : <><Icon name={done ? 'refresh' : 'sparkle'} /> {done || project.status === 'failed' ? 'Restore again' : 'Restore photograph'}</>}
            </button>
            {busy && (
              <div className="mt-3 h-1 overflow-hidden rounded-full bg-ink-700">
                <div className="h-full rounded-full bg-gold-500 transition-all duration-500" style={{ width: `${Math.max(4, project.progress ?? 0)}%` }} />
              </div>
            )}
            <div className="mt-3 grid grid-cols-2 gap-2">
              <a href={resultUrl ? api.imageUrl(project, 'result', true) : undefined} aria-disabled={!done}
                className={`btn-ghost ${done ? '' : 'pointer-events-none opacity-40'}`}>
                <Icon name="download" /> Download
              </a>
              <button onClick={reset} disabled={busy} className="btn-ghost"><Icon name="reset" /> Reset</button>
            </div>
            {hasPaint && !busy && <p className="mt-3 text-xs text-gold-300">Your marked areas will be included in the next restore.</p>}
            {health && !health.ready && <Banner tone="warn">Some model weights are missing. Run <code>scripts/download_weights.py</code>.</Banner>}
            {project.status === 'failed' && project.error && <Banner tone="error">{project.error}</Banner>}
            {actionError && <Banner tone="error" onClose={() => setActionError(null)}>{actionError}</Banner>}
            {project.status === 'done' && project.warnings?.map((w) => <Banner key={w} tone="warn">{w}</Banner>)}
          </section>

          {project.steps?.length > 0 && (
            <Card title="Restoration steps" right={project.result && <span className="text-xs tabular-nums text-ivory-500">{project.result.seconds.toFixed(1)} s total</span>}>
              <Steps steps={project.steps} />
            </Card>
          )}

          <Card title="Restoration settings">
            <div className="space-y-2">
              <Toggle label="Repair damage" hint="Detect scratches and dust, then rebuild them (BOPBTL + LaMa)"
                checked={options.auto_detect && options.inpaint} disabled={busy}
                onChange={(v) => setOptions((o) => ({ ...o, auto_detect: v, inpaint: v }))} />
              <Toggle label="Fix fading" hint="Restore contrast and remove yellowing" checked={options.tone} disabled={busy}
                onChange={(v) => set('tone', v)} />
              <Toggle label="Restore faces" hint="GFPGAN, used only when faces are found" checked={options.faces} disabled={busy}
                onChange={(v) => set('faces', v)}>
                <div className="flex items-center gap-3 text-xs text-ivory-500">
                  Strength
                  <input type="range" min={0.3} max={1} step={0.05} value={options.face_strength} disabled={busy}
                    onChange={(e) => set('face_strength', +e.target.value)} className="flex-1 accent-gold-500" aria-label="Face restoration strength" />
                  <span className="w-9 text-right tabular-nums text-ivory-300">{Math.round(options.face_strength * 100)}%</span>
                </div>
              </Toggle>
              <Toggle label="Enhance detail" hint="Denoise and sharpen with Real-ESRGAN" checked={options.enhance} disabled={busy}
                onChange={(v) => set('enhance', v)}>
                <Segmented value={options.upscale} disabled={busy} onChange={(v) => set('upscale', v)}
                  options={[{ value: 1, label: 'Same size' }, { value: 2, label: '2× resolution' }]} />
              </Toggle>
              <Toggle label="Colorize" hint={project.info.is_monochrome ? 'Add plausible colour with DDColor' : 'This photo already has colour; colorizing will replace it'}
                checked={options.colorize} disabled={busy} onChange={(v) => set('colorize', v)}>
                <Segmented value={options.color_model} disabled={busy} onChange={(v) => set('color_model', v)}
                  options={[{ value: 'fast', label: 'Fast' }, { value: 'quality', label: colorQualityAvailable ? 'High quality' : 'High quality (not downloaded)' }]} />
              </Toggle>
            </div>
          </Card>

          <Card title="Photograph">
            <dl className="divide-y divide-white/[0.05]">
              <InfoRow k="Original size" v={`${project.info.width} × ${project.info.height}`} />
              <InfoRow k="File" v={`${project.info.format} · ${formatBytes(project.info.size_bytes)}`} />
              <InfoRow k="Type" v={project.info.is_monochrome ? 'Black & white / sepia' : 'Colour'} />
              {project.result && <InfoRow k="Restored size" v={`${project.result.width} × ${project.result.height}`} />}
              {project.result && <InfoRow k="Processed on" v={project.result.device.toUpperCase()} />}
              <InfoRow k="Uploaded" v={new Date(project.created_at * 1000).toLocaleString()} />
            </dl>
            <button onClick={remove} disabled={busy} className="mt-3 inline-flex items-center gap-1.5 text-xs text-ivory-500 transition hover:text-rust-400 disabled:opacity-40">
              <Icon name="trash" className="size-3.5" /> Delete project
            </button>
          </Card>
        </aside>
      </div>
    </div>
  )
}
