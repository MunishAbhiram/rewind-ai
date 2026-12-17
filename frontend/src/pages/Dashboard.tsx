import { useCallback, useEffect, useRef, useState } from 'react'
import { Banner } from '../components/Banner'
import { Dropzone, type DropzoneHandle } from '../components/Dropzone'
import { Icon } from '../components/Icon'
import { StatusChip } from '../components/StatusChip'
import { api, API_BASE, DEFAULT_OPTIONS, formatBytes, isBusy, timeAgo, type Health, type Project, type RestoreOptions } from '../lib/api'
import { TOOLS, savePreset } from '../lib/presets'
import { navigate } from '../lib/router'

const FALLBACK_EXT = ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff']

export default function Dashboard({ health, offline }: { health: Health | null; offline: boolean }) {
  const [projects, setProjects] = useState<Project[] | null>(null)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const drop = useRef<DropzoneHandle>(null)
  const preset = useRef<RestoreOptions>(DEFAULT_OPTIONS)

  const load = useCallback(() => {
    api.list(24).then(setProjects).catch(() => setProjects((p) => p ?? []))
  }, [])

  useEffect(() => {
    load()
  }, [load, offline])

  // keep cards of running jobs up to date
  useEffect(() => {
    if (!projects?.some(isBusy)) return
    const t = setTimeout(load, 1500)
    return () => clearTimeout(t)
  }, [projects, load])

  const upload = async (file: File) => {
    setError(null)
    setUploading(true)
    try {
      const p = await api.upload(file)
      savePreset(p.id, preset.current)
      navigate(`/p/${p.id}`)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setUploading(false)
      preset.current = DEFAULT_OPTIONS
    }
  }

  const remove = async (p: Project) => {
    try {
      await api.remove(p.id)
      setProjects((l) => l?.filter((x) => x.id !== p.id) ?? null)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const clearAll = async () => {
    if (!window.confirm('Delete all restoration history? Original uploads and results will be removed from the server.')) return
    try {
      await api.removeAll()
      load()
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <div className="mx-auto max-w-[1280px] px-5 pb-24 pt-12 lg:px-8 lg:pt-16">
      {/* hero */}
      <section className="grid items-end gap-10 lg:grid-cols-[1fr_1.1fr]">
        <div className="animate-fade-up">
          <p className="eyebrow text-gold-500/90">Archival restoration studio</p>
          <h1 className="mt-4 font-display text-5xl font-medium leading-[1.05] text-ivory-50 sm:text-6xl">
            Bring old photographs <em className="font-medium text-gold-400">back to life.</em>
          </h1>
          <p className="mt-5 max-w-md text-[15px] leading-relaxed text-ivory-500">
            Upload a faded, scratched or torn print. Rewind AI finds the damage, rebuilds what is missing,
            restores faces and sharpens detail, using pretrained deep-learning models running on your own machine.
          </p>
          <div className="mt-6 flex flex-wrap gap-2 text-xs text-ivory-500">
            {['Damage detection', 'Inpainting', 'Face restoration', 'Super-resolution', 'Colorization'].map((t) => (
              <span key={t} className="chip">{t}</span>
            ))}
          </div>
        </div>
        <div className="animate-fade-up [animation-delay:80ms]">
          <Dropzone
            ref={drop}
            onFile={upload}
            busy={uploading}
            disabled={offline}
            accept={health?.limits.allowed_extensions ?? FALLBACK_EXT}
            maxMb={health?.limits.max_upload_mb ?? 25}
          />
          {offline && (API_BASE
            ? <Banner tone="warn">This website uses the Rewind AI app running on your own computer, and it isn't running. In the <code>rewind-ai</code> folder run <code>./run.sh</code>, then refresh this page.</Banner>
            : <Banner tone="warn">The backend is not running. Start it with <code>.venv/bin/python app.py</code> in <code>backend/</code>.</Banner>)}
          {error && <Banner tone="error" onClose={() => setError(null)}>{error}</Banner>}
        </div>
      </section>

      {/* tools */}
      <section className="mt-20">
        <SectionTitle eyebrow="Tools" title="Start with a specific restoration" />
        <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {TOOLS.map((t, i) => (
            <button
              key={t.key}
              disabled={offline || uploading}
              onClick={() => { preset.current = t.options; drop.current?.open() }}
              style={{ animationDelay: `${120 + i * 50}ms` }}
              className="panel group animate-fade-up p-5 text-left transition duration-300 hover:-translate-y-0.5 hover:border-gold-500/30 disabled:opacity-50"
            >
              <div className="grid size-10 place-items-center rounded-xl border border-white/10 bg-white/[0.03] text-gold-400 transition group-hover:border-gold-500/40">
                <Icon name={t.icon} className="size-5" />
              </div>
              <p className="mt-4 font-medium text-ivory-50">{t.title}</p>
              <p className="mt-1 text-[13px] leading-snug text-ivory-500">{t.blurb}</p>
              <p className="mt-4 text-[11px] uppercase tracking-[0.14em] text-ivory-700">{t.model}</p>
            </button>
          ))}
        </div>
      </section>

      {/* recent */}
      <section className="mt-20">
        <div className="flex items-end justify-between gap-4">
          <SectionTitle eyebrow="History" title="Recent restorations" />
          {!!projects?.length && (
            <button onClick={clearAll} className="text-xs text-ivory-500 transition hover:text-rust-400">Clear history</button>
          )}
        </div>
        {projects === null ? (
          <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[0, 1, 2, 3].map((i) => <div key={i} className="aspect-[4/5] rounded-2xl bg-[linear-gradient(90deg,#16151a,#1f1d23,#16151a)] bg-[length:200%_100%] animate-shimmer" />)}
          </div>
        ) : projects.length === 0 ? (
          <div className="mt-6 rounded-2xl border border-white/[0.06] px-6 py-14 text-center">
            <Icon name="image" className="mx-auto size-8 text-ivory-700" />
            <p className="mt-3 text-sm text-ivory-500">No restorations yet. Your projects will appear here.</p>
          </div>
        ) : (
          <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {projects.map((p) => <ProjectCard key={p.id} p={p} onDelete={() => remove(p)} />)}
          </div>
        )}
        <p className="mt-6 text-xs text-ivory-700">Projects are kept on the server for 72 hours, then deleted automatically.</p>
      </section>
    </div>
  )
}

function ProjectCard({ p, onDelete }: { p: Project; onDelete: () => void }) {
  const thumb = api.imageUrl(p, p.status === 'done' ? 'result_thumb' : 'thumb')
  return (
    <article className="group relative overflow-hidden rounded-2xl border border-white/[0.07] bg-ink-850 transition duration-300 hover:-translate-y-0.5 hover:border-gold-500/30">
      <a href={`#/p/${p.id}`} className="block">
        <div className="checker relative aspect-[4/5] overflow-hidden">
          <img src={thumb} alt="" loading="lazy" className="size-full object-cover transition duration-700 group-hover:scale-[1.03]" />
          <div className="absolute inset-0 bg-gradient-to-t from-ink-950/90 via-transparent to-transparent" />
          <StatusChip status={p.status} className="absolute left-3 top-3" />
        </div>
        <div className="absolute inset-x-0 bottom-0 p-4">
          <p className="truncate text-sm font-medium text-ivory-50" title={p.filename}>{p.filename}</p>
          <p className="mt-0.5 text-xs text-ivory-500">
            {p.info.width}×{p.info.height} · {formatBytes(p.info.size_bytes)} · {timeAgo(p.created_at)}
          </p>
        </div>
      </a>
      {!isBusy(p) && (
        <button
          onClick={onDelete}
          className="absolute right-3 top-3 grid size-8 place-items-center rounded-lg border border-white/10 bg-ink-950/70 text-ivory-300 opacity-0 backdrop-blur transition hover:text-rust-400 focus:opacity-100 group-hover:opacity-100"
          aria-label={`Delete ${p.filename}`}
        >
          <Icon name="trash" />
        </button>
      )}
    </article>
  )
}

function SectionTitle({ eyebrow, title }: { eyebrow: string; title: string }) {
  return (
    <div>
      <p className="eyebrow">{eyebrow}</p>
      <h2 className="mt-2 font-display text-3xl text-ivory-50">{title}</h2>
    </div>
  )
}
