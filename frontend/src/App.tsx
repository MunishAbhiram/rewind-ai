import { BackendStatus } from './components/BackendStatus'
import { useHealth } from './lib/hooks'
import { useRoute } from './lib/router'
import Dashboard from './pages/Dashboard'
import Editor from './pages/Editor'

export default function App() {
  const route = useRoute()
  const { health, offline } = useHealth()

  return (
    <div className="flex min-h-full flex-col">
      <header className="sticky top-0 z-30 border-b border-white/[0.06] bg-ink-950/75 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-[1600px] items-center justify-between px-5 lg:px-8">
          <a href="#/" className="group flex items-center gap-3" aria-label="Rewind AI home">
            <Logo />
            <span className="font-display text-[22px] font-semibold tracking-[0.22em] text-ivory-50">
              REWIND <span className="text-gold-500 transition group-hover:text-gold-400">AI</span>
            </span>
          </a>
          <BackendStatus health={health} offline={offline} />
        </div>
      </header>

      <main className="flex-1">
        {route.page === 'editor'
          ? <Editor key={route.id} id={route.id} health={health} />
          : <Dashboard health={health} offline={offline} />}
      </main>
    </div>
  )
}

function Logo() {
  return (
    <svg viewBox="0 0 32 32" className="size-8" aria-hidden="true">
      <circle cx="16" cy="16" r="14.5" fill="none" stroke="currentColor" className="text-white/10" />
      <circle cx="16" cy="16" r="10" fill="none" stroke="#c9a45c" strokeWidth="1.6" />
      <path d="M16 10.5V16l3.6 2.6" fill="none" stroke="#efe6d2" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M6.5 9.5l-1-3.4 3.4.9" fill="none" stroke="#c9a45c" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}
