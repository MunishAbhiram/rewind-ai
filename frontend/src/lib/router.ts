// Tiny hash router: "#/" = dashboard, "#/p/<id>" = editor. Hash routing works on any static host.
import { useEffect, useState } from 'react'

export type Route = { page: 'dashboard' } | { page: 'editor'; id: string }

function parse(hash: string): Route {
  const m = hash.match(/^#\/p\/([0-9a-f]{32})$/)
  return m ? { page: 'editor', id: m[1] } : { page: 'dashboard' }
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parse(window.location.hash))
  useEffect(() => {
    const on = () => {
      setRoute(parse(window.location.hash))
      window.scrollTo({ top: 0 })
    }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return route
}

export const navigate = (to: string) => {
  window.location.hash = to
}
