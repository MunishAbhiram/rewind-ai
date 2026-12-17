// Minimal line icons (24px grid, 1.5 stroke) so the UI needs no icon library.
const PATHS: Record<string, string> = {
  upload: 'M12 16V4m0 0l-4 4m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2',
  sparkle: 'M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16z',
  bandage: 'M4.5 13.5l6-6a3.5 3.5 0 015 5l-6 6a3.5 3.5 0 01-5-5zM9 9l6 6M11 12h.01M12 11h.01M12 13h.01M13 12h.01',
  face: 'M12 21a9 9 0 100-18 9 9 0 000 18zM9 10h.01M15 10h.01M8.5 14.5a4.5 4.5 0 007 0',
  enhance: 'M3 3h7v7H3zM14 14h7v7h-7zM14 3l7 7M21 3h-7v7M10 21H3v-7',
  palette: 'M12 21a9 9 0 110-18c5 0 9 3.6 9 8 0 2.8-2.2 4-4.5 4H15a2 2 0 00-1.5 3.3A1.6 1.6 0 0112 21zM7.5 11h.01M10 7.5h.01M14.5 7.5h.01M17 11h.01',
  back: 'M15 18l-6-6 6-6',
  download: 'M12 4v12m0 0l-4-4m4 4l4-4M4 20h16',
  refresh: 'M4 4v6h6M20 20v-6h-6M5.6 15a7 7 0 0011.9 2.5L20 14M4 10l2.5-3.5A7 7 0 0118.4 9',
  reset: 'M3 12a9 9 0 109-9 9.7 9.7 0 00-6.7 2.8L3 8M3 3v5h5',
  trash: 'M4 7h16M10 11v6M14 11v6M5 7l1 12a2 2 0 002 2h8a2 2 0 002-2l1-12M9 7V4h6v3',
  zoomIn: 'M11 19a8 8 0 100-16 8 8 0 000 16zM21 21l-4.3-4.3M11 8v6M8 11h6',
  zoomOut: 'M11 19a8 8 0 100-16 8 8 0 000 16zM21 21l-4.3-4.3M8 11h6',
  fit: 'M4 9V5a1 1 0 011-1h4M15 4h4a1 1 0 011 1v4M20 15v4a1 1 0 01-1 1h-4M9 20H5a1 1 0 01-1-1v-4',
  brush: 'M9.5 14.5L19 5a2.1 2.1 0 013 3l-9.5 9.5M9.5 14.5c-2 0-4 1.5-4 4 0 1-.8 1.5-1.5 1.5 1 1 2.5 1.5 4 1.5 3 0 5-2 5-4.5M9.5 14.5l3 3',
  eraser: 'M8 20h12M5.5 14.5l8-8a2 2 0 012.8 0l2.2 2.2a2 2 0 010 2.8L11 19H8l-2.5-2.5a1.8 1.8 0 010-2z',
  check: 'M5 12.5l4.5 4.5L19 7',
  x: 'M6 6l12 12M18 6L6 18',
  dash: 'M7 12h10',
  info: 'M12 21a9 9 0 100-18 9 9 0 000 18zM12 11v5M12 8h.01',
  alert: 'M12 9v4M12 17h.01M10.3 3.9L2.4 18a2 2 0 001.7 3h15.8a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z',
  image: 'M4 5h16v14H4zM4 15l4.5-4.5a1.5 1.5 0 012 0L16 16M14 14l1.5-1.5a1.5 1.5 0 012 0L20 15M15 9h.01',
  layers: 'M12 3l9 5-9 5-9-5 9-5zM3 13l9 5 9-5',
}

export function Icon({ name, className = 'size-4', strokeWidth = 1.5 }: { name: keyof typeof PATHS | string; className?: string; strokeWidth?: number }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={strokeWidth}
      strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden="true">
      <path d={PATHS[name] ?? ''} />
    </svg>
  )
}

export function Spinner({ className = 'size-4' }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={`${className} animate-spin`} aria-hidden="true">
      <circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" strokeOpacity="0.2" strokeWidth="2" />
      <path d="M21 12a9 9 0 00-9-9" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  )
}
