import { DEFAULT_OPTIONS, type RestoreOptions } from './api'

export interface Tool {
  key: string
  title: string
  icon: string
  model: string
  blurb: string
  options: RestoreOptions
}

const off = { auto_detect: false, inpaint: false, tone: false, faces: false, enhance: false, colorize: false }

// "Quick access" tools on the dashboard: each is just a starting set of options for the editor.
export const TOOLS: Tool[] = [
  { key: 'full', title: 'Full restoration', icon: 'sparkle', model: 'Automatic pipeline',
    blurb: 'Repairs damage, fading, faces and detail in one pass.', options: { ...DEFAULT_OPTIONS } },
  { key: 'repair', title: 'Damage repair', icon: 'bandage', model: 'BOPBTL + LaMa',
    blurb: 'Finds scratches and dust and reconstructs what is missing.',
    options: { ...DEFAULT_OPTIONS, ...off, auto_detect: true, inpaint: true } },
  { key: 'faces', title: 'Face restoration', icon: 'face', model: 'GFPGAN v1.4',
    blurb: 'Recovers clarity in eyes, skin and expressions.',
    options: { ...DEFAULT_OPTIONS, ...off, faces: true } },
  { key: 'enhance', title: 'Enhance & upscale', icon: 'enhance', model: 'Real-ESRGAN',
    blurb: 'Removes grain and doubles the resolution.',
    options: { ...DEFAULT_OPTIONS, ...off, enhance: true } },
  { key: 'colorize', title: 'Colorize', icon: 'palette', model: 'DDColor',
    blurb: 'Gives black-and-white photographs plausible colour.',
    options: { ...DEFAULT_OPTIONS, colorize: true } },
]

const KEY = (id: string) => `rewind:preset:${id}`
export const savePreset = (id: string, o: RestoreOptions) => sessionStorage.setItem(KEY(id), JSON.stringify(o))
export function takePreset(id: string): RestoreOptions | null {
  const raw = sessionStorage.getItem(KEY(id))
  if (!raw) return null
  try {
    return { ...DEFAULT_OPTIONS, ...JSON.parse(raw) }
  } catch {
    return null
  }
}
