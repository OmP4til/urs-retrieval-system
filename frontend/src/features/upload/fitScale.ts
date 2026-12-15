/**
 * How much to shrink a drawn Word page so all of it shows in the panel.
 *
 * Never above 1: a page is not blown up to fill a wide panel, only brought down to fit a narrow
 * one. A panel or page of no measurable width (not on screen yet) leaves it at full size.
 */
export function fitScale(pageWidth: number, sideSpace: number, available: number): number {
  const needed = pageWidth + sideSpace
  if (!(needed > 0) || !(available > 0)) return 1
  return Math.min(1, available / needed)
}

const PIXELS_PER_UNIT: Record<string, number> = {
  px: 1,
  pt: 96 / 72,
  pc: 16,
  in: 96,
  cm: 96 / 2.54,
  mm: 96 / 25.4,
}

/**
 * A CSS length as pixels. docx-preview writes a page's width in points ("595.45pt"), so reading it
 * as pixels made the page look a third narrower than it is and the fit fell short. Anything that is
 * not a plain length in one of these units (a percentage, "auto", nothing) comes back as 0.
 */
export function lengthToPixels(length: string | null | undefined): number {
  const match = /^\s*(-?\d*\.?\d+)\s*([a-z]*)\s*$/i.exec(length ?? '')
  if (!match) return 0
  const unit = (match[2] ?? '').toLowerCase() || 'px'
  const perUnit = PIXELS_PER_UNIT[unit]
  return perUnit === undefined ? 0 : parseFloat(match[1] ?? '0') * perUnit
}
