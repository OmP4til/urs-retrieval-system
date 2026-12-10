import type { ResponseVersion } from '@/api'

/** Saves by the same person closer together than this count as one burst of writing. */
export const BURST_WINDOW_MS = 2 * 60 * 1000

export interface VersionGroup {
  /** The newest version in the group: what the person ended up with. */
  latest: ResponseVersion
  /** Every version in the group, newest first. */
  versions: ResponseVersion[]
}

/**
 * Fold a history into one entry per burst of writing.
 *
 * A response saves whenever its author pauses, so one answer written over a minute leaves
 * several versions. Showing each buries the one that matters: the text that was there
 * before someone *else* changed it. Consecutive versions by the same named author, each
 * within `windowMs` of the next, are folded into one group; the history itself keeps them all.
 *
 * Versions with no author are never folded: nothing says they are the same person, and
 * hiding someone's text behind another's would defeat the point.
 *
 * \`versions\` is newest first, as the server returns it; so is the result.
 */
export function groupVersions(
  versions: readonly ResponseVersion[],
  windowMs: number = BURST_WINDOW_MS,
): VersionGroup[] {
  const groups: VersionGroup[] = []

  for (const version of versions) {
    const group = groups.at(-1)
    const previous = group?.versions.at(-1)

    const sameBurst =
      group !== undefined &&
      previous !== undefined &&
      version.author !== null &&
      version.author === previous.author &&
      Math.abs(Date.parse(previous.saved_at) - Date.parse(version.saved_at)) <= windowMs

    if (sameBurst) group.versions.push(version)
    else groups.push({ latest: version, versions: [version] })
  }

  return groups
}
