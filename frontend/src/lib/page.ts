/** Load the start page afresh. Everything held in memory goes: the cache, open connections. */
export function startAgain(): void {
  window.location.assign('/')
}
