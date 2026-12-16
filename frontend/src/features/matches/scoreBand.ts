export interface ScoreBand {
  label: 'Strong' | 'Fair' | 'Check'
  tone: 'strong' | 'fair' | 'check'
}

/**
 * A word for a similarity score, to say how closely to read the match. It changes nothing about
 * which rows are matched: that is decided on the server.
 */
export function scoreBand(value: number): ScoreBand {
  if (value >= 0.85) return { label: 'Strong', tone: 'strong' }
  if (value >= 0.7) return { label: 'Fair', tone: 'fair' }
  return { label: 'Check', tone: 'check' }
}
