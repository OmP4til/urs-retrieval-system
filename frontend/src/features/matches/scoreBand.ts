export interface ScoreBand {
  label: 'Good match' | 'Likely match' | 'Please check'
  tone: 'good' | 'likely' | 'check'
}

/**
 * Words for a similarity score, to say how closely to read the match. It changes nothing about
 * which rows are matched: that is decided on the server.
 */
export function scoreBand(value: number): ScoreBand {
  if (value >= 0.85) return { label: 'Good match', tone: 'good' }
  if (value >= 0.7) return { label: 'Likely match', tone: 'likely' }
  return { label: 'Please check', tone: 'check' }
}
