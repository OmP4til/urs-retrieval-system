/**
 * Cache keys for server data, defined once. React Query matches keys by value, so
 * a typo here would silently split one cache entry into two.
 */
export const queryKeys = {
  session: ['session'] as const,
  health: ['health'] as const,
  documents: ['documents'] as const,
  profileOptions: ['profile-options'] as const,
  masterDatabase: ['master-database'] as const,
  requirements: (documentId: number, onlyCommented: boolean) =>
    ['documents', documentId, 'requirements', { onlyCommented }] as const,
  responses: (documentId: number) => ['documents', documentId, 'responses'] as const,
  feedback: (documentId: number) => ['documents', documentId, 'feedback'] as const,
  feedbackSummary: ['feedback-summary'] as const,
  wordExport: (documentId: number, style: string) =>
    ['documents', documentId, 'word-export', style] as const,
  responseHistory: (documentId: number, requirementId: number) =>
    ['documents', documentId, 'responses', requirementId, 'history'] as const,
  jobList: ['job-list'] as const,
  job: (jobId: number) => ['jobs', jobId] as const,
  jobResult: (jobId: number) => ['jobs', jobId, 'result'] as const,
}
