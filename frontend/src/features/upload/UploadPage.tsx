import { useNavigate } from 'react-router-dom'

import { ApiError, type UploadAccepted } from '@/api'
import { ButtonLink, Card, Notice } from '@/components/ui'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'

import { FilePreview } from './FilePreview'
import { MatchingExplainer } from './MatchingExplainer'
import { UploadForm, type UploadSubmission } from './UploadForm'
import styles from './UploadPage.module.css'
import { usePreviewSource } from './usePreviewSource'
import { useUploadDocument } from './useUploadDocument'

export function UploadPage() {
  useDocumentTitle('Upload')
  const navigate = useNavigate()
  const upload = useUploadDocument()
  const { source, choose } = usePreviewSource()

  function handleSubmit(submission: UploadSubmission) {
    upload.mutate(submission, {
      // A job to follow gets its own page, so a refresh or a shared link keeps working.
      onSuccess: (accepted) => {
        if (accepted.job_id !== null) void navigate(`/jobs/${accepted.job_id}`)
      },
    })
  }

  const serverError = upload.error
    ? upload.error instanceof ApiError
      ? upload.error.detail
      : 'The upload failed. Please try again.'
    : null

  const nothingToDo: UploadAccepted | null = upload.data?.job_id === null ? upload.data : null

  return (
    <div className={styles.layout}>
      <div className={styles.page}>
        <div>
          <h1>Upload a requirements document</h1>
          <p className={styles.lead}>
            Upload a User Requirement Specification. Its requirements are extracted, then checked
            against the master database and every document you have processed before, so only
            genuinely new requirements need a response.
          </p>
        </div>

        <Card>
          <UploadForm
            onSubmit={handleSubmit}
            isSubmitting={upload.isPending}
            serverError={serverError}
            onFileChange={choose}
          />
        </Card>

        <MatchingExplainer />

        {nothingToDo ? (
          <Notice tone="info">
            <p>{nothingToDo.message}</p>
            {nothingToDo.document_id !== null ? (
              <p className={styles.noticeAction}>
                <ButtonLink to={`/documents/${nothingToDo.document_id}`}>
                  View the stored document
                </ButtonLink>
              </p>
            ) : null}
          </Notice>
        ) : null}
      </div>

      <aside className={styles.preview} aria-label="Document preview">
        <FilePreview source={source} />
      </aside>
    </div>
  )
}
