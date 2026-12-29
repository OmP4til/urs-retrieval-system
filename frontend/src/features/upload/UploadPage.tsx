import { useNavigate } from 'react-router-dom'

import { ApiError, suggestCustomer, type UploadAccepted } from '@/api'
import { ButtonLink, Card, Notice, PageHeader } from '@/components/ui'
import { useDocumentTitle } from '@/hooks/useDocumentTitle'
import { useProfileOptions } from '@/hooks/useProfileOptions'

import { FilePreview } from './FilePreview'
import { MatchingExplainer } from './MatchingExplainer'
import { UploadForm, type UploadSubmission } from './UploadForm'
import styles from './UploadPage.module.css'
import { usePreviewSource } from './usePreviewSource'
import { useUploadDocument } from './useUploadDocument'

const STEPS = [
  { title: 'Upload', text: 'Choose a URS in Word or PDF.' },
  { title: 'Extract and match', text: 'Each requirement is read and looked up.' },
  { title: 'Review', text: 'Check the matches and write the rest.' },
] as const

export function UploadPage() {
  useDocumentTitle('Upload')
  const navigate = useNavigate()
  const upload = useUploadDocument()
  const { source, choose } = usePreviewSource()
  const options = useProfileOptions()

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
          <PageHeader
            title="Upload a requirements document"
            subtitle="Upload a User Requirement Specification. Its requirements are extracted, then checked against the master database and every document you have processed before, so only genuinely new requirements need a response."
          />
          <ol className={styles.steps} aria-label="How it works">
            {STEPS.map((step, index) => (
              <li key={step.title} className={styles.step}>
                <span className={styles.stepNumber} aria-hidden="true">
                  {index + 1}
                </span>
                <span>
                  <strong>{step.title}</strong>
                  <span className={styles.stepText}>{step.text}</span>
                </span>
              </li>
            ))}
          </ol>
        </div>

        <Card>
          <UploadForm
            onSubmit={handleSubmit}
            isSubmitting={upload.isPending}
            serverError={serverError}
            onFileChange={choose}
            options={options.data}
            findCustomer={suggestCustomer}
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
