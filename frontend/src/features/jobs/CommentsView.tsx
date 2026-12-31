import type { CommentsResult } from '@/api'
import { Card, EmptyState, Metric, Notice } from '@/components/ui'
import { pluralize } from '@/lib/format'

import styles from './CommentsView.module.css'

/** The reviewers' comments found in a document (comments mode). Nothing was stored. */
export function CommentsView({ result }: { result: CommentsResult }) {
  if (result.commented_requirements.length === 0) {
    return (
      <EmptyState title="No comments found">
        This document has no reviewer comments, or they are not in a format this tool can read.
      </EmptyState>
    )
  }

  return (
    <Card title="Comments and responses">
      <div className={styles.note}>
        <Notice>
          Nothing was saved. To store this document’s requirements together with their comments,
          upload it again with <strong>Extract and store</strong> (or{' '}
          <strong>Extract and match</strong>).
        </Notice>
      </div>
      <div className={styles.metrics}>
        <Metric label="Commented requirements" value={result.commented_requirements.length} />
        <Metric label="Comments" value={result.total_comments} />
        <Metric label="Authors" value={result.authors.length} hint={result.authors.join(', ')} />
      </div>

      <ol className={styles.list}>
        {result.commented_requirements.map((item, index) => (
          <li key={index} className={styles.item}>
            <p className={styles.requirement}>{item.requirement_text}</p>
            <ul className={styles.comments}>
              {item.comments.map((comment, i) => (
                <li key={i}>
                  <strong>{comment.author}</strong>
                  <span className={styles.type}> · {comment.comment_type}</span>
                  <p>{comment.comment_text}</p>
                  {comment.from_picture ? (
                    <p className={styles.type}>Read from a picture, please check</p>
                  ) : null}
                </li>
              ))}
            </ul>
            <p className={styles.count}>{pluralize(item.comments.length, 'comment')}</p>
          </li>
        ))}
      </ol>
    </Card>
  )
}
