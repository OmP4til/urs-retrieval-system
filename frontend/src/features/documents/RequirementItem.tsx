import { memo } from 'react'

import type { Requirement } from '@/api'
import { PictureNote } from '@/components/pictures'
import { pluralize, truncate } from '@/lib/format'

import styles from './RequirementItem.module.css'

const SUMMARY_LENGTH = 140

/**
 * One requirement. Collapsed it is a line; opened it shows the full text and every comment.
 * Memoised so "Show more" draws only the rows it adds.
 */
export const RequirementItem = memo(function RequirementItem({
  requirement,
}: {
  requirement: Requirement
}) {
  const { comments } = requirement
  return (
    <details className={styles.item}>
      <summary className={styles.summary}>
        <span className={styles.text}>{truncate(requirement.text, SUMMARY_LENGTH)}</span>
        <span className={styles.tags}>
          <span className={styles.tag}>{requirement.category}</span>
          <span className={styles.tag}>{requirement.priority}</span>
          {comments.length > 0 ? (
            <span className={styles.commented}>{pluralize(comments.length, 'comment')}</span>
          ) : null}
        </span>
      </summary>

      <div className={styles.body}>
        <p className={styles.full}>{requirement.text}</p>
        <PictureNote
          picture={requirement.picture}
          text={requirement.text}
          subject={truncate(requirement.text, 80)}
        />
        {comments.length === 0 ? (
          <p className={styles.none}>No comments on this requirement.</p>
        ) : (
          <ul className={styles.comments}>
            {comments.map((comment, index) => (
              <li key={index} className={styles.comment}>
                <div>
                  <strong>{comment.author}</strong>
                  {comment.type ? <span className={styles.type}> · {comment.type}</span> : null}
                </div>
                <p>{comment.text}</p>
                <PictureNote
                  picture={comment.picture}
                  text={comment.text}
                  subject={truncate(comment.text, 80)}
                />
              </li>
            ))}
          </ul>
        )}
      </div>
    </details>
  )
})
