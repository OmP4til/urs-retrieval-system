import styles from './MatchingExplainer.module.css'

/** A short, honest account of how matching decides two requirements are "the same". */
export function MatchingExplainer() {
  return (
    <details className={styles.explainer}>
      <summary className={styles.summary}>About semantic matching (meaning-based)</summary>

      <div className={styles.body}>
        <p>
          Matching compares what requirements <strong>mean</strong>, not just which words they
          share.
        </p>

        <ul>
          <li>
            <strong>Finds true matches.</strong> Different words, same meaning: “Provide
            certificates” matches “Supply documentation”.
          </li>
          <li>
            <strong>Avoids false matches.</strong> Same words, different meaning: “Metallic
            materials” does not match “Non-metallic materials”, and “System validation” does not
            match “Validation system”.
          </li>
        </ul>

        <ol>
          <li>
            <strong>Semantic embeddings</strong> turn each requirement into a representation of its
            meaning.
          </li>
          <li>
            <strong>Similarity</strong> measures how close two meanings are, on a scale where an
            unrelated pair scores about 0 and identical text scores 1.
          </li>
          <li>
            <strong>Validation</strong> catches look-alikes such as opposites and word-order
            changes.
          </li>
        </ol>

        <p className={styles.limit}>
          One known limit: numbers are not reasoned about. “6 bar” and “8 bar” score as similar even
          though they are different specifications, so check figures yourself.
        </p>
      </div>
    </details>
  )
}
