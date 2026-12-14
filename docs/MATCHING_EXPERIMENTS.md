# Matching experiments

What was tried to improve matching, measured on the stored requirements (3,380 rows, 8 documents,
December 2026), and what came of it. Re-run with `scripts/diagnose_matching.py`. There were no
reviewer verdicts yet, so "better" below was judged by reading the cases, not by labels; once
`match_feedback` has verdicts, repeat these against them before changing anything.

## Requirement IDs ("UR_FR-79 - ...")

36% of stored requirements start with an ID that belongs to one customer's template. The same
requirement in another URS carries a different one.

* **Changed:** the "same numbers and flip-words" check (`utils.feedback.same_facts`) now ignores a
  leading ID (`utils.similarity.strip_requirement_id`). Before, the digits of the ID counted as
  numbers and 15 of 46 pairs that differ only by ID failed the check, so a reviewer's verdict could
  not carry over to the same requirement in another URS.
* **Not changed:** the ID is still embedded. Pairs differing only by ID already scored a mean of 0.97
  (calibrated); removing it gives 0.99. Doing so would mean re-embedding 1,204 rows of the shared
  database for a small gain.
* The ID pattern is strict on purpose (capital letters, an underscore group, a number, then a
  space). "Class 100 - ...", "ISO-9001 - ..." and "GAMP 5 - ..." keep their numbers.

## Word-level search beside the vectors (hybrid)

Reordering the vector search's top 30 candidates by vector rank and word coverage together:

* changed the best match for 11 of 603, 9 of 723, 30 of 1,134, 27 of 365 and 27 of 331 requirements
  (five largest documents), but only **6 of 3,157 involved a match at or above 0.60**, the only ones
  a reviewer sees. Acceptance counts did not move.
* A search for rows the vector search left out entirely found 2 in 3,327 queries, neither better.
* **Not adopted.** Of the changes read by hand, about half were clear wins ("Pellets shall be dried
  properly", "Machine shall display alarm") and about half were queries too garbled for either answer
  to be good.
* BM25 was tried first and abandoned: it favours short rows, and picked "Machine shall Stop
  Immediately" over a longer row holding the whole requirement.

## Preferring a candidate that agrees on numbers and flip-words

**Tried and rejected.** It fires on a stray "not" in a heading ("Air flow not in limit") and chose a
worse row over one containing the whole requirement. The check is right for deciding whether a
verdict carries over, where it only ever says no.

## Heading prefix before embedding

Not needed: table-style URS files already carry the heading in the requirement text ("UR_FR-79 - Steam
and chilled water inlet - ..."). `source_context` in the metadata is not a reliable heading ("39 List
of Appendix:"). Section numbers are deliberately stripped before embedding (`utils/similarity.py`),
for the same reason as IDs.

## Not tried

* A cross-encoder reranker: another model to download and hold in memory, and no labels to show it helps.
* LLM-written context per requirement (Anthropic's "contextual retrieval"): sends customer documents
  to an outside service, and requirements are short, self-contained sentences.
