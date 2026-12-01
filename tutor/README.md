# fkPT2 tutor context

The executable starts `scripts/ai_tutor.py` with `options=AI-tutor`.
It searches the current source documentation and recursive README files,
the shared parameter definitions, reference PDFs when a text extractor is
available, and local discussion history. See [the guide](../docs/ai_tutor.rst).

Add reviewed project discussion notes as Markdown under `tutor/notes/`.
These are explicitly historical evidence and receive less retrieval weight
than current documentation. Give the chat title, review date, decisions,
and current documentation that verifies each technical claim.

Personal chat exports and saved conversations belong in
`.fkpt2-tutor/chats/`, which Git ignores. Do not put personal transcripts
under `tutor/notes/`. Import JSON exports or Markdown/text transcripts with
`--import-chat PATH`. The tutor has no account or chat-history credentials;
later conversations need another import. Raw exports are never included in
source distributions.

Current coverage includes the internal power pipeline, OpenMP concurrency,
emulator/MCMC validation. Local audit report sources are indexed only when
present in the checkout; public packages exclude them. Citation queries
prioritize `docs/references.rst`: fkPT for fkPT, MGPT for MGPT-derived addons,
and both for combined use. Root CFF/BibTeX metadata ships with pip installations.
Hidden virtual environments are excluded from document discovery. Use
`--no-chats` for a reproducible public-documentation-only query.
