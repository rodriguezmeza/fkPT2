# Third-party source and provenance inventory

This is a source inventory, not a legal determination. The root MIT license
covers project-owned contributions; it does not replace upstream terms.

| Component | Source evidence and build role | Release action |
| --- | --- | --- |
| fkPT/MGPT-derived scientific implementation | Method references in `CITATION.bib`; fkPT regression revision `6354d80a05724ce2a8c47b88720b9377c47bbdfe`, MGPT fixture provenance in tests | Preserve attribution and establish the source license for copied material. Scientific citation alone is not a redistribution license. |
| GSL source tree and wrapper files | `addons/gsl/` contains GPL headers and upstream license files; default builds use `USEGSL=0`; sdist prunes this tree | Retain upstream notices if distributed. Review terms for GSL-enabled distributions separately. |
| Numerical Recipes-labelled routines | `general_libs/numrec.c`, `numrec.h`, `diffeqs.c`; `mathfns.c` explicitly labels Bessel functions as Numerical Recipes | Establish provenance/permission or replace affected implementations before certifying public redistribution rights. Similar algorithm names alone do not settle authorship or licensing. |
| NagBody / parameter utilities | Several `general_libs/` and `getparam/` headers retain author copyright notices | Preserve notices; reconcile old all-rights-reserved text with the intended root license. |
| CLASS / classy | Optional external dependency; `addons/class_spectrum` is an adapter | Record the upstream version and preserve its applicable notices when bundling/linking it. |
| Reference papers and survey products | Local `references/`, `work/`, `Output*/` are not release sources | Keep full papers, private chats, caches and downloaded datasets out of wheels/sdists unless separately authorized. Cite the survey releases used. |

The audit records this as an unresolved release-provenance gate. It does not
remove or change any existing license or claim that the scientific methods
are unlicensed. Public source validation can proceed while maintainers resolve
redistribution questions for release artifacts.
