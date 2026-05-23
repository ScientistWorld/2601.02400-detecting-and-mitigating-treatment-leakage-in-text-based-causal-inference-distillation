# Problem Definition

## Research Question

Text documents are often used as proxies for unobserved confounders in causal
inference. The benchmark problem is to use documents that contain useful
confounder information while avoiding bias from document content that is
directly informative about treatment status or post-treatment response.

Given observed covariates, a binary treatment, an outcome, and a document for
each unit, produce causal effect estimates that are close to the known ground
truth in a simulation where both confounding information and treatment-related
information are present in the text.

## Why It Matters

If text used as a confounder proxy also encodes treatment status, adjusting for
that text can create post-treatment bias. Ignoring the text is also inadequate
when it contains information about an otherwise unobserved confounder. A useful
solution must therefore preserve information relevant to confounding while
limiting treatment-leakage bias.

## Success Criteria

A successful method should:

1. Reduce absolute causal-effect bias relative to using all text without
   leakage handling.
2. Improve over the no-text baseline, showing that the document still carries
   useful confounder information.
3. Avoid reducing bias only by making estimates unstable; variability and RMSE
   are scored alongside bias.
4. Expose enough behavior across method settings for researchers to see when
   under-handling or over-handling leakage becomes harmful.
