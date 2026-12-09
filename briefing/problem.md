# Problem Definition

## Research Question

Text documents are often used as proxies for an unobserved confounder in causal
inference. The same documents can also carry content that reflects the
treatment itself (for example, language anticipating or describing the
intervention). Adjusting for such content conditions on information
downstream of treatment and biases the effect estimate. Ignoring the text
instead leaves the unobserved confounder unadjusted.

Given, for every unit, observed covariates `X`, a binary treatment `T`, an
outcome `Y` and a document, estimate the average treatment effect (ATE) of `T`
on `Y` as accurately as possible.

## Setting

- Each dataset ("batch") is one simulated observational study. Its units have
  three numeric covariates, a hidden binary confounder that affects both
  treatment and outcome, a treatment, an outcome, and a document of 20
  paragraphs of word ids.
- A paragraph is about one of three things: the hidden confounder, the unit's
  treatment status, or unrelated background. Paragraph labels are not
  observed.
- The researcher also receives a small set of example passages known to be
  treatment-related, as a domain expert might supply.
- The treatment effect is constant within a batch. Effect size, confounding
  strength and its direction differ from study to study. Each study is
  observed through several independent replicate batches.

## Why It Matters

Neither obvious strategy works:

- Adjusting for all of the text lets the treatment-related content dominate
  the treatment model. This biases the estimate (post-treatment bias).
- Ignoring the text leaves the confounder's bias in full.

A useful method keeps the confounder information that the text carries while
not adjusting for its treatment information.

## Success Criteria

On hidden studies that the method never sees, a successful method:

1. has low systematic error (bias) of the ATE estimate within each study;
2. stays stable across replicate datasets of the same study (sd), so a lower
   bias does not come from unstable estimates;
3. has low overall error (rmse);
4. clearly beats both reference strategies: adjusting for covariates only, and
   adjusting for covariates plus all of the text.

These must hold in the setting that matches the original study design, and in
a setting where the amount and strength of treatment-related and
confounder-related text varies across studies and samples are smaller.
