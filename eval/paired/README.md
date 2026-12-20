# Paired validation experiments

Run from the repository root on a CUDA host with BIDMC under data/raw/bidmc.
Install the ml, eval, api and dev extras. Configure LLM settings via environment
for search, diagnose, reference and overfit. No test partition is evaluated.

1. python -m eval.paired.pool
2. python -m eval.paired.search
3. python -m eval.paired.faults
4. python -m eval.paired.intervene
5. python -m eval.paired.diagnose
6. python -m eval.paired.reference
7. python -m eval.paired.overfit
8. python -m eval.paired.audit

Use separate processes. Keep runs/paired_v1, runs/reference and runs/overfit
together when resuming. Use a fresh working directory for a new replication.
The first five seeds use a frozen pool. The second five use new baseline models
and the same validation subjects. Reference includes the clean observation from
the same windows, an optimistic control. The 20-step fit condition is degradation,
not verified overfitting. The 100-step control fixes BN statistics and disables
dropout while updating weights. Audit changes rule ordering after inspection.
The simulated worker tests are separate from CUDA training. No LLM calls are
needed for the audit. Invalid decisions in diagnosis are scored as no change
using labels. This does not simulate unrestricted deployment.

## P2 sequential diagnosis

Use the same five reference checkpoints. Set LLM_API_KEY, LLM_BASE_URL and
LLM_MODEL_ID in the ignored .env. LLM_DISABLE_THINKING=1 opts into the
provider-specific disabled thinking flag. Do not set it for incompatible providers.

1. python -m eval.paired.challenge
2. python -m eval.paired.batch
3. python -c "from eval.paired.challenge import prepare; prepare(True)"
4. python -m eval.paired.p2_summary

Outputs are under runs/challenge_lab. Each run reuses existing files, so use
a separate directory when changing models. The pool contains all 48 combinations
per condition. Tool access exposes only early results for accepted probes.
The healthy reference uses matching validation windows. The stale training
curve is synthetic. Rolling back to the unchanged checkpoint has no effect.
The greedy rule knows the possible frequencies and tries 14 Hz first. A group
correction uses only the early difference from the reference. The chosen
correction is carried forward unchanged. Overall scoring counts all sessions,
including repeated or null proposals. Also report the subset with three
distinct proposals from each method. The extra time check uses ten later
labeled windows, skips one and evaluates the remaining 48. Never use it to
select settings for the primary result. No test participants enter this study.
