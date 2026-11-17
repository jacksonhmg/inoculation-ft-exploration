<!-- lab-generated: official record view -->
# Finish unstarted extension staging on its owned instance

2026-11-17 · Current

## Decision

Use the native upload_job with bundle transfer bounded by the already frozen 600-second staging window and original instance deadline; retain failed launch log and all ownership checks.

## Rationale

The native source-bundle upload had a separate hardcoded 120-second timeout although transfer preflight estimated 169 seconds. Lambda boot consumed most of the separate 480-second launch loop. Inspection confirms only partial source files, no spec/runtime/start script or execution_requested. The same-instance setup repair launches no second GPU and changes no scientific inputs or budgets.

## Evidence

- [Learning-rate branches from a common full-FT update 32](../../experiments/lr-branching/README.md)
