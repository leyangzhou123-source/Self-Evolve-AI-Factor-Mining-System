# Workflow

The current project has one primary research loop.

1. Load market data and build a panel context.
2. Split years into rolling mining years and a non-overlapping final OOS window.
3. For each mining year, generate symbolic formulas from AI memory.
4. Test generated formulas on the next available one or two mining years.
5. Admit factors to `admitted_core` when forward absolute IC is above `0.01`.
6. Put factors on `watchlist` when forward absolute IC is between `0.005` and `0.01`.
7. Reject factors below `0.005` absolute IC or failed formula evaluation.
8. Update JSON memory deterministically, with AI limited to short include/exclude advice.
9. Report individual factor behavior over the final OOS window.

Correlation is measured and written to memory, but it is record-only in the current workflow.

