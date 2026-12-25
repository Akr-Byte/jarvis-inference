# Budget enforcement limits

Jarvis Inference enforces budgets as **best-effort gateway controls**, not
provider-side hard caps.

## What is enforced

- `constraints.max_cost_usd` (per request): request is rejected before execution
  when the estimated cost is known and exceeds the cap.
- Tenant budget (`INFERENCE_TENANT_BUDGET_USD`): estimated cost is reserved
  before execution; reservation is rejected when it would exceed remaining budget.
- Unknown pricing: when a budget/cap applies and pricing is unknown, the request
  is rejected (`COST_ESTIMATE_UNAVAILABLE`) rather than treated as free.
- Post-execution reconciliation: actual/estimated billed cost is settled after
  execution; if actual cost exceeds `max_cost_usd`, the job is marked failed
  (`COST_LIMIT_EXCEEDED`).

## Cost states

- **estimated**: pre-execution estimate used for admission/reservation.
- **reserved**: tenant budget held during execution.
- **actual/billed**: post-execution reconciled value (provider usage when
  available; estimate fallback when usage is unavailable).

## Limitations (important)

- The gateway cannot force an upstream provider to stop mid-generation at an
  exact USD amount unless that provider exposes enforceable hard controls.
- If provider usage is missing/delayed, reconciliation falls back to estimate.
- Concurrent requests are protected by reservation (shared-store atomic path or
  in-process lock); multi-process deployments should use shared store for
  authoritative tenant budget state.
- Local providers are treated as zero-cost unless explicit pricing is configured.

Do not claim a hard financial guarantee where provider-side enforcement is absent.
