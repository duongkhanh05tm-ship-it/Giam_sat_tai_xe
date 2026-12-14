---
name: clean-code-engineering
description: Apply clean-code, architecture, reuse-first, and quality-gate discipline to code you write or review. Use for writing, refactoring, or reviewing code. Do NOT use for creative writing, content, docs-only edits, throwaway snippets.
---

# clean-code-engineering

## Purpose

A generic, long-lived skill for many projects.
It keeps code simple,
reusable, reviewable,
and stops AI slop
before it lands.
Stacks: Java Spring Boot, React,
Vite, MySQL, Konva/Canvas 2D, REST.
Never forces a migration (JS to TS);
never assumes Next.js,
Tailwind, Modulith,
microservices.

## Rule scale

Every rule has one
of three levels;
the level is part of it.

- **MUST** — violation blocks the work;
  fix before finishing.
- **SHOULD** — recommended; a violation needs
  a one-line reason for the reviewer.
- **EXCEPTION** — allowed with a stated reason.
  Examples:
  a repository interface at first implementation
  (isolates storage);
  a small module with 1–2 layers, not a full stack;
  generated, test-table, config code exempt
  from size signals.

MUST is reserved for correctness, security,
data integrity, regression prevention, resource
lifecycle, clear-consequence boundary violations,
and scope violations. Everything else is SHOULD.

## MUST rules

### Architecture

- Dependencies point inward;
  business logic never imports web or servlet types.
  JPA annotations on entities are fine.
- MUST NOT introduce new circular dependencies.
- MUST NOT reach into another module's internals.
  Direct import is the default: import the specific
  module by its path. A feature's public API is the
  modules or entry points it allows others to use;
  it does not require an `index` file.
  Use a barrel re-export only for a small, stable
  public surface. Do not ban deep imports outright;
  restrict only private implementation or a defined
  internal boundary. Do not create an `index` file
  for every feature.
- MUST NOT split into microservices
  or move many files at once
  without a separate, approved decision.

### Reuse First

- One canonical owner per business rule;
  never two copies of the same rule.

### Clean Code

- MUST NOT swallow errors, return hardcoded "success",
  or hide failure silently.
- MUST NOT invent an API or library call;
  check first.

### Anti-Bloat

- MUST NOT generate a Markdown report unless asked.
- MUST NOT keep two implementations
  of one behaviour.
- MUST NOT delete code on an "unused" report alone.
  Check dynamic imports, reflection,
  framework conventions, runtime usage.

### Performance First

- When optimizing an existing system, measure
  the bottleneck first. Reasonable design up
  front (an index, pagination, resource limits)
  needs no benchmark.
- Every cache MUST have an owner, a size bound,
  and an invalidation rule; stale or unbounded
  data is a defect.
- MUST NOT present an estimate as a measured
  result. Label a performance-improvement claim
  (before/after evidence) MEASURED, ESTIMATED,
  or NOT_VERIFIED; never claim an improvement
  without measuring it.

### Security

- MUST NOT hardcode secrets, tokens, or passwords.
- MUST NOT put secrets in logs, errors, or output.
- MUST NOT disable auth, authorization,
  or validation for a quick fix.
- MUST NOT weaken a quality gate
  to push things through.
- MUST NOT call billing or paid services
  as a side effect of a change.
- MUST NOT change business data
  while only testing the UI.
- MUST NOT add unaudited external scripts
  or dependencies.

## SHOULD rules

A SHOULD violation needs a one-line reason
for the reviewer; it never blocks on its own.
SHOULD covers naming, readability, organization,
style, and architecture heuristics.

### Architecture

- Organize by feature or domain,
  not by technical type.
  Example: `features/orders/` holds one feature.
- Shared code serves at least two features;
  no junk `shared/` or `utils/` catch-all.
- Do not force every module into one shape.

### Reuse First

- Before writing new code, search for existing
  components, hooks, services, utilities.
- Reuse what exists; extend safely
  if it almost fits; write new only
  when nothing fits.
- Do not copy-paste and rename a business rule;
  extract it. Share code only when it is the same
  rule with the same reason to change. Code that
  merely looks alike for independent needs stays
  separate; no generic framework for a few cases.

### Clean Code

- Names are consistent
  and say what the thing does.
- Logic stays readable: early return,
  flat flow; no deep nesting or clever tricks.
- No magic numbers
  or unexplained literals.
- No commented-out code, fake TODOs,
  or comments restating the code.
- Keep comments explaining an algorithm,
  security reason, business rule, compat constraint.

### Anti-Bloat

- No temp, backup, or scratch files
  in source.
- No wrapper, helper, interface,
  or adapter adding a layer with no capability.
- No dependency when an existing
  library suffices.
- No speculative abstraction
  before a second caller.
  Ask what it enables that is impossible without it;
  if nothing, skip it.

### Anti AI Slop UI (details: references/ui-simplicity.md)

- Prefer the plain, standard control over a custom one.
- One screen, one primary action;
  remove competing buttons.
- Use default spacing and typography
  before inventing a variant.
- No decorative animation, gradient, icon
  that adds no meaning.
- Every label says what its control does
  in plain words.

### Performance First

- Prefer the cheapest fix removing
  the measured bottleneck.
- Do not add a cache, memo, or concurrency to an
  existing system without a reason tied to a measured
  problem (see performance.md).

## Workflow

Follow these steps
for non-trivial changes.
Small tasks may use DISCOVER → IMPLEMENT → VERIFY.
No bureaucracy; the steps prevent rework,
not paperwork.

### DISCOVER

- Read the surrounding code before changing it.
- Search for code that already solves the problem.
- Identify the feature boundary and files touched.
- Note pre-existing problems; do not fix
  unrelated ones silently.

### PLAN

- State the smallest change solving the problem.
- Name the files to touch and the proving tests.
- If a bug is reproducible by a test,
  plan that test first.
- Record assumptions with a way to check them.

### IMPLEMENT

- Make the smallest change satisfying the plan.
- Keep the change separate from refactoring
  and features.
- Follow the MUST rules above as you write,
  not after.
- Reuse existing code; do not duplicate
  to save time.

### VERIFY

- Run build, type check, lint, tests;
  commands in `references/checks.md`.
- For an important bugfix with an existing test setup,
  a regression test is MUST: RED → GREEN. With no test
  setup, write down how to reproduce the bug, check
  before and after by hand, and add no framework for a
  small fix. Other changes: tests are SHOULD, not forced
  TDD. Never say "tested" after only reading code.
- Coverage (e.g. 80%) is a reference only,
  never a hard gate.
- No hard line-count limit; length is
  a review signal, not a gate.
- Re-read the diff as a reviewer;
  check every changed line.

### CLEANUP

- Remove temp files, debug output,
  commented-out code.
- Make sure no unrequested file was created.
- Leave the tree ready for the next change.

## Quality gates

Every finished change
gets one verdict.

- **BLOCK** — a MUST rule is violated, or a critical
  security, correctness, or data-loss problem.
  Example: a new circular dependency;
  a hardcoded secret; a swallowed error.
- **WARNING** — a SHOULD rule is violated without a stated reason,
  or a real non-blocking issue exists.
  Fix it or record the reason.
  Example: small duplicated logic, clearly temporary;
  a missing low-risk test.
- **PASS** — no MUST violation, and every SHOULD violation
  has a stated reason.
  Zero findings is valid; do not invent findings.

Pre-existing issues outside scope are WARNING at most,
except a serious security hole, data-loss or corruption
risk, leaked credential, or irreversible destructive
behaviour: report that at once with evidence and
severity, but do not widen scope to fix it.
Baseline plus ratchet: new code must not worsen things;
old issues improve gradually.
Never demand a codebase-wide refactor for one change.

## References

Open a reference only when its topic comes up.
One primary source per topic;
detail lives there, rules here.

| Reference | What it covers, and when to open it |
|---|---|
| `references/architecture.md` | Feature layout, dependency direction, boundaries; for structuring. |
| `references/review-gate.md` | Severity, verdicts, pre-report checks, false positives; for reviews. |
| `references/java-spring.md` | Spring Boot patterns, JPA, backend structure; for backend Java. |
| `references/react-vite.md` | React performance, composition, Vite; for frontend code. |
| `references/konva-canvas.md` | Konva/Canvas 2D rendering discipline; for canvas code. |
| `references/sql-mysql.md` | MySQL schema, indexes, EXPLAIN-first; for SQL tuning. |
| `references/css-and-deps.md` | CSS conflicts, dependencies, dead code; for styling and deps. |
| `references/ui-simplicity.md` | Full anti-slop UI rules; for UI changes. |
| `references/performance.md` | Measuring first, caching, rendering, DB perf; for perf questions. |
| `references/checks.md` | Automated checks and CI gates; for verification. |

---

*Sources (paraphrased): clean-code-guard (amElnagdy, MIT), code-architecture (curiositech, MIT), ECC (affaan-m, MIT), Vercel react-best-practices (MIT as declared by the repo), superpowers (obra, MIT), PlanetScale database-skills `mysql` (MIT, own LICENSE; the claude-plugin root is Apache 2.0), JayRHa sql-optimizer (MIT). BMad: ideas only. No source text is copied at length.*
