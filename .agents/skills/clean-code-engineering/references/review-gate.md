# Review Gate

> The review gate is the last check before a change is considered done.
> It runs on the diff — what actually changed — not on the whole codebase,
> and not on the author's intentions. Its job is to catch real defects
> cheaply, not to prove that reviewing happened.

## 1. The three gates

Every finding lands in exactly one gate. The gate, not the reviewer's
enthusiasm, decides the verdict.

**Tiering.** BLOCK is for MUST violations only — correctness, security,
data integrity, regression prevention, resource lifecycle, and boundary
or scope violations with a clear consequence. SHOULD violations —
naming, readability, component organization, CSS conventions, style
preferences, architecture heuristics — are WARNING at most, never BLOCK.

### BLOCK

A BLOCK finding stops the change. It must be fixed before the work is
done. A change with any unresolved BLOCK finding is not finished,
however small the rest of the diff is.

BLOCK means one of these:

- **Security flaw.** A hardcoded credential or secret, an injection
  point (SQL, command, template, path), unvalidated input reaching a
  privileged operation, a bypassable auth check, sensitive data leaked
  to a log or error response, or a newly introduced dependency with a
  known critical vulnerability.
- **Serious regression.** Behaviour that used to work and now does not
  in a path the change touches — e.g. a total that no longer includes
  tax after a pricing refactor, or a list endpoint that now returns
  every row instead of one page.
- **Data loss or corruption.** A migration that drops a column with no
  migration path, a delete without its former guard, a write that
  overwrites a field the caller still needs, or a cache serving stale
  data as fresh.
- **A NEW circular dependency.** A module, package, or layer that now depends on something that depends on it, where no cycle existed before. Pre-existing cycles are a WARNING (see §7), never a BLOCK for an unrelated change.
- **Duplicated business logic that produces wrong results.** Two copies of the same rule that can now disagree — e.g. a discount calculated one way in the service and another way in the report, so the two totals differ for the same order.
- **A directly-related test failure.** A test covering the changed behaviour now fails, or a test was deleted or weakened to make the change pass without a stated reason.
- **A fake PASS report.** A verification claim that was not actually run, a test that asserts nothing, or a check whose result was invented. Claiming a pass that did not happen is itself a BLOCK.
- **A confirmed resource or memory leak.** A file, socket, connection, or pool handle taken without a guaranteed release path (including on the exception path), or growth that is confirmed (retained memory keeps rising across repeated identical operations) or provably unbounded on a long-lived path. A *suspected* leak, or one heap increase, is a WARNING or a question, not a BLOCK (§10).

### WARNING

A WARNING finding should be fixed, or recorded with a reason. It does
not stop the change on its own, but it must not be silently ignored.

WARNING means one of these:

- **A significant complexity increase.** A branch or interaction now
  hard to follow or test, with no simpler shape available in this
  change. Judge complexity by structure — nesting, branching, hidden
  state — not by line count.
- **A multi-responsibility file or module.** A unit now doing two
  unrelated jobs (e.g. formatting output and deciding prices), so a
  future change to one risks breaking the other.
- **A new dependency without a convincing reason.** A library, service, or framework added when the standard library, an existing dependency, or a small amount of local code would do. "It was convenient" is not a reason; "it handles a case we cannot safely implement ourselves" is.
- **Unmeasured performance.** A change that plausibly makes a hot path slower, with no measurement showing the cost is acceptable — see `performance.md` (measure before optimizing). Label unmeasured claims as estimates, not facts.
- **Pre-existing architecture issues outside the scope of this change.** A layer violation, a god class, or a tangled module the change touches but did not create. Record it; do not demand it be fixed in this change (see §7).

### PASS

PASS means the change is acceptable as reviewed: it meets the stated requirements; no regression was found in the paths it touches; it has appropriate tests for the behaviour it adds or changes; it contains no extra code beyond what the task needs (no speculative abstraction, unused helper, or leftover experiment); and it makes no out-of-scope changes — unrelated clean-ups, renames, and refactors belong in their own change.

## 2. Review process — four phases, adapted for one developer plus AI agents

There is no pull-request ceremony here. The unit of review is a diff
or a batch of changes, reviewed before commit. Keep it short: a small
batch should take minutes, not an hour.

1. **Context (a few minutes).** What was the task, what was supposed
   to change, and what was deliberately left alone? Read the task
   statement and diff summary first, so the review judges the change
   against its intent, not an imagined ideal.
2. **High-level review.** Does the change fit the architecture? Does
   the new code live in the right module, depend in the right
   direction, and reuse what exists instead of duplicating it? Are
   there new dependencies, public surface, or data flows needing a
   second look? Skim the whole diff before reading any single line.
3. **Line-by-line review.** Read the changed lines and their immediate surroundings. Check logic, edge cases, error handling, naming, and test quality. Read enough surrounding code to know whether a guard, validation, or error path already exists elsewhere — never review a line in isolation.
4. **Verdict.** State the verdict (§3), list findings by severity, and stop. Do not re-litigate design decisions already made for this task, and do not expand the scope mid-review.

**Do not review by hand what tools already cover.** Formatting, import order, lint errors, and typos belong to the formatter and the linter. If a tool flags them, fix them and move on; a reviewer spending time on them is not looking for real defects. If the tools are not configured, say so once and fix the tooling — do not turn the reviewer into a linter.

## 3. Severity scale and verdicts

### Severity

| Severity | Meaning |
|---|---|
| **Critical** | BLOCK-level. Wrong behaviour, a security hole, data loss, or a broken contract. Must be fixed before the change is done. |
| **Should-fix** | WARNING-level. A real problem that makes the code harder to change, slower without measurement, or likely to break later. Fix it, or record a reason for leaving it. |
| **Nice-to-have** | A small improvement with no correctness or maintenance cost if skipped. A suggestion, never a demand. |

Severity is about impact on correctness, security, and future change —
not about how strongly the reviewer feels. A missing doc comment is
never HIGH; a stylistic preference is never a finding at all.

### Verdicts

| Verdict | When to use it |
|---|---|
| **APPROVE** | No BLOCK findings and no unresolved WARNING that matters for this change. The change is done. |
| **APPROVE WITH SUGGESTIONS** | No BLOCK findings; only nice-to-have items, or WARNING items the author has recorded with a reason. The change is done; the suggestions may be taken up later. |
| **REQUEST CHANGES** | WARNING findings that should be fixed in this change, but no BLOCK finding. The change is not done until they are addressed or explicitly accepted with a reason. |
| **BLOCK** | At least one unresolved BLOCK-level finding. The change must not be considered done. |

Block only on BLOCK-level findings. Never withhold approval to look
rigorous, and never inflate a nice-to-have into a BLOCK so that the
review seems thorough. A review that finds nothing real is a
successful review, not a lazy one.

## 4. Pre-report gate — ask before reporting any finding

Before writing down a finding, answer four questions. If any answer
is no, downgrade the finding or drop it.

1. **Can I cite the exact location?** File and line, or the precise
   function and branch. A finding without a location cannot be fixed.
2. **Can I describe a concrete failure mode?** A specific input,
   state, or sequence, and the wrong outcome it produces. "This
   might be slow" or "this looks risky" is not a failure mode. For a
   HIGH or CRITICAL finding, give all three: snippet and location,
   failure scenario, and why existing guards do not catch it. If any
   is missing, lower the severity or drop the finding.
3. **Have I read the surrounding context?** The caller, neighbouring
   code, and tests. A guard, validation, or error path that already
   exists elsewhere turns a finding into a false positive.
4. **Is the severity justified?** Does the impact match the label?
   A missing doc comment is never HIGH; a naming nit is never
   CRITICAL. When in doubt, go one level lower.

**Confidence rule.** Report a finding only when you are more than 80% sure it is a real defect. Below that, it is a question to ask, not a finding to file. Skip stylistic preferences entirely. Skip defects in unchanged code unless they are critical (§7) — the review covers the diff, not the whole codebase. Merge duplicate findings into one entry instead of listing the same defect twice.

**Zero findings is an acceptable and expected outcome.** Do not manufacture findings to justify the review. A clean diff reviewed carefully and found clean is the normal result for a small, well-scoped change.

## 5. False positives — do not report these

The following look like defects and usually are not. Check them
against the surrounding code first, and ask the closing question
before reporting: *"Would a senior engineer on this team actually
change this in review?"* If no, skip it.

- Error handling or validation already done by the caller.
- Familiar magic numbers: HTTP status codes such as 200 or 404, time units such as 1000 ms, 60, or 24, a size such as 1024, or an index such as 0 or -1, where the meaning is obvious in context.
- "Function too long" for a switch statement, a configuration table, a test table, or generated code. Length is not complexity; judge the branching and the state, not the line count.
- A missing doc comment for a small, self-describing internal helper.
- A null or undefined value that has already been narrowed by a check, a guard, or the type system before it is used.
- An N+1-style query over a fixed, small set — see `sql-mysql.md` §4; batching adds complexity for no measurable gain.
- An intentional fire-and-forget call — logging, telemetry, or a
  notification deliberately not awaited, with an owner, handled or
  logged failure, and a bounded lifecycle.
- Non-cryptographic randomness (`Math.random()` and equivalents)
  used for jitter, sampling, or display, not for security.
- A `const` versus `let` choice where the variable is reassigned,
  or any other stylistic preference dressed up as a defect.

## 6. Regression-test rule

For an **important bugfix** — one that changes observable behaviour, fixes wrong output, or closes a security or data-loss hole — write a failing test that reproduces the bug first (RED), then fix the code (GREEN). The test must actually be run and seen to fail before the fix; a test only written, never executed, does not count as RED. Keep the test afterwards as regression protection, so the same bug cannot return silently.

If the project has no test setup, do not add a framework for a small fix: write down how to reproduce the bug, check the behaviour by hand before and after, and say plainly that no automated test exists. Never report "tested" after only reading code.

This rule applies to important bugfixes. It is not mechanical TDD for every change: new features and small refactors should have appropriate tests (§1, PASS), but they do not need a RED-first ritual for every edit. Use judgement — the point is a test that would have caught this bug, not a ceremony.

## 7. Baseline and ratchet

Never demand that one task fix all pre-existing architecture issues. A change is judged against the code it touches and the violations it introduces, not against the accumulated debt of the whole project.

- **Record the baseline.** When a review surfaces a pre-existing
  issue outside the change's scope, record it (a note, a ticket,
  or a short review entry) and move on.
- **Block only NEW violations.** A new circular dependency, a new
  copy of business logic, a new security hole — these are BLOCK.
  An old architecture or quality issue the change merely passes by is
  a WARNING at most (critical exception below).
- **Critical exception.** A serious security hole, a data-loss or
  data-corruption risk, a leaked credential, or an irreversible
  destructive behaviour is reported at once, even when it is outside
  the diff and even when it is old: give the location, the failure
  scenario, the evidence, and a severity. Do not widen the change to
  fix it unless the project maintainer asks.
- **Ratchet down over time.** When a module is touched for other
  reasons, fix one pre-existing issue in it if the fix is small
  and safe. The baseline gets stricter gradually, one change at a
  time — never all at once, and never as a condition for finishing
  an unrelated task.

## 8. Review modes

One mode per pass; do not mix them.

- **guard-pass (default):** run on the diff after implementation, before commit, checking the gates in §1.
- **live:** apply the rules while writing and fix a violation the moment it appears. A habit, not a gate; the guard-pass still runs afterwards.
- **review:** a structured findings report (grouped by severity, each with location, failure mode, fix, and a verdict). Use it when a change is large, risky, touches security, data, or public surface, or when someone else must act on the findings.

## 9. What this gate does NOT do

- **No hard line-count limits.** Length and depth are signals to look closer, not gates — see SKILL.md.
- **No coverage percentage gate.** Coverage is a reference number, never a pass/fail threshold — see SKILL.md.
- **No Markdown report files.** The output is a verdict plus a short finding list — see SKILL.md.

## 10. Quick-signal checklist

Short signals worth one look during the line-by-line pass (§2). Each
is a question, not an automatic finding — confirm the failure mode
(§4) before reporting it.

- **Parameterized queries.** SQL, JPQL, shell, or LDAP built by
  string concatenation or interpolation is a BLOCK — use a
  parameterized query or a safe API instead.
- **Hardcoded credentials.** A credential, API key, or token in source
  is a BLOCK — it belongs in an environment variable or a secrets
  manager.
- **Empty catch.** A catch block that does nothing swallows the error
  and hides the bug — flag it. Catching the broadest type
  (`Exception` / `Throwable` / `error`) when a specific type exists
  is the same smell. Never use an exception as normal control flow:
  "not found" is a return value or an `Optional`, not a throw.
- **Fire-and-forget without an error path.** An async call whose
  failure nobody observes is a WARNING. A missing timeout on a
  network or I/O call is the same.
- **Unreleased resource.** A file, socket, connection, or pool handle
  taken without a guaranteed release path (including on the exception
  path) is a BLOCK (see §1). Grade growth by evidence: a *confirmed* leak
  (memory stays retained after repeated identical operations and a
  forced collection) or *provably unbounded* growth on a long-lived path
  is a BLOCK; a *suspected* leak is a WARNING that names the evidence
  still needed; a cache or collection that grows within a bound is fine.
  One heap increase proves nothing.
- **Unbounded work.** A query or API with no limit or pagination is a
  WARNING unless the set is provably small; for an N+1 loop see
  `sql-mysql.md` §4.

**Severity labels for findings.** Use these labels in the finding
list so the author knows what must happen: `[blocking]` fix before
the change is done; `[important]` fix or record a reason;
`[nit]` nice-to-have, never blocking; `[suggestion]` an alternative
to consider; `[learning]` educational, no action; `[praise]` good
work worth keeping. Map them to §3: `[blocking]` = Critical,
`[important]` = Should-fix, `[nit]` / `[suggestion]` = Nice-to-have.

---

*Sources: ideas paraphrased from clean-code-guard (amElnagdy/guard-skills,
MIT), code-review-excellence (wshobson/agents, MIT, Copyright (c) 2024
Seth Hobson), code-reviewer agent (affaan-m/ECC, MIT), code-reviewer
(alirezarezvani/claude-skills, MIT, Copyright (c) 2025 Alireza Rezvani),
and superpowers requesting-code-review (obra/superpowers, MIT).
BMad-method ideas, where used, are paraphrased only, with attribution.
All source material is MIT-licensed unless noted; no long verbatim
passages are reproduced here.*
