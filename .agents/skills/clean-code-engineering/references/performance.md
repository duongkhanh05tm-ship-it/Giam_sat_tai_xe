# Performance — measure first, optimise second

> Companion to `SKILL.md`. Thinking guidance, not a list of tools to
> install: it says *where* to look and *what to prove* before changing code.

The single idea behind every section below: **a performance claim
without a measurement is an opinion.** Optimisation starts with an
observed bottleneck, not a technique that looks impressive.

## How to use this file

1. Reproduce the slowness and name it in one sentence ("this endpoint
   takes ~2 s on a cold cache", "this list stutters while scrolling").
2. Measure the suspect layer and record the number. If you claim an
   improvement, label the claim with the evidence label at the end of
   this file.
3. Change one thing, measure again, keep the change only if the number
   moved. If it did not move, revert it.
4. Record before/after numbers where the change is reviewed. A claim of
   improvement with no numbers is NOT_VERIFIED.

## CPU

**What to measure:** wall time of the slow path and where that time
goes — a profiler flame graph or a timing log around the suspect
operation, not a guess from reading the code.
**The usual bottleneck:** a hot loop doing more work than the input
justifies, and accidental quadratic behaviour — a lookup inside a loop
over the same collection, a repeated scan where a map would do, work
re-computed inside a loop that could be hoisted out. Profiling finds
these; staring at code does not.
**What NOT to do:** micro-optimisations before a profile exists —
hand-inlining, bit tricks, swapping collection types on instinct. If the
profile does not name the code, the code is not the bottleneck.

## RAM

**What to measure:** heap size over time under a realistic workload, and
growth between repeated identical operations. A heap that keeps growing across many repeated identical operations, after collection, points to a leak; a single increase proves nothing.
**The usual bottleneck:** allocations in hot paths, references held longer
than their useful life (listeners never removed, collections that only
grow, objects pinned by a long-lived parent), and caches with no bound.
**What NOT to do:** add a cache to "save memory" without a size limit and
an eviction policy. An unbounded cache *is* a leak with a friendlier
name. Every cache has a maximum size and a rule for what leaves when it
is full — LRU, TTL, or explicit invalidation. See also [Cache](#cache).

## Garbage collection

**What to measure:** pause time and frequency, not total allocations in
the abstract. A collector that runs often but briefly is usually fine;
long pauses on the user-visible path are the problem.
**The usual bottleneck:** many short-lived objects created in hot paths —
in Java, allocation inside a tight loop; in JavaScript, a fresh object,
array, or closure per frame or per list row. The cost is the collection
work the allocation forces, not the allocation itself.
**What NOT to do:** guess at GC behaviour from first principles, or
restructure code around imagined collector internals. Reduce allocations
in the measured hot path, then measure the pauses again.

## Database query

**What to measure:** the query plan and the actual rows touched, before
changing anything.
**What NOT to do:** optimise a query without reading the plan first —
the plan shows whether the cost is a scan, a missing index, or a
per-row pattern. N+1 diagnosis and the index workflow live in
`sql-mysql.md`; this file states only the measurement rule.

## Connection pool

**What to measure:** pool wait time — how long a request waits for a
connection — and active-connection count over time.
**What NOT to do:** raise the pool size as the first response to
exhaustion. Pool sizing, the slow-query-first rule, and pool
configuration live in `java-spring.md`; this file states only the
measurement rule.

## Thread pool

**What to measure:** queue depth, task wait time, and saturation — how
often tasks wait because every thread is busy — under the real workload.
**The usual bottleneck:** a pool sized for the wrong kind of work.
CPU-bound work wants roughly one thread per core; IO-bound work can use
more, because threads spend most of their time waiting. The right size
is found by measuring throughput as the size changes, not by picking a
round number.
**What NOT to do:** create an unbounded pool, or a pool with no timeout
on its tasks. An unbounded pool turns a traffic spike into resource
exhaustion; a task with no timeout turns one hung dependency into a pool
that never drains.

## Network request

**What to measure:** number of round trips and total payload for one user
action, from the client side, on a realistic connection — not localhost.
**The usual bottleneck:** chatty calls — one request per row, per item,
per field — and payloads carrying data the client never displays. Each
round trip costs latency no server speed can recover.
**What NOT to do:** call an endpoint per row inside a loop, or fetch a
full record when a summary would do. Batch where the API allows it,
dedupe identical in-flight requests, cache only where the data is safe
to reuse (see [Cache](#cache)), and put a timeout on every request.

## Cache

**What to measure:** hit rate, staleness incidents, and the cost of a
miss — a cache with a low hit rate is overhead, not an optimisation.
**The usual bottleneck:** caching the wrong thing, or caching without
deciding when the cached value stops being true. The hard part of
caching was never storing the value; it is knowing when to throw it away.
**What NOT to do:** cache without an invalidation story. "Cache it and
invalidate later" means "ship stale data now and hope someone notices".
Stale data served as if it were fresh is a correctness bug, not a
performance win. If no invalidation rule can be stated, do not cache.

## Frontend rendering

**What to measure:** time to first useful paint, interaction latency, and
frame time during scrolling and animation — measured in the browser, on
a representative device, not guessed from component count.
**The usual bottleneck:** work ordered by convenience instead of by
impact — waterfalls of dependent requests, oversized bundles, and
re-renders that redo work the user cannot see change.
**What NOT to do:** memoise, split, or virtualise on instinct. Follow the
rendering priority index in `react-vite.md` — it orders the work by
measured impact, starting with request waterfalls and bundle size — and
only take the next step when measurement shows the current one is not
enough. Long lists and animations get attention after measuring, not
before.

## Bundle size

**What to measure:** the compressed size of what is actually shipped,
with the build's size report (`build.reportCompressedSize` or the
equivalent in your bundler), and the size contribution of each large
dependency.
**The usual bottleneck:** a heavy dependency imported whole when only
one function is used, and code the user downloads but never runs on
the first screen.
**What NOT to do:** add a new heavy dependency without checking its size
first, or import an entire library for one function. Direct import of
the module actually used is the default. A public API is the set of
modules or entry points a feature allows others to use — it does not
require an `index.js`, and a barrel (re-export) file is used only when
it gives a real benefit, such as a stable public entry point for a
small, stable API. Deep imports are not banned outright; what is
restricted is reaching into private implementation or across a defined
internal boundary. Lazy-load heavy modules (editors, canvases, charts)
until needed, and treat every new dependency as a size decision that
needs a number attached. See `react-vite.md` and `checks.md`.

## Canvas and image processing

**What to measure:** frame timing during interaction and the texture
sizes actually uploaded to the GPU. A canvas that drops frames has a
measurement problem first and a drawing problem second.
**The usual bottleneck:** redrawing work that has not changed, and
textures far larger than the area they are drawn into. Both are cheap to
measure and expensive to guess at.
**What NOT to do:** re-derive canvas rules here. The drawing discipline —
layer reuse, caching static layers, batching draws, avoiding per-frame
node creation — is covered in detail in `konva-canvas.md`. This file
states only the measurement rule: frame timing and texture sizes.

## AI inference

**What to measure:** tokens per call, calls per user action, latency, and
cost — a token/context budget is a performance budget, and it is spent
whether or not anyone is watching it.
**The usual bottleneck:** an unbounded context that grows with every turn,
and repeated calls that could have been one batched call or one cached
result.
**What NOT to do:** call a paid API inside a loop without a cap, retry a
paid call silently, or grow a prompt without a budget. Cache prompts
where the API allows it, batch where possible, set a hard cap on calls
per action, and fail visibly at the cap. See [Quota and token](#quota-and-token).

## Timeout and cancellation

**What to measure:** the worst-case wait a user can experience when a
dependency is slow or dead — measured by making the dependency slow in a test.
**The usual bottleneck:** a call with no timeout, or long work with no
way to stop it. One hung call is enough to block a user action
indefinitely, and a queue of hung calls is enough to block everything
behind it.
**What NOT to do:** leave any network, IO, or AI call without a timeout,
or any long-running work without cancellation. Every outbound call has a
timeout; every long task can be cancelled; a timed-out call reports the
failure instead of hanging silently. See `checks.md`.

## Quota and token

**What to measure:** the quota and the burn rate before building the flow
— calls or tokens needed per user action, against what is available.
**The usual bottleneck:** a flow designed as if the quota were infinite,
which discovers the limit in production, mid-task, with a user waiting.
**What NOT to do:** build first and discover the quota later, or retry
paid calls silently when the quota is hit. Know the quota up front, show
usage where it matters, fail gracefully at the limit with a clear
message, and never silently retry a paid call. Token estimates are
labelled ESTIMATED until measured — see below.

## Golden rules

These apply to every performance decision in this skill. MUST rules are
BLOCKs in review; SHOULD rules are WARNINGs.

1. **(MUST) Identify the bottleneck BEFORE optimising an existing
   system.** Profile or measure first. No measurement, no optimisation
   work — only measurement work.
2. **(SHOULD) Do not add a cache, memoization, concurrency mechanism,
   or abstraction to an existing system without a stated reason.** The
   reason names the measured problem it solves. "It might be slow" is
   not a reason. This is different from initial design: designing a
   needed index, pagination, resource limit, or data-preserving
   constraint up front is reasonable design, not optimisation, and does
   not require a benchmark first.
3. **(MUST) Never trade accuracy, image quality, security, or data
   consistency for a prettier benchmark.** A faster wrong answer is a
   bug, and a faster insecure path is a vulnerability.
4. **(MUST) Never claim a performance improvement without
   before/after evidence.** A change with no before/after numbers is
   an untested hypothesis.
5. **(SHOULD) Change one thing, measure again.** Two simultaneous
   changes with one measurement prove nothing about either of them.

## Evidence labels (SHOULD)

Labels are for claims of improvement and for measured numbers — not for
every performance sentence. A claim of improvement, or a number offered
as evidence for one, carries exactly one of these labels. A performance
statement that makes no improvement claim and states no measured number
needs no label; an unlabelled improvement claim is treated as
NOT_VERIFIED.

- **MEASURED** — a number with how it was measured: the tool or method,
  the workload, and the before/after values where a change is claimed.
  Example: "MEASURED: p95 latency 1.8 s → 0.4 s, 200 requests against staging."
- **ESTIMATED** — a number with the basis of the estimate and a revisit
  trigger: what it is based on, and the observable condition under which
  it must be re-checked. Example: "ESTIMATED: ~500 ms per render, based
  on the component count of the previous list view; revisit when the
  list exceeds 100 rows." Estimates are provisional, never facts.
- **NOT_VERIFIED** — unknown. The honest label for anything not yet
  measured and not honestly estimable. Do not present it as a fact, and
  do not use it to justify an optimisation.

## Sources and attribution

Paraphrased and adapted from: ECC (`springboot-patterns`,
`react-performance` priority index, `verification-loop` measurement
discipline), Vercel Labs `react-best-practices` (impact-ranked rendering
rules), PlanetScale `mysql` and JayRHa `sql-optimizer` (EXPLAIN-first
diagnosis), and tech-me-skills `tech-me` (the "estimate — not measured"
labelling idea and revisit-trigger pattern; no evaluation figures from
that source are used or cited here). The sources are MIT-licensed (the PlanetScale `mysql` skill directory carries its own MIT license; the plugin repository root is Apache 2.0); this file is an original paraphrase, not a reproduction,
and no long passage is copied verbatim.
Cross-references: `react-vite.md` (rendering priority index, bundle rules),
`konva-canvas.md` (canvas discipline), `sql-mysql.md` (query diagnosis),
`java-spring.md` (pool and cache configuration), `checks.md` (automated checks).
