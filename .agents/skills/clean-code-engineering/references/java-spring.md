# Java / Spring Boot reference
Generic rules for Spring Boot backends — patterns to apply when writing
or reviewing code, not migration orders. Changing live configuration
(JPA settings, transaction boundaries, fetch strategies, database
indexes) always needs a separate, explicit decision for that project.
All code below is an EXAMPLE, not a migration order. Rule levels
follow `SKILL.md`: blocking rules, and recommended rules (a violation
of a recommended rule needs a one-line reason for the reviewer).
Blocking level is used only for correctness, security, data integrity,
regression prevention, resource lifecycle, and boundary or scope
violations with clear consequences; everything else is recommended.

## Thin controllers — MUST

A controller does three things, in this order: validate the incoming DTO,
call one service method, map the result to a response DTO. Controllers
contain no business logic: no price calculation, no state transitions, no
repository calls, no querying. If a controller method needs an `if` that
decides business behaviour, that `if` belongs in the service.

**MUST NOT leak a JPA Entity in an API response.** Return DTOs only. Entities
carry lazy associations, internal fields and persistence state that must
never reach a client.

EXAMPLE — thin controller:

```java
@RestController
@RequestMapping("/api/orders")
public class OrderController {
    private final OrderService orderService;
    public OrderController(OrderService orderService) { this.orderService = orderService; }
    @PostMapping
    public ResponseEntity<OrderResponse> create(@Valid @RequestBody CreateOrderRequest request) {
        return ResponseEntity.status(HttpStatus.CREATED).body(orderService.createOrder(request));
    }
}
```

### Error handling

Handle errors centrally with `@ControllerAdvice`, not with try/catch in
each controller: validation failure → 400 with the field errors; access
denied / not owner → 403; unexpected failure → 500 with a generic message.
Never leak stack traces, SQL, or internal class names in a response body.
Where the project already uses RFC 7807 problem details, keep that format
(`application/problem+json`) for all error responses; do not mix a second
error format in the same API.

A global `@ControllerAdvice` handler MAY catch broad exceptions at the
boundary — that is its job: log with context and return one consistent
error response. It MUST NOT swallow business errors: a business failure
stays visible — logged with context, mapped to its proper error
response, never silently converted to success.

EXAMPLE — central error handler:

```java
@ControllerAdvice
public class ApiExceptionHandler {
    @ExceptionHandler(MethodArgumentNotValidException.class)
    public ResponseEntity<ProblemDetail> handleValidation(MethodArgumentNotValidException ex) {
        ProblemDetail problem = ProblemDetail.forStatus(HttpStatus.BAD_REQUEST);
        problem.setTitle("Validation failed");
        problem.setDetail("One or more fields are invalid.");
        return ResponseEntity.badRequest().body(problem);
    }
    @ExceptionHandler(AccessDeniedException.class)
    public ResponseEntity<ProblemDetail> handleForbidden(AccessDeniedException ex) {
        return ResponseEntity.status(HttpStatus.FORBIDDEN).body(ProblemDetail.forStatus(HttpStatus.FORBIDDEN));
    }
    @ExceptionHandler(Exception.class)
    public ResponseEntity<ProblemDetail> handleUnexpected(Exception ex) {
        // Log ex with a correlation id; never put ex details in the body.
        return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(ProblemDetail.forStatus(HttpStatus.INTERNAL_SERVER_ERROR));
    }
}
```

## Services

- **SHOULD use constructor injection only.** Never use field injection (`@Autowired`
  on a field). It makes dependencies explicit, the class testable without
  a container, and lets the compiler catch missing beans at startup.
- **MUST keep `@Transactional` on services**, not on controllers or
  repositories. Mark read-only operations `@Transactional(readOnly = true)`
  so the persistence provider can skip dirty checking and the database
  can route the query to a replica.
- **SHOULD keep one responsibility per service.** A service owns one aggregate or one
  bounded piece of behaviour. When it grows a second reason to change,
  split it.
- **MUST NOT call controllers from services.** Services never call controllers,
  never build HTTP responses, never read request headers. Flow is always
  controller → service → repository, never backwards.
- **MUST NOT allow circular `@Service` dependencies.** If service A needs B and B
  needs A, the boundary is wrong — see `architecture.md` for the fixes
  (merge, extract a shared service, invert with an interface, or publish
  an event). Recent Spring Boot versions reject circular references by
  default; do not work around that with lazy proxies.

## DTOs and validation

- **SHOULD use Java `record`s for DTOs**: immutable, short, and the shape of the
  data is the declaration itself.
- **MUST validate at the edge**: put `@Valid` / `@Validated` on controller
  parameters so bad input is rejected before any business code runs.
  Validating deep inside a service means the failure is discovered late
  and the error is harder to attribute.
- **SHOULD use Bean Validation annotations on the DTO fields** (`@NotBlank`,
  `@Positive`, `@Size`, …) rather than hand-written null checks scattered
  through the code.
- **MUST NOT catch broad `Exception` outside the boundary handler.** Catch the specific exception you can
  handle; let the rest reach the `@ControllerAdvice` (see Error handling
  above). A broad catch hides bugs and turns them into wrong "success" responses.
- **SHOULD throw domain-specific exceptions** (`OrderNotFoundException`,
  `InsufficientStockException`) instead of generic ones, and map each to
  the right status in the `@ControllerAdvice`.
- **SHOULD use `Optional` as a return type where it helps** a
  caller distinguish "absent" from "null bug" (for example a
  `findById`-style lookup). Never use `Optional` as a field or as a
  method parameter — that adds ceremony without safety.

EXAMPLE — DTO as a record with validation:

```java
public record CreateOrderRequest(@NotNull Long customerId, @NotEmpty List<@Valid OrderLineRequest> lines) { }
public record OrderLineRequest(@NotNull Long productId, @Positive int quantity) { }
```

## Repositories

- **SHOULD keep one interface per aggregate**, extending Spring Data JPA
  (`JpaRepository` / `CrudRepository`). Keep query methods on the
  interface; keep query logic out of services.
- **SHOULD use `@Query` where a derived method name becomes unreadable** or where
  you need a fetch join or a projection — prefer a short explicit query
  over a 60-character method name.
- **MUST paginate every large collection.** Return `Page<T>` from repository
  methods that can return many rows. Prefer keyset pagination (filter by
  the last seen id/timestamp) over deep offset pagination, because deep
  offsets make the database scan and discard rows it never returns.
- **MUST NOT return unbounded query results.** A `findAll()` with no page
  is a bug waiting for a large table. If a caller genuinely needs all
  rows, that needs a stated reason and a bound (for example a batch job
  with streaming).

## JPA performance — the three rules

These three settings and habits prevent the most common JPA slowdowns.
They describe patterns; changing them on a live project needs a separate decision.

1. **`spring.jpa.open-in-view=false`.** The persistence session must not
   stay open while the view renders. If ignored, lazy associations are
   loaded one by one during serialization — hidden queries outside any
   transaction, invisible from the service layer.
2. **`fail_on_pagination_over_collection_fetch=true`**
   (`spring.jpa.properties.hibernate.query.fail_on_pagination_over_collection_fetch=true`).
   If ignored, paginating a query that fetch-joins a collection silently
   loads the whole collection into memory and paginates in memory — the
   `Page` looks right while the database work is unbounded.
3. **N+1 — see `sql-mysql.md` §4 (canonical).** The JPA-side fix is a fetch
   join or batch fetch in the same query; detection, the SQL-side view,
   and the per-request query-count rule live there.

Beyond those rules: **lazy by default** — associations are `LAZY`
unless there is a measured reason to fetch them eagerly, since eager
fetching loads data no caller asked for. **Fetch joins only for
associations the caller actually needs** — a fetch join for every
association is the same waste in the other direction. **Fetch only the
columns you need** — there is no `SELECT *` in JPQL, but selecting a
whole entity graph when only two fields are used is the same mistake, so
use a projection (interface-based or DTO) for read-only lists. **Set a
batch size for collections** (`@BatchSize`) so that when a collection
must be loaded for many parents, Hibernate loads it in batches instead
of one query per parent.

## Caching and concurrency

- **MUST use `@Cacheable` / `@CacheEvict` only with an explicit eviction rule**
  and a stated reason (what is cached, why it is safe to cache, when it
  becomes stale). A cache without eviction is a stale-data bug.
- **SHOULD use `@Async` + `CompletableFuture` only when the caller truly does not**
  need the result synchronously — for example sending a notification
  after the response is committed. Do not make a call async merely
  because it is slow; that hides latency instead of fixing it.
- **MUST retry with exponential backoff only for transient failures** (a
  momentary network or database hiccup). Never retry validation errors,
  constraint violations, or any failure that will fail the same way on
  the second attempt — retrying those just multiplies the load.
  Who retries, and how much, lives in Backend reliability below.

## Backend reliability

Each rule below is blocking: violating it risks a hang, corrupted data,
a security hole, or unbounded resource use.

- **External-call timeout — MUST.** Every outbound call (HTTP client,
  database, external service) gets explicit connect, read, and total
  timeouts; no unbounded waits. Rationale: one slow dependency cannot
  hang a thread, a request, or the pool forever.
- **Retry ownership and budget — MUST.** Exactly one layer owns retry for
  a given call, and the retry budget is bounded — a max attempt count and
  a max total time. Rationale: retries from two layers multiply, and
  unbounded retries turn a brief outage into a self-inflicted overload.
- **Thread safety — MUST.** Shared mutable state is guarded or avoided;
  services are stateless, with no mutable shared fields in singleton
  beans. Rationale: a singleton bean serves many threads at once, so
  unguarded shared state corrupts data nondeterministically.
- **Cancellation semantics — MUST.** Propagate interruption and
  cancellation instead of swallowing it; when catching
  `InterruptedException`, restore the interrupt flag
  (`Thread.currentThread().interrupt()`) or re-throw with context.
  Rationale: swallowing cancellation leaves work running that the caller
  already gave up on.
- **Bounded concurrency — MUST.** Use bounded thread pools or semaphores;
  never create threads without a bound. When saturated, apply
  backpressure or reject — do not queue without limit. Rationale:
  unbounded threads or queues exhaust memory and hide overload until the
  process dies.
- **Backend authorization — MUST.** Authorize on the server at the service
  boundary — check ownership and role there — and never trust
  client-supplied claims. Rationale: anything the client sends can be
  forged; the server is the only place an access decision is real.
- **Transaction boundary — MUST.** One transaction per unit of work; keep
  it short, and keep I/O and external calls out of it unless the design
  requires it and the cost is understood. Rationale: a long or chatty
  transaction holds locks and connections every other request is waiting for.
- **Resource cleanup — MUST.** Close what you acquire — connections,
  streams, clients — with try-with-resources. Rationale: a resource left
  open on the exception path leaks until the pool or the process runs dry.
- **Idempotency and concurrent writes — MUST** for writes that can be
  retried, double-submitted, or updated concurrently (orders, payments,
  stock). Use a unique constraint or idempotency key, and optimistic
  locking (`@Version`) or a row lock for concurrent updates. Rationale:
  without it a retry or a double click creates duplicates or silently
  overwrites data.
- **No universal numbers.** This skill sets no default timeout, pool
  size, or retry count. Choose them from the dependency's measured
  latency and the caller's time budget, and record the reason.
- **Deliberate fire-and-forget (`@Async`, background task)** needs an
  owner, logged or handled failure, and a bounded executor; otherwise it
  is a swallowed error.

## Connection pool

- HikariCP defaults are fine for most applications. **SHOULD NOT** tune the pool
  without a measured reason.
- **SHOULD keep one pool per service (per application instance).** Do not
  share one pool across unrelated services — one service's slow queries
  or connection hogging starves the other, and a shared pool couples
  their sizing and failure domains.
- **MUST NOT raise the pool size to hide slow queries.** A bigger pool lets
  more slow queries run at once; it does not make any of them faster.
  Fix the query first, then re-measure.
- **SHOULD log slow queries; measure-before-optimization is canonical
  in `performance.md`.

## Logging and observability

- **SHOULD log with SLF4J, with context**: include ids (order id, customer id,
  request id) so a log line can be traced to one operation. Do not log
  full payloads — they bloat logs and leak data. **MUST NOT log secrets**:
  no passwords, tokens, API keys, or credentials of any kind, even partially.
- Use Micrometer / metrics only if the project already has them. **MUST NOT**
  add a metrics stack as part of a code change; that is a separate
  infrastructure decision.

## Testing

- **SHOULD prefer test slices over a full application context**: `@WebMvcTest` for
  controllers, `@DataJpaTest` for repositories. They start fast, fail
  for a clear reason, and prove the layer under test in isolation.
- **SHOULD reserve a full `@SpringBootTest` for the few paths** that genuinely need
  the whole application wired together.
- **SHOULD use in-memory fakes for unit tests of use cases** (a simple in-memory
  repository or stub) instead of spinning up infrastructure. A test that
  needs a database to verify pure logic is slower and harder to read.
- Use Testcontainers only when the project already uses them. **MUST NOT**
  introduce a container-based test setup as part of a feature change.

## Java code rules (short)

- **SHOULD use `record`s for immutable data**; use a class only when the data has
  behaviour or mutable state.
- **SHOULD prefer streams over manual loops** where the stream version is clearer;
  keep a plain loop where the stream version would be cleverer than
  clear.
- **SHOULD NOT use magic numbers**: name a constant (`MAX_RETRY_ATTEMPTS = 3`) instead of
  a bare literal in logic.
- **SHOULD NOT leave commented-out code.** Dead code in a comment is still dead code —
  delete it; version control remembers it.
- **SHOULD NOT ship a TODO as an implementation.** A TODO that ships is an unmade decision;
  either do the work or record it elsewhere with an owner.
- No line-count limits: length is a review signal, never a gate — see
  `SKILL.md` (canonical) and `review-gate.md`.
- Resource cleanup — see Backend reliability above (canonical):
  close what you acquire with try-with-resources.
- **MUST NOT build JPQL / native SQL by concatenating user input** into the
  query string; use named parameters or `CriteriaBuilder`.
- Cancellation and `InterruptedException` — see Backend reliability
  above (canonical): restore the interrupt flag or re-throw with
  context. Never use `Thread.sleep()` as a synchronisation mechanism.
- **SHOULD mark overrides with `@Override`**; avoid raw types (`List` without a
  type argument) in new code; prefer `Optional<T>` over returning
  `null`. **MUST NOT catch `NullPointerException`** — fix the cause.
- **SHOULD build strings in a loop with `StringBuilder`, not `+`**; prefer a
  shared `ObjectMapper` singleton over creating one per request.

## Architecture note

- **SHOULD package by feature, not by layer.** Group code by the business
  capability it serves (`com.example.orders.*`, `com.example.catalog.*`),
  not by technical type (`controller/`, `service/`, `repository/` as
  top-level packages).
- **SHOULD treat module boundaries as package boundaries.** Types that are internal
  to a feature stay package-private; only the feature's public API is
  `public`. Other features depend on the public API, never on internals.
- JPA annotations on entities are normal in Spring Boot and are not an
  architecture violation; keep entities out of API responses (see Thin
  controllers).
- This reference does **NOT** require Spring Modulith as a dependency.
  The Modulith `verify()` check is an optional concept described in
  `checks.md` — a way to verify module boundaries — not a required
  library. Package-private boundaries and the ArchUnit rules in
  `checks.md` achieve the same enforcement without a new dependency.

## Sources

Paraphrased from: affaan-m/ECC `springboot-patterns` (MIT); Ashfaqbs
`java-coding-standards` (MIT); alivirgo `spring-boot` (MIT); sivaprasadreddy /
JetBrains case study — the three JPA rules; alirezarezvani `code-reviewer`
Java rule pack (MIT). All MIT sources used under their MIT license terms.
