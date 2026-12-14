# Architecture — Feature-Based Structure, Dependency Rules, and Decisions

How code is organized into modules, which way dependencies may point, and how much architecture documentation a change needs. Enforcement commands live in `checks.md`; review severity and verdicts live in `review-gate.md`.

Tiers: **MUST** = a violation blocks the work; **MUST NOT** = the same; **SHOULD** = do it unless a one-line reason is recorded in the review. Use MUST only for correctness, security, data integrity, regression prevention, resource lifecycle, a boundary violation with clear consequences, or a scope violation. Use SHOULD for naming, readability, component organization, style preferences, and architecture heuristics.

## 1. Feature-based structure (SHOULD for new code)

Organize by business feature (domain), not by technical type. Code for one feature lives together; code for different features lives apart. Deleting a feature should mean deleting one folder, not touching half a dozen directories.

**Frontend — React + Vite**
```
src/
  features/
    orders/
      components/ hooks/ services/ api/ types/
      index.ts        # optional barrel — only if §3 allows it
    products/  checkout/  ...
  shared/
    components/ hooks/ utils/   # genuinely cross-cutting only (see §5)
```

**Backend — Java + Spring Boot**
Packages by feature, not by layer across the whole application:
```
com.example.orders/
  OrdersController.java  OrderService.java
  OrderRepository.java   Order.java  OrderDto.java
com.example.products/  com.example.inventory/  ...
```
A feature package may contain its own controller, service, repository, and model. `shared/` (or a `common` package) holds only genuinely cross-cutting code: configuration, logging, security plumbing, error types.

**Target, not a migration order.** This structure is a target for new code, NOT an order to move existing files en masse. Apply it when you create, touch, or split out a feature. A big-bang reorganization is a change that needs its own review, its own passing tests, and a reason beyond "the layout should match the skill".

## 2. Dependency rule (MUST for direction; SHOULD for ports)

Dependencies point inward only. Inner layers know nothing about outer layers. If a line of code points the wrong way, the direction is wrong — no matter how convenient it looks.

**Spring Boot layer order:** `controller → service → repository` (web → logic → storage).
- A controller validates input, calls a service, and maps the result to a response. It holds no business logic and no database access.
- A service holds business logic. It never imports web or servlet types (`jakarta.servlet.*`, `org.springframework.web.*`) and JPA annotations on entities are normal in Spring Boot and are not a violation. When it needs storage or an external system, it depends on the repository or client interface for that boundary (a Spring Data repository already is one). A separate port the service owns is added only when §12 says it earns its place.
- A repository is the only place that runs queries or talks to the database. Services use entities as plain objects; JPA annotations on them are fine.

**React layer order:** `component → hook / service → api client` (view → logic/state → network).
- A component renders and wires events. It holds no business logic.
- A hook or service holds state and business logic.
- Only the api client knows about HTTP, endpoints, and response shapes.

**Ports and adapters, in one paragraph.** A port is an interface the inner code owns; an adapter is the outer code that implements it (a database repository, an HTTP client, a payment gateway). Inner code depends on the port; the adapter depends on the port too. Neither side depends on the other side's concrete code. This lets business logic be tested with a fake instead of a real database or network, when that is needed (see §8, §12).

## 3. Module boundaries (MUST)

A module (feature folder / feature package) exposes a public API: the set of modules or entry points it allows other code to use. Other modules may use that API and must never reach into its private implementation or a defined internal boundary.

**Direct import is the default.** Import the specific module you need, directly, by its path — for example `features/orders/services/orderPricing` — rather than routing every import through one central file.

A public API does **not** require an `index.js` / `index.ts`. Do **not** create an index file for every feature. A barrel re-export (`index.ts`) is used only when it gives a real benefit: a small, stable public surface that is genuinely easier to consume than the direct paths. A barrel SHOULD NOT pull in a heavy module through a light one: a feature's `index.ts` should not drag in a canvas-heavy module just because one component in the feature uses it. If importing through the barrel would drag in a heavy dependency for a consumer that does not need it, the consumer imports the light module directly.

Do **not** ban deep imports outright. A deep import is fine when the target module is part of the feature's public API. What is forbidden is reaching into private implementation: internal modules, non-exported helpers, repositories, mappers, or anything behind a defined internal boundary (for example a path under `internals/`). On the backend the same rule applies: other feature packages call the feature's public types and service interfaces, never a sibling package's internals. Keep implementation classes package-private where the language allows, and treat cross-package access to a non-public type as a boundary violation.

**Enforcement sketch** (commands in `checks.md`): frontend — ESLint core `no-restricted-imports`, with patterns targeting internals (for example internal paths), not deep imports in general, with a custom message pointing at the feature's public API; this is the cheapest boundary enforcement available. Backend — package-private visibility plus an architecture-test concept: ArchUnit (layered-architecture rule) or Spring Modulith `ApplicationModules.of(App.class).verify()`. No tool is installed here; the rule is the contract, the check is how it is verified.

## 4. Circular dependencies (MUST — never create a new one)

A circular dependency is two modules that each depend on the other, so neither can be understood, tested, or loaded alone. Never introduce a new one. Fix an existing one with one of these four moves:
1. **Merge** the two modules — if they truly cannot be separated, they are one module. Admit it and put them together.
2. **Extract a shared third module** — move the code both sides need into a new module both depend on. The cycle becomes two one-way arrows.
3. **Invert with an interface (port)** — the module that needs something defines the interface it needs; the other implements it. The dependency flips direction and the cycle breaks.
4. **Go event-driven** — one side publishes an event (for example `OrderCreated`); the other reacts to it. Neither side imports the other.

Pick by fit: merge when the split was artificial; extract when both sides genuinely share a concept; invert when one side only needs a narrow capability from the other; use events when the two sides should not know about each other at all.

**Detection:** dependency-cruiser or madge for JavaScript/TypeScript; ArchUnit / Spring Modulith verification for Java. Exact commands live in `checks.md`. A cycle found by a check is a MUST violation, not a warning to negotiate.

## 5. `shared/` and `utils` (SHOULD)

Never let `shared/` or `utils/` become a dumping ground. A helper belongs in `shared/` **only if at least two unrelated features genuinely use it**. Otherwise it lives in its feature, next to the code that uses it.
- One caller → the code lives in that feature.
- Two callers in the same feature → still that feature.
- Two callers in unrelated features → it may move to `shared/`, with a name that says what it does, not where it came from.
- A `shared/utils/` file that keeps growing, or a helper with a vague name (`helpers.ts`, `misc.ts`, `common.ts`), is a sign the boundary has failed. Split it by purpose or move the pieces back into features.

The same rule applies on the backend: a `common` package is for cross-cutting plumbing (config, logging, error types), not a parking lot for code that did not fit anywhere else.

## 6. No forced layering (MUST NOT)

Do not split every module into many layers. Layering manages complexity; it is not a shape every module must have.
- A small module may have **one or two layers** — a handler calling a repository directly, or a component with a small hook. That is fine.
- The full four-layer shape (entities → use cases → interface adapters → frameworks/drivers) is reserved for the **richest domain** in the system — the parts with real business rules, such as orders, pricing, or inventory. Apply it where the rules are rich enough to earn it.
- Never split a module into layers "because the pattern says so". If a layer would have one class, one implementation, and no second caller, it is ceremony, not architecture. Ask: *what does this abstraction let me do that I could not do without it?* If the answer is nothing, skip it.

## 7. No microservices, no stack change (MUST NOT)

Never propose splitting the system into microservices, and never propose a stack migration (different framework, language, database, or hosting model), unless explicitly requested. The architecture in this file is for a single deployable application. Distributed-systems patterns (sagas, outbox, CQRS as a system shape, service meshes) are out of scope here. If a problem looks like it needs a new service, the default answer is: fix the module boundary inside the monolith first.

## 8. SOLID at module level (SHOULD — heuristics, not a checklist)

Five heuristics, each with one short example. Apply one where the problem shows up; never add an interface or split a class only to satisfy one (see §12).
- **Single responsibility — one module, one domain concept.** *Example:* `features/orders/` owns ordering. If changing "how an order is priced" touches three feature folders, the boundary is wrong.
- **Open/closed — add a new feature by adding a module, not by editing old ones.** *Example:* adding `features/returns/` creates a new folder; it does not require edits inside `features/orders/`.
- **Liskov substitution — every implementation of a port must be interchangeable under the same contract.** *Example:* an in-memory `OrderRepository` and a database `OrderRepository` both satisfy the same interface, so tests can swap one for the other without changing the service.
- **Interface segregation — no fat interface that half its consumers ignore.** *Example:* if one consumer only reads orders and another only cancels them, a 20-method `OrderService` may be split so each depends only on what it uses — only when that need is real.
- **Dependency inversion — depend on a port, not on another module's implementation.** *Example:* when a payment provider may be swapped or must be faked, the orders service depends on a `PaymentPort` interface rather than the concrete client; with one provider and no such need, it depends on the client directly.

**Test boundary note.** Business logic should be testable without a running server, database, or network. If exercising a use case needs infrastructure only because the logic is tangled with it, separate the logic. This does not require a port for every dependency: a concrete dependency covered by a repository-slice or integration test is fine (§12).

## 9. Pattern-selection flowchart

Condensed and adapted for a solo developer or a small team. Start at the top; take the first branch that fits.
```
New feature or module?
  ├─ Simple CRUD, short-lived, few rules
  │    → Feature-based / vertical slice (§1). One folder, one or two layers, done.
  ├─ Domain logic is rich, long-lived, many rules (orders, pricing, inventory)
  │    → Clean Architecture, four layers, only for that domain (§6).
  ├─ Infrastructure will be swapped or faked often (DB ↔ in-memory, real payment ↔ fake)
  │    → Hexagonal (ports & adapters, §2). Domain core stays framework-free; swap adapters at the edge.
  └─ None of the above / unsure
       → Default: feature-based / vertical slice. The simplest structure that fits is the right one.
```
- **Feature-based / vertical slice** is the default. Each slice owns its full stack top to bottom; deleting a slice deletes one folder.
- **Hexagonal** is chosen when swapping infrastructure matters — testing with an in-memory adapter in development and a real one in production, or replacing a third-party service without touching domain code.
- **Clean Architecture** is chosen only for a rich domain. It is the heaviest option; do not pay its cost where the rules are thin.
- Team size changes the answer only at the extremes: a large team may need stricter boundaries between features, but the default for a solo or small team is the same — start simple, escalate only when the complexity earns it.

## 10. Architecture spine and ADRs

**The spine — a consistency contract.** An architecture spine records **only the invariants** that keep independently built parts from drifting apart: the design paradigm (feature-based, dependency inward), the boundary and dependency rules (§2, §3), and how state is mutated and who owns shared data. Everything else — stack details, full folder trees, complete data shapes — is a seed: useful at cold start, but the code itself is the source of truth once it exists. The spine does not re-describe what the code already shows. Keep it to one short file; if it grows, it is recording the wrong things.

**ADRs — decision records.** An Architecture Decision Record is a short note of one load-bearing decision:
```
Status: accepted | superseded | rejected
Context:    what forced the decision (one or two sentences)
Decision:   what was chosen
Consequences: what follows — good and bad, including what was given up
```
Write an ADR **only for load-bearing decisions**: a paradigm choice, a stack or boundary decision, a rule that constrains future work. Record the decision, not a long rationale — the reasoning lives in the review or the commit, not in the record.

**Choose doc weight by blast radius.**
- A small story that fits the existing patterns → **no architecture document.** Build it, review it, move on. Writing a doc would cost more than the change.
- A change that adds a boundary, changes a dependency direction, or affects several features → a short ADR.
- A change that redefines how parts fit together (new paradigm, new ownership of shared data) → update the spine, plus an ADR.

Escalate documentation only when the blast radius forces it. A doc that nobody needs is a file that should not exist.

## 11. Domain modelling notes (optional, richest domain only)

Skip these for simple CRUD slices.

- **Value objects.** A small immutable value (money, email, id) validates itself at construction; compare by value. A Java `record` fits.
- **Aggregate root.** One object owns a cluster that must stay consistent together, and only the root is loaded and saved. If loading the cluster means loading thousands of objects to change one, the aggregate is too big.
- **Anti-corruption layer.** When one feature needs another's data, translate at the boundary into the caller's own shape (a DTO or snapshot) instead of importing the other feature's entities.
- **Shared kernel, sparingly.** Only a tiny set of truly shared value objects (for example `Money`), with explicit ownership (§5).

## 12. Anti-overengineering (SHOULD)

Do not build structure the change does not need. Each rule below is a SHOULD: follow it unless a one-line reason is recorded.

- **One source of truth per state.** Each piece of state lives in one place; anything else is derived from it, not copied — a copy drifts out of sync.
- **One layer owns retry.** Retrying at every layer multiplies attempts and hides the real failure; pick the layer that owns the call and retry only there.
- **A cache has an owner and a clear invalidation rule.** No cache without a stated owner and a stated moment it becomes stale — an unowned cache serves wrong data silently.
- **A temporary feature flag must have a removal condition.** Record when it goes away (a date, a rollout completing, a decision) and who removes it — a flag with no exit becomes permanent config.
- **No useless mapping layers.** Do not map one shape to an identical shape through an extra layer — a mapping that changes nothing is code to maintain for no benefit.
- **No interface just to comply with SOLID.** An interface earns its place by enabling something real, not by completing a pattern checklist.
- **No hook or wrapper that only forwards.** A wrapper that adds no behaviour, validation, or translation is indirection with no payoff — call the thing directly.
- **No config for every small constant.** A constant that never changes per environment is code, not configuration — promoting it to config only spreads the definition.
- **Do not force a service to have a port/interface if the concrete dependency fits.** A single concrete dependency with no second implementation and no testing need does not need an abstraction in front of it.
- **Allow abstraction for a real reason:** a genuine I/O boundary (database, network, filesystem), multiple implementations, a testing need (a fake instead of the real thing), or another real technical reason — not speculation about what might change.

- **Duplication is judged by meaning, not shape.** Share code when the copies are the same business rule, with the same responsibility and the same reason to change. Code that only looks alike but serves independent needs that may change differently stays separate. Prefer simple composition over a shared base class or a configurable engine.
- **Split a file by responsibility, not by line count.** A long file with one cohesive job stays whole; a file that mixes unrelated jobs is split along those jobs.

## Attribution

Ideas here are paraphrased from MIT-licensed sources: the `code-architecture` skill in curiositech/some_claude_skills (flowchart, dependency rule, feature-based layout, barrel exports, circular-dependency fixes, SOLID at module level, ADR template) and the `architecture-patterns` skill in wshobson/agents (dependency inward, ports/adapters, bounded context, in-memory test gate). The spine and ADR approach is paraphrased from BMad-METHOD ideas only — BMad's LICENSE file reads MIT, but only ideas are used here, paraphrased, with attribution; no BMad text is reproduced. No source text is copied verbatim at length. Examples are rewritten for a generic React + Vite frontend and Java + Spring Boot backend; `com.example.*` is used throughout so this file stays generic and is not tied to any one project.
