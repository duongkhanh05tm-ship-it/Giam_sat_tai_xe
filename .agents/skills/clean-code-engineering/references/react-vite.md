# React + Vite

Reference for `clean-code-engineering`. Applies to React front ends built as
Vite single-page applications. Rules use the skill's MUST / SHOULD /
EXCEPTION scale: MUST means a violation blocks the work; SHOULD means do it
unless there is a stated reason not to; EXCEPTION means allowed when justified
in review. Code snippets are EXAMPLES only — adapt them to the project.

Line-count limits and coverage gates are defined in `SKILL.md` — neither
applies here. JavaScript examples are fine; TypeScript notes are marked
optional and TypeScript is never required.

---

## 1. Component responsibility

- **MUST — components render and delegate.** A component turns state and props into UI and wires events to handlers. Business logic lives in hooks, services, or utilities — not in the component body.
- **MUST — no fetch + transform + render in one component.** A component that fetches data, reshapes it, and renders it is doing three jobs. Split it: a hook (or service) owns fetching and transformation; the component receives ready-to-render data.
- **MUST — never define a component inside another component.** A nested component is recreated on every parent render, resetting its state and destroying its DOM. Move it to module scope.
- **SHOULD — one responsibility per component.** If describing what a component does needs the word "and" more than once, split it. Small, focused components are easier to test, reuse, and review. A long component is a *review signal*, not a violation: ask whether the length comes from real complexity (a large form, a data table) or from responsibilities that should have been extracted.

EXAMPLE (better — hook owns data, component renders):

```jsx
function ProductList() {
  const { items, isLoading } = useProducts(); // fetch + transform live in the hook
  if (isLoading) return <Spinner />;
  return <ul>{items.map(p => <ProductRow key={p.id} product={p} />)}</ul>;
}
```

---

## 2. Composition over props

- **SHOULD — prefer composition to prop drilling.** When a value only passes through intermediate components to reach a leaf, pass the leaf itself (as `children` or a render prop) or move the state to the component that actually needs it, instead of threading props through every layer.
- **SHOULD — lift state to the lowest common owner.** State belongs in the closest component that shares it with its consumers — no higher. Lifting state to the top of the tree by default forces the whole tree to re-render.
- **SHOULD — avoid boolean-prop sprawl.** A component taking many boolean props (`isCompact isHighlighted isDisabled showHeader ...`) hides several different components behind flags. Split it into separate components, or accept `children` / an explicit variant prop. A few boolean props are fine; a growing flag list is the signal.
- **SHOULD — props are data, not flags for hidden behaviour.** A prop should describe *what* to render, not secretly switch *how* the component works. If a prop changes behaviour in a way a reader of the JSX cannot guess, that behaviour belongs in a different component or an explicit prop name.
- **SHOULD — use compound components for tightly coupled UI.** Tabs, accordions, or menus are easier to use when the parent owns the shared state and children are small, composable parts (`<Tabs><TabList>…</TabList><TabPanels>…</TabPanels></Tabs>`) instead of one mega-component driven by a config object.
- **SHOULD — use context only for genuinely shared, stable data** (theme, authenticated user, locale). Context is not a replacement for passing props to a component that simply needs them, nor a dumping ground for state that belongs in one place.

EXAMPLE (bad — boolean sprawl hiding three components):

```jsx
<Card compact highlighted showActions showHeader showFooter />
```

EXAMPLE (better — composition makes the variants explicit):

```jsx
<Card>
  <CardHeader title="Shoes" />
  <CardBody>…</CardBody>
  <CardActions>…</CardActions>
</Card>
```

---

## 3. Performance priority index

Optimise in this order. Never start with micro-optimisations — a fast function inside a page that downloads too much, fetches in a chain, or re-renders constantly is still slow. Each tier only matters once the tiers above it are in decent shape. Measure before optimising — see `performance.md` for the canonical rule.

### (1) CRITICAL — Eliminate waterfalls

- Fetch independent data in parallel (`Promise.all` / `Promise.allSettled`), never one request waiting on another it does not depend on.
- Start fetching as early as possible and await late: kick off the request before rendering work that does not need the result, and only `await` it where the data is actually used.
- Use `Suspense` boundaries so one slow section does not block the whole page; show a fallback for the pending part only.

### (2) CRITICAL — Bundle size

- Direct import is the default: import the module you need, not a barrel (`index`) re-export. A public API is the set of modules or entry points a feature allows others to use — it does NOT require an `index.js`. Use a barrel only when it gives a real benefit (a small, stable public surface). Deep imports are not banned outright; restrict only access to private implementation or a defined internal boundary. A barrel also forces the bundler to walk the whole module graph, which can add hundreds of milliseconds to build and load.
- Load heavy components on demand with dynamic `import()` — route-level code splitting at minimum, and lazy-load heavy editors (canvas editors, rich text, charts) that most visits never open.
- Defer third-party scripts (analytics, chat widgets) so they never block the first render; load them after the page is interactive.
- Preload a route or chunk on hover/focus of the link that leads to it, so the code is ready by the time the user navigates.

### (3) HIGH — Client data fetching

- Dedupe requests: if the project has a query client (for example TanStack Query or SWR), use it instead of hand-rolled fetch + cache logic. If it has no query client, do not add one just for this — a small shared fetch helper with request deduping is enough.
- Make scroll listeners passive (`{ passive: true }`) so scrolling is never blocked by a listener.
- Keep `localStorage` usage small and versioned: store a version key with the payload, ignore stale versions, and never store large objects that must be parsed on every page load.

### (4) MEDIUM — Re-render optimisation

- Read state inside callbacks via a getter-style accessor (for example a store's `getState()`) instead of subscribing the whole component to state it only needs at event time.
- Derive data during render instead of syncing it with `useEffect` (see §5). Effects that compute values are almost always a bug in disguise.
- Use `startTransition` / `useDeferredValue` for non-urgent updates (search input, filters, live previews) so typing stays responsive while the list catches up.
- Hold transient values that should not trigger a render (timers, previous values, drag state) in `useRef`, not in state.
- Keep effect and callback dependencies primitive where possible; object or array literals recreated each render defeat dependency comparisons.
- Hoist static default props and constants out of the component so they are not recreated on every render.
- Memoisation is covered by the SHOULD rule in §4 — memo is a measured fix, not a default.

### (5) MEDIUM — Rendering

- Long lists: only reach for windowing/virtualisation when a list is *measured* slow. Most lists are fine unvirtualised; windowing adds complexity and accessibility cost, so it needs a measured reason.
- Animations belong on `transform` and `opacity` only. Animating layout properties (width, height, top, left) forces the browser to re-lay-out the page every frame.

### (6) LOW — JavaScript micro-optimisations — LAST

Loop unrolling, manual inlining, clever string tricks: only touch these when profiling shows a hot spot (see `performance.md`). They are the last tier, not the first. A change here that nobody measured is noise.

---

## 4. Memoisation rule

- **SHOULD — no `memo`, `useMemo`, or `useCallback` without a measured reason** (the React case of `performance.md` rule 2). Memoisation is not a default. Add it only when profiling (or a visible symptom such as a lagging input) shows a real re-render problem, and say what was measured — in a comment or in the review — so the next reader knows why it is there.
- **SHOULD — memoise at the right level.** When memoisation is justified, apply it where the expensive work happens (the heavy child, the costly computation), not blanket-wrapped around every component.
- **SHOULD — prefer fixing the cause.** Before adding a memo, check whether the re-render comes from state placed too high, a prop recreated every render, or a derived value computed in an effect. Fixing the cause removes the need for the memo.

EXAMPLE (bad — memo as a habit, no measured reason):

```jsx
const ProductRow = memo(({ product }) => <li>{product.name}</li>);
const total = useMemo(() => items.reduce((a, b) => a + b.price, 0), [items]);
```

EXAMPLE (acceptable — memo after measuring a real bottleneck):

```jsx
// Measured: typing in search re-rendered 200 heavy canvas rows.
// Memoising the row + deferring the filter fixed it.
const CanvasRow = memo(({ row }) => <CanvasRowView row={row} />);
```

---

## 5. State

- **SHOULD — colocate state.** Keep state in the component that uses it. State only moves up when two or more components genuinely share it.
- **SHOULD — lift only when shared.** Lifting state "just in case" spreads re-renders and makes ownership unclear. Add the lift when the second consumer appears, not before.
- **MUST — do not sync props into state with `useEffect`.** If a value can be computed from props (or from other state) during render, compute it during render. Duplicated state drifts: the copy and the source disagree after the next update, and the bug is silent.
- **MUST — no duplicated state that can drift.** One source of truth per fact. If two pieces of state must always agree, one of them should be derived from the other, not kept in sync by hand.

EXAMPLE (bad — prop copied into state, then drifts):

```jsx
function Price({ value }) {
  const [price, setPrice] = useState(value);
  useEffect(() => { setPrice(value); }, [value]);
  return <span>{price}</span>;
}
```

EXAMPLE (better — derive during render):

```jsx
function Price({ value }) {
  return <span>{formatPrice(value)}</span>;
}
```

---

## 6. Effects

- **MUST — effects synchronise with the outside world only.** Network requests, DOM measurements, timers, subscriptions, event listeners: these are effects. Everything else is not.
- **MUST — never use `useEffect` to derive data that can be computed during render.** If the value is a pure function of props or state, compute it in the component body. An effect that sets state from other state causes an extra render and a flash of stale UI.
- **SHOULD — one effect, one synchronisation.** An effect that fetches data *and* subscribes to a socket *and* updates the title is three effects wearing one coat. Split them so each has its own lifecycle and cleanup.
- **SHOULD — always clean up.** Subscriptions, timers, and listeners set up in an effect must be torn down in its cleanup function, or they leak across navigations and StrictMode double-invocation.

EXAMPLE (bad — effect used as a calculator):

```jsx
const [total, setTotal] = useState(0);
useEffect(() => { setTotal(items.reduce((a, b) => a + b.price, 0)); }, [items]);
```

EXAMPLE (better — derived during render; effect reserved for the outside world):

```jsx
const total = items.reduce((a, b) => a + b.price, 0);

useEffect(() => {
  const id = setInterval(refreshStock, 30_000);
  return () => clearInterval(id);
}, []);
```

---

## 7. Async lifecycle

Requests outlive renders: a component can unmount, a query can change, or a
later request can finish first. Rules for async work in effects and handlers:

- **MUST — clean up on unmount and on re-run.** Cancel in-flight work in the effect's cleanup function (abort the request, clear the timer, unsubscribe). A component that sets state after it unmounted — or after its effect re-ran — is writing to a dead lifecycle.
- **MUST — never update state from an expired task.** An old response must not overwrite newer state. Guard every async completion with a request identity or generation counter and ignore responses from superseded requests.
- **SHOULD — use `AbortController` where the API supports it.** Pass its `signal` to `fetch` (or the equivalent) and call `abort()` in cleanup. Aborting does NOT guarantee the server stopped processing — it only signals cancellation and stops the client waiting for the response.
- **SHOULD — protect against races between requests.** When a new request starts (new search text, new filter), the previous one is stale even if it resolves later. The generation guard below covers this; a query client that dedupes and cancels does the same job — do not hand-roll both.

EXAMPLE (generation counter + `AbortController` — only the latest request may update state):

```jsx
const generationRef = useRef(0);

useEffect(() => {
  const generation = ++generationRef.current;
  const controller = new AbortController();
  fetch(`/api/products?q=${query}`, { signal: controller.signal })
    .then(r => r.json())
    .then(data => {
      if (generation !== generationRef.current) return; // superseded — ignore
      setItems(data);
    })
    .catch(err => { if (err.name !== 'AbortError') reportError(err); });
  return () => controller.abort(); // cleanup: unmount or query change
}, [query]);
```

## 8. Vite specifics

- **SHOULD — lazy-load routes with dynamic `import()`.** Each route is its own chunk; the initial bundle only carries what the first screen needs. Use the router's lazy-loading support (for example `React.lazy` with `Suspense`) rather than importing every route eagerly.
- **SHOULD — manual chunks ONLY when bundle analysis shows a measured problem.** Do not hand-tune `build.rollupOptions.output.manualChunks` speculatively. Split a chunk when the analysis proves a specific library or feature is bloating the shared bundle — and name the measurement in a comment.
- **SHOULD — check bundle size with `build.reportCompressedSize`.** Enable it (or the equivalent bundle report) when investigating size; read the compressed sizes, not the raw ones, because that is what users download.
- **SHOULD — keep dev/prod parity in mind.** Behaviour that only works in dev (untransformed imports, dev-only plugins, different environment variables) is a bug waiting for deployment. Verify the production build locally before calling a change done.
- **MUST — no Next.js-only features.** This is a Vite SPA: no server components, no ISR, no `app/` router, no server actions. Patterns copied from Next.js guides that depend on a server runtime do not apply here.
- **SHOULD — import the specific module or function you need** (especially for large libraries such as canvas or date utilities), so the bundler can drop the rest. This is the direct-import default from §3(2): a barrel is only for a small, stable public surface.

EXAMPLE (lazy route):

```jsx
const AdminPage = lazy(() => import('./features/admin/AdminPage'));

<Suspense fallback={<Spinner />}>
  <AdminPage />
</Suspense>
```

## 9. Security and type-safety signals (review signals, not gates)

- **MUST — never render user-controlled HTML unsanitised.**
  `dangerouslySetInnerHTML`, `innerHTML`, or `document.write()` with
  user data is a BLOCK unless a sanitiser runs first. Prefer
  `textContent` or a component that renders the data as text.
- **MUST — never run user-controlled code.** `eval()` and
  `new Function()` with dynamic or user-controlled input are a BLOCK.
- **SHOULD — no floating promises.** An async call with no `await`,
  no `.catch()`, and no handler is a WARNING: its rejection is
  silent. Deliberate fire-and-forget (analytics, prefetch) is fine
  when it has an owner, its failure is handled or logged, and its
  lifecycle ends with the component. It is a BLOCK only when the
  unobserved failure would lose data or skip a security step. An `async` callback inside `forEach` is never awaited —
  use `for...of` or `Promise.all()`.
- **SHOULD — type honestly (TypeScript, optional).** Prefer `unknown`
  over `any` for values that are genuinely unknown, narrow with a
  type guard before use, and justify every `any`, `!` non-null
  assertion, `@ts-ignore`, and `// eslint-disable` in review.
  Enable `strict` mode in `tsconfig.json` for new projects.
- **SHOULD — keep the page accessible.** Semantic HTML, keyboard
  navigation, visible focus, ARIA labels where the element alone
  does not explain itself, and text contrast of at least 4.5:1.
- **Bundle budget, as reference values — never a gate.** For an
  auth-walled Vite SPA, a starting budget is LCP 2500 ms and about
  200 KB of initial JavaScript (gzip) plus 80 KB per route. Measure
  with `build.reportCompressedSize` (§8); if the budget is missed,
  the finding is a WARNING with a measured cause, not a BLOCK.
  Prefer light alternatives for heavy dependencies (for example
  `date-fns` or `dayjs` over `moment`, native `fetch` over a large
  HTTP client, tree-shakeable imports over whole-library imports).

*§9 paraphrases the `code-reviewer` TypeScript rule pack and
`senior-frontend` in alirezarezvani/claude-skills (MIT License).*

---

## Sources

Adapted and paraphrased (not copied verbatim) from:

- Vercel Labs, `agent-skills` — `react-best-practices` and `composition-patterns` (MIT License); MIT is declared in the README and the react-best-practices frontmatter; the repository has no LICENSE file.
- affaan-m, `ECC` — `react-performance` skill (MIT License), itself adapted from Vercel Labs' `react-best-practices`.

Both sources are MIT-licensed; this file paraphrases their ideas in original wording for a generic React + Vite skill. No Next.js / React Server Components content from those sources is included, and no source text is reproduced at length. The Vite-specific guidance in §8 is original to this skill.
