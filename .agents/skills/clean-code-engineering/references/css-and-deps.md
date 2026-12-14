# CSS and Dependency Control

Reference for `clean-code-engineering`. Two halves: CSS conflict control
and dependency / dead-code control. Rules use the skill's MUST / SHOULD /
EXCEPTION scale (see `SKILL.md`). Line-count and coverage limits are not
gates here; the canonical statement is in `SKILL.md`.

---

## Part 1 — CSS conflict control

CSS conflicts are usually silent: a class name collides, a global override
leaks, or a dead rule survives long after its markup is gone. These rules keep
styles local, explicit, and removable. Judge every selector by its
specificity, its blast radius (what else it can restyle), and how hard it
is to remove later — not by an absolute ban on any one selector type.

### 1.1 Scoped naming — one convention per project

- **SHOULD:** pick one naming convention per project — CSS Modules or a
  BEM-style convention — and use it consistently. Never mix both in the same
  codebase.
- **MUST:** class names are scoped to their feature or component. A class
  name must not be reusable by accident from another feature.
- **SHOULD:** make the scope visible in the name (feature or component
  prefix), so a reader can tell where a class belongs without opening the
  stylesheet.
- **MUST NOT:** introduce global class names that can collide across
  features (generic names such as `.title`, `.card`, `.button` in a shared
  global stylesheet).

### 1.2 Third-party and shared-component overrides

- **SHOULD:** fix a shared component at the source (the component itself)
  or expose an explicit theme token / variant for it, rather than reaching
  into it from a feature stylesheet. Overrides from a feature are invisible
  to the component's owner and break the next time that component changes.
- **SHOULD:** when an override is genuinely needed, keep it narrow: a
  selector scoped to the feature that needs it, a comment naming the
  component, the reason, and the condition under which it can be removed,
  and the smallest surface that fixes the problem. Prefer feature-scoped
  CSS and avoid unintended global overrides.
- **SHOULD:** keep an override in the stylesheet of the feature that needs
  it, so it is removed with that feature. A shared overrides file is only
  for overrides that several features need.

### 1.3 `!important` — named exception list only

- **SHOULD:** avoid `!important` in feature styles by default. It hides
  the real specificity problem and makes the next fix harder.
- **EXCEPTION:** a short, named exception list is kept in one place (one
  file or one section of the tokens/overrides file). Each entry has a reason
  recorded next to it.
- **SHOULD:** each new exception needs a one-line justification — what it
  overrides, why the normal cascade cannot express it, and when it can be
  removed. An `!important` without a justification is a violation, not an
  exception.

### 1.4 Specificity discipline

- **SHOULD:** prefer flat selectors. One class, or a class with at most one
  simple qualifier, is the default.
- **SHOULD:** avoid deep descendant chains (three or more levels of
  selectors) to reach an element. If a style needs that much targeting, the
  markup or the component structure is probably wrong — fix that instead.
  Judge by blast radius: a chain contained inside one component is less
  risky than one reaching across features.
- **SHOULD:** avoid ID selectors for styling. IDs carry the highest
  specificity and are hard to override later; they are for anchors and
  scripting, not for the cascade. If one is used, keep it scoped to the
  feature and note why a class could not express it.
- **SHOULD:** avoid inline styles, except for genuinely dynamic values
  computed at runtime (colors, positions, sizes derived from state or
  measurements). Static styling belongs in a stylesheet.
- When two rules fight, prefer the one with lower specificity and fix the
  conflict by scoping or renaming — not by adding weight.

### 1.5 CSS lives with its feature

- **SHOULD:** each feature or component owns its stylesheet, colocated with
  the component (same folder). A stylesheet belongs to exactly one feature.
- **SHOULD:** avoid a single giant global stylesheet that every feature
  edits. That file becomes a merge-conflict magnet and a collision surface.
- **SHOULD:** keep design tokens — colors, spacing, radii, typography scale —
  in one tokens file, referenced by name from feature stylesheets. A token
  name describes intent (for example `surface-accent`), not a raw value.
- **MUST NOT:** import another feature's stylesheet from a feature
  stylesheet. A change in one feature would silently restyle another.
  A feature stylesheet may import tokens.

### 1.6 Dead CSS — confirm before removing

- **MUST:** remove a style only after confirming no markup uses it. Search
  the templates and the code that builds class names dynamically (string
  concatenation, conditional class helpers, class-name maps) before deleting.
- **MUST NOT:** delete a class because a static scan flagged it. Static
  scanners cannot see classes assembled at runtime; a scan flag is a lead,
  not a verdict.
- Deletion checklist for CSS: static scan result → grep for the class name
  in templates → grep for dynamic class construction using it → check
  framework conventions (naming-based class discovery, theme slots) →
  then delete.
- **SHOULD:** when a component is deleted, delete its colocated stylesheet
  in the same change. Orphaned stylesheets are the most common source of
  dead CSS.

---

## Part 2 — Dependency and dead-code control

### 2.1 New dependency — check before adding

- Canonical rule (see `SKILL.md`): do not add a dependency when an
  existing library already covers the need. Search the current dependency
  list and the codebase first; an installed library that is merely unused
  in this spot is still the cheaper choice.
- **MUST:** before adding, check the bundle cost (what it adds to the
  delivered size) and the maintenance status (recent releases, open issue
  health, whether it is abandoned). A dependency is a long-term maintenance
  commitment, not a one-line import.
- **MUST NOT:** keep two libraries doing the same job. One library per job:
  if a new library duplicates an existing one, either use the existing one
  or replace it deliberately, in one change, with a migration note — never
  run both side by side indefinitely.
- **SHOULD:** prefer a small, focused library over a large framework-style
  one when only a slice of the large one is needed, and prefer the standard
  library / platform API when it already does the job.

### 2.2 Dead code — never delete on a report alone

- Canonical rule (see `SKILL.md`): never delete code based on an
  unused-report alone. Unused-reports (knip, depcheck, IDE "unused" hints)
  are static guesses. They cannot see dynamic imports, reflection,
  framework conventions, or runtime usage.
- **MUST:** before deleting anything flagged as unused, check all of these:
  1. **Static scan** — the report itself, plus a grep for the symbol name.
  2. **Dynamic-import search** — `import()`, `require()` with computed
     paths, lazy loading, and plugin/entry-point registrations.
  3. **Framework convention check** — naming-based discovery (convention
     over configuration), annotations or decorators that register the code,
     lifecycle hooks, and serialization / reflection usage.
  4. **Runtime / grep check** — references in configuration files, tests,
     scripts, templates, and documentation that exercise the code.
- Only after all four checks come back empty may the code be deleted.
  Deleting on fewer checks is a violation, even if the deletion turns out
  to be safe.
- **SHOULD:** when in doubt, keep the code and record the doubt in one line
  (a comment or a review note) instead of deleting it silently. Deletion is
  cheap to redo; restoring accidentally deleted behavior is not.

### 2.3 Abstraction control — no single-caller wrappers

- Canonical rule (see `SKILL.md`): do not build speculative abstraction
  before a second caller.
- **SHOULD:** during review, count abstractions with a single caller and
  flag them. The question to ask is: "what does this abstraction let us do
  that we could not do without it?" If the answer is nothing concrete,
  inline it.
- **EXCEPTION:** a repository interface from the first implementation is
  allowed (it isolates storage), and a seam created explicitly to make a
  hard-to-test boundary testable is allowed — both with a one-line reason
  recorded at the site.

### 2.4 Dependency audit — periodic, pinned, one tool per job

- **SHOULD:** audit `package.json` / `pom.xml` periodically for unused or
  duplicated dependencies. "Periodically" means on a schedule the team
  agrees (for example at the end of a work cycle), not ad hoc.
- Check commands (full usage in `references/checks.md`):
  - Frontend unused files / exports / dependencies: `knip`
    (preferred; `depcheck` is a subset — use knip unless depcheck is
    already wired in).
  - Backend unused dependencies: `mvn dependency:analyze`.
- **MUST:** pin the versions of check tools (knip, depcheck, and any
  Maven plugin version) so a check run is reproducible. An unpinned check
  tool can change its verdict between runs without any code changing.
- **SHOULD NOT:** run two tools that do the same check job in the same gate
  (for example knip and depcheck both reporting unused dependencies):
  their verdicts can conflict. A second tool is fine when it covers a
  different scope or kind of failure, during a migration, or for another
  stated technical reason.
- Treat an audit finding the same way as an unused-code report: a lead to
  verify with the deletion checklist in §2.2, never a deletion order by
  itself.

---

## Attribution

- The dependency and dead-code rules summarize the check tools named in
  this file (knip, depcheck, `mvn dependency:analyze`); each tool keeps
  its own license. The no-speculative-abstraction rule is defined in
  `SKILL.md`.
- The CSS conflict half is written fresh for this skill; no third-party
  source was adapted for it.
- No source text is copied verbatim. All borrowed ideas are paraphrased.
