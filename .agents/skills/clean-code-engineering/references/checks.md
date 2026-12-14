# Automated Checks — `references/checks.md`

> **Status:** commands only. Nothing in this file installs a tool, copies a
> script, or registers a hook. Every command is an EXAMPLE: adapt it to the
> project's package manager and tooling before running it. Commands are
> shown script-first (a script already in the project) — see §0. Any `npx`
> form is pinned with `--package <pkg>@<version>` and is usable only when
> the tool is already a project dependency or after a maintainer-approved
> install. Never run a bare `npx <package>`: that downloads code from the
> Internet. Nothing here is a mandatory dependency. "Maintainer-approved" means approved by whoever can approve changes to the project.

## 0. Tool priority — use in this order

1. **Scripts already in the project** (`package.json` scripts, the Maven /
   Gradle build file): `npm run typecheck`, `npm run lint`, `npm test`,
   `mvn verify`. If the script does not exist, the check does not exist
   yet — do not invent one on the spot.
2. **Tools already installed in the project** (a devDependency, a build
   plugin, a configured linter rule). Prefer the cheapest detector that
   catches the failure (a lint rule beats a new dependency; a test beats a
   new binary).
3. **A verified local binary** (e.g. `node_modules/.bin/<tool>`), pinned
   to the version in the project's lockfile.
4. **A new tool install, only if truly needed and only with the project
   maintainer's approval.** A reference command in this file is never, by itself, a
   reason to install anything.

## 1. Principle: pick by failure, not by tool

**SHOULD:** introduce one check per failure the codebase actually exhibits.
Never install the whole set at once. Prefer tools already in the project,
and prefer the cheapest detector that catches the failure (a lint rule
beats a new dependency; a test beats a new binary).

A check earns its place only when all three are true:

1. The failure has been seen in this codebase (a real circular import, a
   real dead export, a real duplicated block) — not merely feared.
2. The check fails loudly when the failure recurs (a report that always
   exits 0 is not a gate; see the jscpd warning in §3).
3. Someone owns its baseline and its ratchet — see §6.

If the codebase does not exhibit the failure, do not add the check.
Unowned checks rot into noise, and noisy gates get ignored or deleted.

## 2. Verification loop (run after every meaningful change)

Adapted from ECC's `verification-loop` skill: six phases, **stop at the
first failing phase** — do not continue to collect more failures. Record
PASS/FAIL per phase, never invent a PASS.

| # | Phase | Frontend example (Vite) | Backend example (Maven) |
|---|-------|-------------------------|-------------------------|
| 1 | Build | `npm run build` | `mvn verify` |
| 2 | Typecheck | `npm run typecheck` (script `"typecheck": "tsc --noEmit"`, backed by the project's local `typescript` devDependency) | compiler via Maven (part of `mvn verify`; use `mvn compiler:compile` to isolate it) |
| 3 | Lint | `npm run lint` | Checkstyle via the Maven Checkstyle plugin |
| 4 | Tests + coverage | `npm test` (Vitest/Jest) + coverage report | `mvn test` + JaCoCo report |
| 5 | Secret check | secret check (Phase 5 note) and `console.log` / `debugger` leftovers | secret check (Phase 5 note) and stray `System.out.println` |
| 6 | Diff review | `git diff --stat`, then read every changed file | same |

**Phase 2 note:** typecheck applies only where TypeScript already exists
in the project. Never add TypeScript to a JavaScript-only project just to
run this phase. Pinned fallback, only when `typescript` is already a
project dependency or after a maintainer-approved install:
`npx --package typescript@<version> tsc --noEmit`. The package is
`typescript` and it provides the `tsc` binary — there is no npm package
named `tsc`, so `npx tsc@<version>` is wrong.

**Phase 4 note:** coverage is a *report*, never a gate. No coverage
percentage blocks a change. A coverage drop is a review signal, not a
failure.

**Phase 5 note:** a regex scan is a smoke check, not secret scanning. Use
the project's own secret scanner first (a pre-commit hook, CI secret
scanning, a configured scanner); run the commands below only when none
exists. They catch obvious leftovers and prove nothing about absence.
They print `file:line` only — never the matched text.

```
# POSIX shell, or Git Bash on Windows (git ships grep, cut)
TOKENS="(^|[^A-Za-z0-9_])sk-[A-Za-z0-9]{32,}|sk-proj-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
ASSIGN="(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)[A-Za-z0-9_]*[\"']?[[:space:]]*[:=][[:space:]]*[\"'][^\"'\$<{[:space:]]{8,}[\"']"
PLACEHOLDER=":[0-9]+:.*(changeme|change[-_]me|example|placeholder|your[-_ ]|dummy|\*{4,})"
grep -rInE "$TOKENS" src | cut -d: -f1,2
grep -rInEi "$ASSIGN" src | grep -viE "$PLACEHOLDER" | cut -d: -f1,2
```

```
# PowerShell (no extra tools). Syntax reviewed, not executed in the review.
$Tokens = '(^|[^A-Za-z0-9_])sk-[A-Za-z0-9]{32,}|sk-proj-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----'
$Assign = '(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)[A-Za-z0-9_]*["'']?\s*[:=]\s*["''][^"''$<{\s]{8,}["'']'
$Skip = 'changeme|change[-_]me|example|placeholder|your[-_ ]|dummy|\*{4,}'
$Files = Get-ChildItem src -Recurse -File -Include *.js,*.jsx,*.ts,*.tsx,*.java,*.properties,*.yml,*.yaml,*.json,*.env
$Files | Select-String -CaseSensitive -Pattern $Tokens | ForEach-Object { "$($_.Path):$($_.LineNumber)" }
$Files | Select-String -Pattern $Assign | Where-Object { $_.Line -notmatch $Skip } | ForEach-Object { "$($_.Path):$($_.LineNumber)" }
```

Reading the hits: a secret inside a comment is still a leak; placeholders
(`changeme`, `<your-key>`, `${VAR}`) and environment lookups
(`process.env.X`, `System.getenv("X")`) are not matched. If a hit is a
real secret, report it at once and leave rotation to the project
maintainer.

**Redaction (MUST):** never print a full secret in a report, log, or
diff. Report file + line + which check matched; at most a short prefix
plus the match length.

### Output format

```
VERIFICATION REPORT
  1. Build:        PASS | FAIL
  2. Typecheck:    PASS | FAIL
  3. Lint:         PASS | FAIL
  4. Tests:        PASS | FAIL (coverage: <report only>)
  5. Security grep: PASS | FAIL
  6. Diff review:  PASS | FAIL
  Overall: READY | NOT READY
```

### Target acceptance (separate section — do not merge with the above)

A local PASS is not proof that the change works where it will run. Record
acceptance per target separately:

- **Local:** PASS / FAIL (from the loop above).
- **Staging:** VERIFIED / NOT PERFORMED (no access) / FAIL.
- **Production:** VERIFIED / NOT PERFORMED (no access) / FAIL.

When you have no access to a target, write `NOT PERFORMED (no access)` and
the next step that is allowed — never claim a target is verified from local
results alone.

## 3. Minimal check set

Add one row at a time, in the order the failures appear. Each row assumes
its version is pinned in the project's lockfile or config; the commands
below show the script-first invocation shape, not a ready-to-paste
install. A pinned `npx --package <pkg>@<version> <binary>` fallback is
usable only when the tool is already a project dependency or after an
maintainer-approved install.

| Tool | Detects | Command (example) | Notes |
|------|---------|-------------------|-------|
| dependency-cruiser | Forbidden import direction (layer/feature), circular imports, orphan modules | `npm run depcruise` (script `"depcruise": "depcruise --config .dependency-cruiser.js src"`); pinned fallback `npx --package dependency-cruiser@<version> depcruise --config .dependency-cruiser.js src` | Prefer over madge (see below). Rules use `from`/`to` path patterns; fails CI on violation. Package `dependency-cruiser`, binary `depcruise`; `--config` names the rules file (in v13+ the default config is found without it). Do not pass `--validate` with a path after it: it takes an optional file argument and can swallow the path. |
| knip | Unused files, exports, dependencies, duplicate exports | `npm run knip` (script `"knip": "knip"`); pinned fallback `npx --package knip@<version> knip` | Replaces depcheck. Configure `entry` / `ignore` in `knip.json`. Package and binary are both `knip`. |
| jscpd | Copy-paste duplication (token sequences) | `npm run jscpd` (script `"jscpd": "jscpd --threshold <percent> src"`); pinned fallback `npx --package jscpd@<version> jscpd --threshold <percent> src` | **WARN:** in the 4.x line, without `--threshold` it always exits 0. A bare `jscpd src` in CI is a report pretending to be a gate. Always set the threshold (config or flag). In 5.x (Rust rewrite) the exit-code default differs — check the installed major version's docs. Package and binary are both `jscpd`. |
| no-restricted-imports (ESLint core) | Imports into a module's private implementation or across a defined internal boundary | ESLint rule `no-restricted-imports` with `patterns` | Cheapest boundary enforcement available. Restrict only paths under a defined internal boundary (e.g. `*/internal/*`, `*/private/*`) or a module's non-public API — do NOT ban deep imports outright: a deep import into a module's public API is allowed. Write a custom message naming the allowed path. |
| import-x/no-cycle (eslint-plugin-import-x) | Circular imports, with in-editor feedback | ESLint rule `import-x/no-cycle` (+ `maxDepth`) | Prefer one cycle detector. A second is fine for a different scope (editor feedback vs CI), during a migration, or for another stated reason; do not run two on the same scope just to do the same job. The plugin namespace is `import-x` (the unmaintained `eslint-plugin-import` used `import/`). |
| Spring Modulith | Module cycles, cross-module access to internal types, undeclared dependencies | One JUnit test: `ApplicationModules.of(App.class).verify()` | No Spring context. Verify by **feature package**, not by layer. **OPTIONAL** — never a required dependency. |
| ArchUnit | Layer violations, cycles between slices, as JUnit tests over compiled classes | JUnit tests, e.g. `layeredArchitecture()` and `slices().should().beFreeOfCycles()` | Use `FreezingArchRule` to baseline legacy violations, then ratchet down. |
| Checkstyle | Complexity budget per method (Java) | Maven/Gradle Checkstyle plugin (`org.apache.maven.plugins:maven-checkstyle-plugin`; checks `CyclomaticComplexity`, `ParameterNumber`) | Start caps at **today's worst function** and ratchet down. Inline disables are blocked. |

**madge — stale, do not adopt:** last release v8.0.0 (August 2024), no
release in 2+ years. It detects circular imports and unused files, but
dependency-cruiser covers the same ground and is actively maintained.
If madge is already in the project, keep it until a failure proves it
inadequate; do not add it to a new project.

**Very new or unproven lint plugins:** trial on one folder first, with a pinned version, and only if the codebase shows failures its rules would catch.

## 4. What NOT to copy

Do not copy a hook, binary, or script from any source repository into a project without reading and approving it first. Enforcement belongs in CI, which behaves the same for every agent and every operating system; hooks that run in only one harness give false confidence in the others. Source tools (verification loop, hooks, eval harnesses) are used here as concepts only.

## 5. Check scripts the project may add later

This skill ships no `scripts/` folder. When a project later adds
its own check scripts, each one MUST satisfy the rules marked MUST below
and SHOULD satisfy the rest:

- **Read-only (MUST):** reads files, prints findings, exits non-zero on
  violation. Must never write, delete, or modify any file, and must
  never call the network.
- **Regression fixtures lock its behavior (MUST)** (the alireza
  `code-reviewer` pattern): sample inputs live in `assets/`, and the
  expected JSON outputs are committed under `expected_outputs/`. If the
  output drifts, the fixture test fails — the script's behavior is
  locked, not its author's memory.
- **Self-contained and auditable (MUST):** standard library only, no
  installer, no downloaded code, no credentials. (SHOULD: short enough
  to read in one sitting, reviewed before first use.)
- **One job per script (SHOULD):** a dependency scanner does not also write
  reports; a report formatter does not also scan. Composition happens
  in CI, not inside the script.

## 6. How to add a new check

1. **Name the failure.** One sentence: what broke, where, and how it
   was noticed. No failure, no check.
2. **Pick the cheapest detector.** A lint rule before a plugin, a plugin
   before a new dependency, a test before a binary.
3. **Pin the version.** Lockfile entry, or pinned
   `npx --package <pkg>@<version> <binary>` — only for a tool already in
   the project or after a maintainer-approved install. Never a bare,
   unpinned install.
4. **Trial on one folder.** Run it where the failure lives; confirm it
   fails on the bad code and passes on the good code.
5. **Record the baseline.** Commit the first run's output (or a frozen
   rule set) so later runs are comparable.
6. **Ratchet.** Tighten the threshold or add the next folder only after
   the current scope is green. Never widen a gate to make it pass.

---

*Attribution: verification-loop concept paraphrased from affaan-m/ECC
(`verification-loop`, MIT); check-script fixture pattern paraphrased from
alirezarezvani/claude-skills (`code-reviewer`, MIT); check-tool menu
paraphrased from mblode/agent-skills (`guardrail-tooling.md`) and the
scout report. All sources MIT; no source text copied at length. This
file is documentation only and installs nothing.*
