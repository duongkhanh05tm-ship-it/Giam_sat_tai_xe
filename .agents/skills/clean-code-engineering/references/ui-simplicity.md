# UI Simplicity — Anti-Bloat Principles

> **Scope:** technical principles for keeping user interfaces simple
> without weakening the product. Applies to any project built under
> `clean-code-engineering`.
>
> If a project already has its own UI/UX skill, this file adds technical
> principles and anti-bloat rules only — it does not replace or duplicate
> that skill.

The guiding idea: **simple outside, powerful inside.** The default view
serves the common task with as little friction as possible. The power
stays in the product — one click deeper, not on the front page.

**Tiering:** every rule in this file is a SHOULD unless marked MUST. A
SHOULD violation is a WARNING at most in review, never a BLOCK. MUST
applies only to §12 (never delete backend function to simplify), §13
(never show fake data as real), and §14 (accessibility) — each has a
concrete failure consequence: lost function, hidden failures, or an
interface part of the audience cannot use.

---

These are guiding principles, not a ban on cards, badges, icons, or gradients: use them when they carry information. Reuse the project's existing components and design system, and do not redesign anything outside the task.

## 1. Simple outside, powerful inside

**Rule (SHOULD):** the default view completes the common job in one or two actions.
Power features live one click deeper, never on the front page.

**Why:** the front page is for the task most users do most often; every
extra control there competes with that task.

*Before:* a settings page opens with every option, toggle, and flag
visible at once.
*After:* the page opens with the three actions users actually perform;
everything else sits behind one clearly labeled disclosure.

## 2. Smart defaults

**Rule (SHOULD):** every field and setting ships with the choice most users need.
The user changes it only when they disagree.

**Why:** a good default is an action the user did not have to take. An
empty or arbitrary default turns every first use into configuration work.

## 3. Progressive disclosure

**Rule (SHOULD):** show the next step when it is needed, not every possible step
up front. Advanced controls sit behind one clearly labeled disclosure,
closed by default.

**Why:** users can only act on what they can see, and they can only see
a few things at once. Reveal controls in the order they are needed.

*Example:* a creation flow shows step one, then reveals step two only
after step one is complete — instead of all five steps at once.

## 4. Less text, more action

**Rule (SHOULD):** replace paragraphs with the control itself. Labels are short.
Help text appears only where the action is genuinely ambiguous.

**Why:** users read controls, not explanations. A paragraph describing a
button is a sign the button is unclear — fix the button first.

*Before:* three sentences explaining what "Save draft" does, above the button.
*After:* a button labeled "Save draft". No paragraph.

## 5. Show by user need, not by schema

**Rule (SHOULD):** the main screen shows what the user decides on. Full backend
fields belong in detail or advanced views.

**Why:** the backend schema describes storage, not decisions. Surfacing
every field forces the user to translate the database into their task.

*Example:* an admin list shows name, status, and the one daily action.
Internal IDs and timestamps live in the detail view, not the table.

## 6. No parameter dumps

**Rule (SHOULD):** never put dozens of technical parameters on the main interface
— limits, flags, IDs, debug fields. They belong in Advanced Settings.

**Why:** a wall of parameters makes the common task look dangerous and
the rare task look routine. Both readings are wrong.

*Before:* the main form includes rate limits, retry counts, cache TTLs,
feature flags, and internal identifiers.
*After:* the main form has the fields the task needs; the rest is grouped
under Advanced Settings, closed by default.

## 7. No decoration bloat

**Rule (SHOULD):** no card-in-card nesting, no badge / tooltip / icon / gradient
pile-ups, no explanatory text restating what the control already says.

**Why:** decoration that carries no information is noise; each extra layer, badge, and tooltip raises the cost of finding the real controls.

*Before:* a status card inside a panel inside a card, with a colored badge, an info tooltip, and a gradient header repeating the title.
*After:* one flat section, the status in plain text, no tooltip, no gradient.

## 8. No vanity dashboards

**Rule (SHOULD):** no statistics panels that serve no decision. Every number shown
must answer: "what do I do differently because of this?"

**Why:** a number nobody acts on is not information, it is clutter. It also creates a false sense of monitoring: the screen looks busy while nothing is decided.

*Before:* a dashboard of total counts, lifetime totals, and trend charts on the home screen of a tool used to complete one task.
*After:* the home screen shows the task and, only if it changes the next action, the one number that matters — for example, items waiting for review.

## 9. No duplicate buttons

**Rule (SHOULD):** one action = one button. No two controls doing the same thing
on the same screen.

**Why:** duplicates force a choice that does not exist. The user pauses
to compare two identical actions, and the screen looks unfinished.

*Example:* a toolbar "Save" and a footer "Save changes" on the same form
— keep one, remove the other.

## 10. Short messages

**Rule (SHOULD):** errors and confirmations fit in one short sentence. Technical
detail goes to a log or detail view, never into the main message.

**Why:** the message's job is to tell the user what happened and what to do next. Stack traces, error codes, and internal field names answer a different question, for a different audience.

*Before:* "Error 422: validation failed on field `max_retries` — expected integer in range 0–10, received null at /api/v1/settings (trace …)".
*After:* "Could not save: retry limit is missing." The full detail is one click away in the log view.

## 11. Advanced Settings closed by default

**Rule (SHOULD):** deep configuration sits behind one section, closed by default.
Opening it is never required for the common task.

**Why:** the common path must work without ever seeing advanced config. If a new user has to open Advanced Settings to finish the basic task, the defaults are wrong — fix the defaults, not the user.

## 12. Never simplify by deleting backend function

**Rule (MUST):** if the UI hides a capability, that capability must still exist
and be reachable. Simplifying the surface never means removing the
feature.

**Why:** a simpler-looking product that silently lost features is not simpler — it is broken for the users who depended on those features. Hiding is a presentation decision; removing is a product decision, and the two must never be confused.

*Check:* for every control removed from the default view, confirm where it now lives and that it still works. If there is no answer, it was deleted, not simplified.

## 13. No fake data

**Rule (MUST):** never show placeholder success states, demo numbers, or
simulated content as if real. Empty states say empty.

**Why:** fake data trains users to trust numbers that mean nothing, and it hides real failures behind a convincing screen. A dashboard that looks healthy while the system is broken is worse than a blank one.

*Example:* a list with no items says "No items yet", not a row of sample data. A chart with no data says "No data for this period", not a smooth invented curve.

## 14. Accessibility is not negotiable

**Rule (MUST):** keyboard access, focus states, contrast, and labels are never
removed to reduce element count.

**Why:** simplicity is measured by how easily a person can complete the task — including people who navigate by keyboard, screen reader, or high-contrast settings. An interface that is "simpler" because it dropped labels and focus rings is not simpler; it is unusable for part of its audience.

*Check:* after any simplification pass, verify tab order still works, every control still has a real label, and focus is still visible. If any of these regressed, the simplification went too far.

## 15. When the user asks for more

**Rule (SHOULD):** if the user explicitly asks for a dense or admin view, that is
a requirement, not a violation. Record the request and build it — but
keep the default view simple.

**Why:** these rules describe the default. An explicit request for density (an admin console, a power-user panel, a data-dense operations screen) overrides the default for that view. The override is scoped: the dense view is the exception, and the common view stays simple.

*How to record it:* note who asked, which view, and why — one line in the task or decision log is enough. Then build the dense view as asked, without letting its density leak back into the default view.

---

## Quick checklist (before shipping a screen)

- [ ] The common task takes one or two actions from the default view.
- [ ] Defaults are set; nothing forces configuration on first use.
- [ ] Advanced controls are behind one closed disclosure.
- [ ] No paragraph explains what a button already says.
- [ ] Every number shown changes what the user does next.
- [ ] Each action has exactly one control; messages are one short sentence.
- [ ] Nothing was deleted to look simpler — hidden features are reachable.
- [ ] No placeholder or demo data is presented as real.
- [ ] Keyboard, focus, contrast, and labels still work.

---

*Generic reference for any project using `clean-code-engineering`; no project-specific content.*
