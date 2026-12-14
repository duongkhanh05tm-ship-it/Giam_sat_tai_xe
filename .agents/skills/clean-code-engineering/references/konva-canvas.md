# Konva / Canvas 2D — Performance and Memory Rules

Applies to any 2D canvas editor (Konva, raw Canvas 2D, or a similar scene graph).
Rules are marked **MUST** (violation = block the change), **SHOULD** (violation needs a
one-line reason), or **EXCEPTION** (allowed with a reason on record). No hard line-count
limits and no coverage percentage are used as gates anywhere in this skill.

All code snippets in this file are EXAMPLES, not code to copy verbatim — adapt them to
the editor at hand.

## 1. Node and layer reuse (MUST)

- Never create nodes inside the render/draw loop — creating a node per frame is the
  most common canvas performance bug, because allocation plus garbage collection
  competes with every frame.
- Create each node once, then update its attributes (`x`, `y`, `fill`, `points`, …)
  on pointer events or state changes.
- Reuse layers: one layer per stable concern (background, shapes, handles, overlay),
  created at editor setup, never recreated per interaction.
- When a shape is removed, destroy its node and remove its listeners — orphaned nodes
  and listeners are the #1 source of canvas memory leaks, because the scene graph
  keeps them alive even after they leave the screen.

```ts
// EXAMPLE — update, don't recreate
function moveShape(shape: Konva.Shape, x: number, y: number): void {
  shape.setAttrs({ x, y }); // same node, new attributes
}

function removeShape(shape: Konva.Shape): void {
  shape.off();      // remove listeners first
  shape.destroy();  // then remove the node
}
```

## 2. Cache static layers (SHOULD)

- Cache static layers with `layer.cache()` (Konva) or an offscreen canvas (raw Canvas 2D)
  — a cached layer is one bitmap blit instead of hundreds of draw calls.
- Redraw only dirty nodes or dirty layers; never redraw the whole stage on every
  pointer move.
- Invalidate a cache only when its content actually changes, and re-cache immediately
  after — a stale cache is a wrong picture, an uncached static layer is wasted work.

```ts
// EXAMPLE — cache once, redraw only what moved
backgroundLayer.cache();
shapeLayer.batchDraw(); // redraws only the shape layer, not the whole stage
```

## 3. On-demand rendering

Render only when something changed. Prefer the framework's built-in scheduling —
Konva's `layer.batchDraw()` / `stage.batchDraw()` coalesces multiple changes into one
draw — over hand-rolled loops. A continuous `requestAnimationFrame` loop that redraws
every frame whether or not anything changed is wasted work; do not run one.

- Schedule a draw only when the scene is dirty, and coalesce multiple changes into
  one frame — if a frame is already scheduled, queue the change, don't schedule
  another. (SHOULD)
- Never run two render loops for the same editor, and never redraw when idle — no
  change means no draw. (SHOULD)
- Cancel any pending frame and dispose the editor on unmount — a frame that survives
  unmount keeps drawing (and leaking) forever. (MUST)
- Never drive redraws with `setInterval` — intervals fire whether or not the browser
  is ready to paint, so they waste frames and fight the compositor. (SHOULD)
- A real animation that genuinely needs a frame loop MAY run continuously — but only
  while the animation is active, and it must stop when the animation ends.
  (EXCEPTION)

```ts
// EXAMPLE — dirty flag + one scheduled frame, nothing when idle
let frameId = 0;
let dirty = false;

function requestDraw(): void {
  if (dirty) return; // a frame is already scheduled — coalesce
  dirty = true;
  frameId = requestAnimationFrame(() => {
    dirty = false;
    applyPendingUpdates();
    layer.batchDraw(); // Konva coalesces; raw canvas: a single draw call
  });
}

// Call requestDraw() on state changes only — pointer moves, edits, resizes.
// On unmount:
cancelAnimationFrame(frameId);
```

## 4. Events

- Prefer event delegation on the layer or stage over per-node listeners when there are
  many nodes — one listener that resolves the target beats hundreds of listeners that
  each need attaching, detaching, and garbage collection. (SHOULD)
- Throttle `pointermove` handlers (e.g. to one update per animation frame) — pointer
  events can fire faster than the screen refreshes, so unthrottled handlers do
  redundant work per frame. (SHOULD)
- Never do heavy work inside a pointer handler: no layout, no image decode, no network
  fetch, no full-scene recompute — record the intent, then do the work in the frame
  callback. (SHOULD)

## 5. Images (SHOULD)

- Never load oversized textures: size each image to (at most) its display size before
  use — a 4000 px photo drawn at 200 px still costs the full decode and memory.
- Decode once, reuse the decoded image object for every draw; never decode the same
  source twice. `createImageBitmap` and `image.decode()` are options where supported
  and measurably beneficial — never required, and never forced where support is
  uncertain.
- Use `drawImage` with explicit source and destination rectangles, so scaling is
  deliberate instead of accidental.
- Handle `devicePixelRatio` explicitly: scale the stage (or backing store) by the DPR
  and draw at that resolution — never just upscale a low-resolution canvas, which
  blurs the output without saving any work.

## 6. Pixel processing (SHOULD)

- Per-pixel work is expensive: prefer GPU / canvas operations (draw calls, compositing,
  transforms) over manual pixel loops, and cache the result instead of recomputing it.
- Avoid `getImageData` / `putImageData` per frame — read pixels once, work on the
  result, and reuse it until the source changes.
- Work at display resolution, not source resolution — downscale once before any
  per-pixel pass, so the pass costs scale with what is shown, not with the camera file.
- A Worker or OffscreenCanvas is an option only when the benefit is proven by
  measurement and compatibility is checked — never a requirement, and never assumed
  available.

## 7. Object URLs and canvas memory

- Every object URL has a lifecycle: create it, use it, then `URL.revokeObjectURL` when
  done — on replace and on unmount. A URL that is never revoked keeps its blob alive
  for the life of the page. (MUST)
- Cap canvas dimensions: a backing store costs width × height × DPR² × 4 bytes, so a
  large canvas at a high DPR is megabytes per layer — size canvases to what is
  displayed and no larger. (SHOULD)
- Release cached canvases and retained bitmaps when they are no longer needed, and in
  `dispose()` — a cache that outlives its editor is a leak. (MUST)
- Watch retained bitmaps over a session: bitmaps held by caches, undo stacks, or
  closures add up silently; if memory grows across repeated edits, a retained bitmap
  is the first suspect. (SHOULD)

## 8. Mask rendering (SHOULD)

- Masks are raster: render a mask to an offscreen canvas once and reuse the bitmap —
  never re-rasterize the same mask geometry on every frame.
- Invalidate the rasterized mask only when the mask geometry changes; a color or
  opacity change reuses the same raster.
- Clip deliberately, not per-pixel per frame: use `globalCompositeOperation` or a clip
  path for the mask, and keep the mask bitmap cached between draws.
- Keep one source of truth for a mask: vector geometry (re-rasterized on
  change) or a hand-painted raster, never two independently edited copies —
  they drift apart, and undo/redo restores only one of them.

## 9. Memory and disposal

- Track what you allocate: nodes, cached canvases, image objects, listeners — if you
  cannot list them, you cannot free them. (SHOULD)
- Provide a `dispose()` path for every editor session that destroys nodes, clears
  caches, revokes object URLs, and removes listeners; call it on unmount. (MUST)
- Watch for retained references in closures and undo stacks: a closure that captures
  a node keeps the whole scene alive, and an undo stack holding a full stage snapshot
  per keystroke grows without bound. (MUST)
- Cap undo history (keep a bounded number of entries) and store deltas where the
  state is large, not full snapshots. (SHOULD)

## 10. Layout thrashing (SHOULD)

- Batch DOM reads, then batch DOM writes — never interleave a read and a write inside
  a loop, because each read after a write forces a synchronous layout.
- Keep canvas sizing (e.g. a `ResizeObserver` callback that sets width/height) separate
  from drawing — resize once, then redraw once, never resize-then-draw per event.

## 11. Hit detection (SHOULD)

- Keep hit graphs small: disable hit detection on purely decorative nodes (Konva:
  `listening: false`) — every listening node adds work to every pointer event.
- Simplify hit areas for dense scenes: use a bounding box or a coarse polygon instead
  of a pixel-perfect path when the scene has hundreds of overlapping shapes.

## 12. Measure first (SHOULD)

- Measure-before-optimization lives in performance.md — this file adds only the
  canvas-specific note: profile frame duration, draw-call count, and memory over a
  session before optimizing, and label any performance claim MEASURED (with the
  numbers and the setup), ESTIMATED (a reasoned guess, with a revisit trigger), or
  NOT_VERIFIED.

## 13. Common pitfalls

- Creating nodes per frame instead of reusing them.
- Redrawing the full stage on every `mousemove`.
- Running a continuous `requestAnimationFrame` loop when nothing is animating.
- Leaving a static background uncached.
- Attaching listeners that are never removed.
- Loading images at full camera resolution for a small on-screen size.
- Holding a full stage snapshot per keystroke in the undo stack.
- Driving redraws with `setInterval` instead of `requestAnimationFrame`.
- Forgetting to cancel a pending frame (or dispose the editor) on unmount.
- Upscaling a low-resolution canvas instead of sizing the backing store by DPR.
- Doing layout, image decode, or network work inside a pointer handler.
- Re-rasterizing a mask every frame instead of caching its bitmap.
- Creating object URLs and never revoking them.
- Allocating a full-resolution canvas for a small display size.

---
*Written fresh for this skill — no upstream source*
