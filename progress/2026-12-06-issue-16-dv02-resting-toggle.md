## 2026-12-06 · #16 (DV-02) · resting probes get a toggle, off by default · implementer (Opus 5.5)

Did (Dennis on #212: "Add a toggle"):
- **The setting:** `DDGISettings.probeResting`, live, read every frame (`packages/ddgi/src/settings.ts`, `ddgi-technique.ts`), **off by default**. A watch of 1,960 frames showed that even a reported change rests short: the field's bounce light is still building when the probes rest.
- **Viewer:** the boxes "Settled probes rest when the scene is still" (`resting=on`) and "Don't tell DDGI what changed" (`changes=hidden`, a review aid that hands DDGI no scene changes), both live (`apps/viewer/src/ui/*`, `techniques/ddgi-technique.ts`).
- **`ddgi-resting` check 4:** with the setting off, a still scene lists the whole batch with nothing resting, and the hidden glow ends within 2% of a reported run, also off.
- **Docs:** `docs/api/platform.md` (DDGI's API lives there; there is no `docs/api/ddgi.md`), the decision, the design doc, the divergence row and a note.

Verified (RTX 3060 Laptop, headless Chrome 158, no bench lock):
- `ddgi-resting` passes.
- With resting off: 64 of 64 probes listed every still frame, 0 resting, and the hidden glow 0.66% from the reported run (0.33% measured before resting existed).
- Lint, typecheck and tests pass.

Not verified: the viewer boxes by eye (only unit-tested through the URL round-trip). After the default flip, `ddgi-feedback`, `ddgi-change-still`, `ddgi-schedule-reduction`, `ddgi-wgsl-units`, `platform-recompiles`, `ddgi-warmup` and `ddgi-furnace` were rerun and pass; the other pages were not (with resting off they run main's code path).

Numbers:
- Crate glow on two-room, resting on, against a run with resting off:
  - at 7.7 s after the change: reported +10%, hidden +5%;
  - at 33 s after the change: reported −5.4%, hidden −14%.
- The two runs with resting off (reported and hidden) agree within 0.03% at both times.

Next (lead): handle the bounce build-up before resting by default. Wait longer after a change, or wake a probe whose re-checks keep coming in above its stored light. Then Dennis's look. The viewer's stats box doesn't show "probes listed" or "probes resting" yet.
