## 2026-12-06 · #10 #12 #17 #18 #19 #25 #29 #31 #109 #121 #181 #192 · record Dennis's decisions of 6 Dec · implementer (Sonnet 5.5)

Did: one file per decision in `docs/decisions/2026-12-06-issue-*.md`, twelve in all, each citing the DECISIONS, SPEC, NOTES or source lines it builds on. For #109, restated the radiance cache's flicker bar (mean 0.21% on Sponza, still camera) where the docs state bars: the SPEC.md "Stability" row and the RC4.1 done-when in TASKS.md (one added sentence each). DDGI's bar is unchanged. Moved no files (#121 is the decision only); changed no code.
Verified: read every linked issue with `gh issue view`. `git diff origin/main -- PROGRESS.md docs/NOTES.md docs/DECISIONS.md` is empty. No GPU work, so none run.
Not verified: nothing was built, so none of the decisions' checks have run. The code comment in `tools/gpu/pages/radiance-cache-flicker-stages/main.ts` still says "DDGI's bar 0.1%" about the 0.21% number; I left it because this change touches no code.
Numbers: none new; the 0.21%, two-room 0.060% and Cornell 0.165% are from NOTES (#109, PR #131).
Next: build #10's example setup, #12, #17 (DV-04 first), and #18; the #121 move (its own task); #181's viewer build. #19 closes as won't-do; #109's moving-camera outliers are #194. The orchestrator comments on and closes the issues.
