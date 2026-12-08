## 2026-12-06

- **DDGI's rough-only `giRadiance` fallback stays deferred, tied to the reflections work** (#31, Dennis, 2026-12-06, approving the recommendation). This confirms DECISIONS 2026-11-18 and his 2026-11-19 line, "yeah it can wait. just note it somewhere as a follow up". The fallback is only right at roughness 1, so it is built together with the three adapter's blend with environment specular (SPEC's after-v1 list). *Revisit when:* the reflections work after v1 starts.
