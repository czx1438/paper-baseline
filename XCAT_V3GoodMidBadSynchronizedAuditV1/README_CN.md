# XCAT V3 synchronized Good/Mid/Bad audit

At step 2500, compare Original, V2, V3-ON, V3-OFF, and Dense Anchor1 on exactly the same patient2 Heart-boundary points. Anchor2 is optional and is accepted only when its internal checkpoint step is also 2500.

Primary groups use Expected descriptor boundary error: Good <2 px, Mid 2-8 px inclusive, Bad >8 px. Overall and the locked large-motion Q4 cohort are both reported. Heart masks are judge-only and patient4 is never read.

Checkpoint and log serialization intervals are recorded but may differ because they do not alter optimization or RNG. Validation interval remains strictly locked.
