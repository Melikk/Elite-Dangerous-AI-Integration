## Supertonic 3: local review

This patch targets `COVAS-Labs/plugin-supertonic-tts` at `b2e2f798f5b761b7c97d4fcbee3cb749ec1a2877`, not the COVAS core. Save the patch outside the plugin checkout, check out that upstream base in a new local branch, then run `git am <path-to-supertonic-3.patch>`. Do not apply this patch to COVAS:NEXT. For Windows, package with `./pack.ps1` in a Python 3.12 environment. Test Olivia (F4) in English and Russian in COVAS, keeping the original plugin installation available for rollback. No upstream PR or release has been opened.
