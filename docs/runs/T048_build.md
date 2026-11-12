# T048 build report · round 1

## Files changed
- `docs/TEAM.md` (modified): Populated `GitHub repository URL` with `https://github.com/mohsinkhandevs/aeroguard-ai2002-group10` and `Streamlit app URL` with ``Local Streamlit deployment (`streamlit run app.py`); cloud deployment not available`` per T048 Steps 4–5.
- `README.md` (modified): Added the private GitHub repository URL and the local Streamlit deployment fallback URL note under `## Team` with verified relative links (`docs/TEAM.md`, `docs/DECISIONS.md`, `docs/DEPLOYMENT.md`).
- `docs/DECISIONS.md` (modified): Recorded the `12 Nov 2026 | T048` decision explaining that the private GitHub repository was created and `main` pushed, while Streamlit Community Cloud deployment (`https://share.streamlit.io`) used the non-blocking Step 5 local fallback because the browser was not already signed in.
- Remote GitHub state (external): Created private repository `mohsinkhandevs/aeroguard-ai2002-group10` (`origin` remote configured and `main` pushed at `8aa21b5`).

## Acceptance criteria (each: met / not met + evidence)
1. **Private repo exists and `main` is pushed, or the fallback is recorded with its reason:** **met** — `gh auth status` confirmed active keyring login as `mohsinkhandevs`; `gh repo create aeroguard-ai2002-group10 --private --source . --remote origin --push` created the repository and pushed `main` (`8aa21b5`) to `origin/main`; `git remote -v` shows `origin` (`https://github.com/mohsinkhandevs/aeroguard-ai2002-group10.git`) and `gh repo view --json visibility,url` returns `{"url":"https://github.com/mohsinkhandevs/aeroguard-ai2002-group10","visibility":"PRIVATE"}`.
2. **Cloud app loads all 4 tabs, or the fallback is recorded; TEAM.md URL rows filled either way:** **met** — Browser inspection of `https://share.streamlit.io` (verified via host-observed `BROWSER_HOST_FACTS` and screenshot `final_step_3.png`) showed the unauthenticated Streamlit Community Cloud landing page (`"Streamlit Community Cloud"` / `"Continue to sign-in"`, `/api/v2/user` HTTP 401), so per `AGENTS.md` §0 rule 7 and T048 Steps 3 & 5 no login or credential entry was performed. The non-blocking fallback (``Local Streamlit deployment (`streamlit run app.py`); cloud deployment not available``) is recorded in `docs/DECISIONS.md`, `docs/TEAM.md`, and `README.md`; `Select-String -Path docs\TEAM.md -Pattern "URL"` shows both URL rows filled, and `aeroguard.ui.about.load_team_info()` parses both URLs cleanly with 3 team members.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `gh auth status` → `0` → `Logged in to github.com account mohsinkhandevs (keyring)` (`repo`, `read:org`, `gist` scopes).
- `gh repo create aeroguard-ai2002-group10 --private --source . --remote origin --push` → `0` → Created `https://github.com/mohsinkhandevs/aeroguard-ai2002-group10` and pushed `HEAD -> main` (`branch 'main' set up to track 'origin/main'`).
- `git remote -v` → `0` → `origin  https://github.com/mohsinkhandevs/aeroguard-ai2002-group10.git` (`fetch` and `push`).
- `gh repo view --json visibility,url` → `0` → `{"url":"https://github.com/mohsinkhandevs/aeroguard-ai2002-group10","visibility":"PRIVATE"}`.
- Browser navigation to `https://share.streamlit.io` (`browser` subagent) → completed without entering credentials → `BROWSER_HOST_FACTS` confirmed `visited_origins: https://share.streamlit.io`, `blocked_origins: none`, and screenshot showed `"Continue to sign-in"` (unauthenticated; stopped immediately per T048 Step 3 & Step 5).
- `Select-String -Path docs\TEAM.md -Pattern "URL"` → `0` → `GitHub repository URL | https://github.com/mohsinkhandevs/aeroguard-ai2002-group10` and ``Streamlit app URL | Local Streamlit deployment (`streamlit run app.py`); cloud deployment not available``.
- `Select-String -Path docs\TEAM.md -Pattern "TODO"` → `0` → Only line 3 instruction note and line 27 (`T056` contribution statement) remain.
- `Select-String -Path README.md -Pattern "## "` → `0` → All 9 required `## ` sections (`Problem`, `Approach`, `Data Note`, `Setup`, `Usage`, `Project Structure`, `Results`, `Team`, `Disclaimer`) intact.
- `.\.venv\Scripts\python.exe -c "from aeroguard.ui.about import load_team_info; meta, df = load_team_info(); print('GH_URL:', meta['GitHub repository URL']); print('APP_URL:', meta['Streamlit app URL']); print('MEMBERS:', len(df))"` → `0` → `GH_URL: https://github.com/mohsinkhandevs/aeroguard-ai2002-group10`, ``APP_URL: Local Streamlit deployment (`streamlit run app.py`); cloud deployment not available``, `MEMBERS: 3`.
- `.\.venv\Scripts\python.exe -m ruff check .` → `0` → `All checks passed!`
- `.\.venv\Scripts\python.exe -m ruff format --check .` → `0` → `78 files already formatted`
- `.\.venv\Scripts\python.exe -m pytest -q` → `0` → `232 passed in 62.66s (0:01:02)`
- `git status --short; Get-Process -Name "*streamlit*" -ErrorAction SilentlyContinue` → `0` → `M README.md`, `M docs/DECISIONS.md`, `M docs/TEAM.md`, `?? docs/runs/T048_build.md`; no lingering Streamlit processes.

## Decisions/deviations (also in DECISIONS.md)
- **T048 (Local Streamlit fallback for cloud URL):** Private GitHub repository creation and initial push of `main` succeeded (`https://github.com/mohsinkhandevs/aeroguard-ai2002-group10`, `PRIVATE`), whereas `https://share.streamlit.io` was not signed in. Applied T048 Step 5 fallback for `Streamlit app URL` (``Local Streamlit deployment (`streamlit run app.py`); cloud deployment not available``) and recorded the reason in `docs/DECISIONS.md`.

## Fixes to earlier work
- None.

## Notes for next agent
- **Orchestrator (after T048 PASS):** `origin` now exists (`https://github.com/mohsinkhandevs/aeroguard-ai2002-group10.git`), so committing T048 and running `git push origin main` will also publish the updated `docs/TEAM.md`, `README.md`, and `docs/DECISIONS.md` to GitHub.
- **T049 (`Capture app screenshots`):** Because T048 used the local Streamlit fallback (no hosted `share.streamlit.io` URL), skip `12_cloud_deployment.png` per T049 (`12_cloud_deployment.png (only if the T048 URL exists)`).
