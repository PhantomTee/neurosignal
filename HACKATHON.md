# Impact Forge: Summer 2026 Hackathon

**Deadline:** Aug 17, 2026 @ 12:00am GMT+1 (submissions close Sun Aug 16, 6:00 PM CST)
**Format:** Virtual, 48-hour build, teams of 1-4
**Prize:** $6,300+ — 1st place is a YRI Fellowship research placement (worth $1,500/person, up to $6,000/team) + 300 Featherless.ai credits; 2nd = $200 cash; 3rd = $100 cash

## Tracks (pick one)
- **General Innovation** — full-stack web/mobile apps, dev tooling, productivity, automation
- **Computational Research** — scientific computing, math modeling, bio/neuroscience data analysis

## What's provided
- 25 free Featherless.ai inference credits per participant (300 for winning team), access to 30,000+ open-source models (Kimi k3, GLM 5.2, etc.)

## Schedule (CST)
| When | What |
|---|---|
| Fri Aug 14, 6:00 PM | Kickoff |
| Sat–Sun | Build |
| Sun Aug 16, 6:00 PM | Submissions close |
| Sun 7:00 PM – Tue 5:00 PM | Judging |
| Tue Aug 18, evening | Winners announced |

## Judging rubric (60 pts total)
- **Technical Execution & Code Architecture — 20 pts**
  - Code Structure & Quality (10): clean, modular, real error handling, original logic (not templated)
  - API & Compute Integration (10): functional use of Featherless.ai or third-party APIs; advanced inference pipelines score highest
- **Originality & Problem Solving — 10 pts**
- **Utility, Functionality & Real-World Impact — 10 pts**
- **Pitch, Demo & Documentation — 20 pts**
  - 3-Min Video Demo (10)
  - Documentation & Setup (10): README with setup steps, architecture diagram, citations

⚠️ Docs/demo = 20/60 pts, same weight as code architecture. Budget real time for README + video.

## Submission requirements (by Sun 6:00 PM CST)
1. Public GitHub/GitLab repo with README (setup instructions, must actually run)
2. Demo video, <3 min, Loom/YouTube/Vimeo, shows live execution + architecture
3. Short technical writeup: problem, stack, what was hard

## Rules
- Core dev must happen within the 48-hour window (open-source libs/APIs/frameworks OK to use, just can't pre-build the project)
- Max 4 people/team, all prize claimants must be on the Devpost roster
- Broken links / empty repos / private videos = can't be judged, so double-check before submitting

## Our submission progress
- [x] Project idea: **NeuroSignal** — grounded LLM interpretation of EEG band-power anomalies (Computational Research track)
- [x] Pipeline built: synthetic + CSV EEG input, Welch PSD band-power extraction, robust anomaly scoring, Featherless.ai-grounded report + chat, Streamlit UI
- [x] Verified working end-to-end (18 anomalous windows correctly localized around injected synthetic burst)
- [x] Public repo pushed: https://github.com/PhantomTee/neurosignal
- [ ] Get a real Featherless.ai API key and confirm live LLM report/chat works (currently only tested with pipeline, not the actual API call)
- [ ] Record <3 min demo video (show raw traces -> anomaly chart -> generated report -> live chat Q&A)
- [ ] Write/paste technical overview into Devpost submission form (README already has the content, may just need pasting in)
- [ ] Submit on Devpost before deadline

## Contact
- Discord (team matching, announcements, Q&A): https://discord.gg/n9xUjhWhPs
- Email: ayaan.rustagi2010@gmail.com
