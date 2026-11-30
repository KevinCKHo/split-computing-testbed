# Presentation slides

- `split_computing_talk.pptx` / `.pdf`: EE289 final presentation (10 slides, 7-minute talk + 2-minute Q&A, speaker notes with timings on every slide; about 6.5 minutes spoken).
- Every result carries a label: **Validated** (payload sizes, deterministic), **Preliminary** (checkpoint run of 2026-11-21, server GPU not yet validated), or **Model prediction** (additive latency model, not measured). Numbers come from `results/summary.csv` and `report/final_report.md`; no rerun numbers are included yet.
- `build.js`: pptxgenjs script that generates the deck; `animate.py` then adds the click animations on slide 3 (pptxgenjs cannot write animations). Run `NODE_PATH=<node_modules> SKILL=<pptx skill dir> node build.js out.pptx && python animate.py out.pptx` after `npm install pptxgenjs react-icons react react-dom sharp`. Editing the .pptx directly in PowerPoint is fine too.

- `speech.md` / `.pdf`: slide-by-slide speech script (~800 words, ~6.5 min). `background_primer.md` / `.pdf`: concepts behind the talk, likely Q&A, number cheat sheet.

The slides submitted on Dec 1 are the version presented, so validated rerun numbers go in the final report (Dec 14), not in this deck.
