# CISC7204 Class G Team 05 Final Project

## Research question
Within each room type, how do English-review topic mention shares differ across lower, middle and higher advertised price groups?

## Main results
The fixed sample contains 1,247 listings and 14,827 eligible English reviews. Location peaks in the middle group in both room types. Private-room cleanliness and space point estimates decrease across groups. Host-service differences are modest. Topic mentions describe content, not sentiment, satisfaction or causal price effects.

## Contents
- `data/raw`: complete source listings and reviews, compressed CSV.
- `models/lid.176.bin`: fastText language-identification model, with source/hash in input-manifest.json.
- `analysis_core.py`, `run_project.py`: preparation, frozen topic matching, listing-weighted summaries and plots.
- `notebooks`: overall analysis and six independently runnable module notebooks.
- `modules`: per-module summary CSV and figures.
- `labels`, `audit_inputs`: frozen dictionaries and the saved AI reference evaluation inputs.
- `results`: sample flow, group tables, reference evaluation, computational checks and provenance.
- `CODEBOOK.md`: field definitions and analytical interpretation.
- `team_completion.json`: coordinator-confirmed member completion and evidence provenance.

## Installation
Python 3.12 is recommended. Run from this project folder. Create a local environment with `python -m venv .venv`, activate it, and install `python -m pip install -r requirements.txt`. For notebooks also install `python -m pip install jupyterlab ipykernel`. Dependencies belong in this local environment.

## Reproduction
Run `python run_project.py` to reproduce every module and result table. Run `python run_project.py --module M01` for the coordinator's Location module. Modules M02 through M06 work in the same way. Open `notebooks/00_Project_Overview.ipynb` or an individual module notebook in Jupyter and run all cells. Each notebook finds the project folder automatically.
The complete Moodle archive includes the source data and language model. A public repository may use `python fetch_inputs.py` to fetch them from the original sources, followed by `python reconstruct_audits.py` if audit inputs need reconstruction. Exact URLs and SHA-256 hashes are in input-manifest.json. Do not silently substitute a newer Inside Airbnb snapshot.

## Expected checks
Listings 1,247. Eligible reviews 14,827. Review-ID SHA-256 `a13bab92e13a409d8ba813bc8f698e6f3e1121431381ccc5ff5422b65cf37fef`.
Listing group counts: entire homes 236, 240, 235; private rooms 177, 189, 170. The six-month check retains 916 listings from the fixed 1,247-listing cohort.

## Evidence and interpretation
Team members completed their original division of work, as confirmed by the coordinator on 1 December 2026. The archived quantitative dictionary evaluation uses the existing AI semantic reference: 60 development reviews and a separate 60-review held-out set. Individual returned human labels were not supplied to this build, so no new human agreement score is calculated. This does not change the main listing-level descriptive results.
The review window is 28 June 2025 to 27 June 2026. Prices come from the 27 June 2026 snapshot and may differ from prices paid at the time of the stay. English screening, minimum review coverage, clustering and dictionary errors constrain interpretation.

## Visual design
Truthful: retain denominators, use a common 0–100 percent scale and describe uncertainty. Functional: separate room types and use the same group order. Beautiful: use clear typography, whitespace and restrained colour. Insightful: connect each visual to an explicit comparison and show limitations with the finding.

## Public project links
Repository: https://github.com/zzc1565545/cisc7204-team05-hk-airbnb
Portfolio: https://zzc1565545.github.io/cisc7204-team05-hk-airbnb/
Technical demo: https://zzc1565545.github.io/cisc7204-team05-hk-airbnb/demo.html

## Data and AI disclosure
Data: Inside Airbnb, Hong Kong detailed listings and reviews, 27 June 2026; https://insideairbnb.com/get-the-data/ . Language model: https://fasttext.cc/docs/en/language-identification.html . Preserve upstream terms and attribution. Do not treat third-party data/model files as team-owned material.
OpenAI Codex assisted implementation, reference coding, analysis, writing, charts, documentation, slides and narration. The members remain responsible for interpretation and the submitted work. The narration is synthetic and disclosed as such.

## Reading the figures

[Location by price group](docs/assets/location-comparison.png) · [Cleanliness by price group](docs/assets/cleanliness-comparison.png). Both figures show listing-weighted topic mention rates, split by room type, with 95% bootstrap intervals.

## Portfolio review

A classmate asked, “I can compare the bars, but what do the thin lines mean? Please explain with the Location chart.” The chart caption now explains the thin lines. When Location is selected, a worked example links the middle-price entire-home bar to its interval. See the [interactive figure](https://zzc1565545.github.io/cisc7204-team05-hk-airbnb/#results).
