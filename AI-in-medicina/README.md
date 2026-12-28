# AI in Medicine — Temporal readmission risk stratification after heart failure discharge

Design proposal developed for the "AI in Medicine" activity at Scuola Superiore Sant'Anna, Pisa.

## Clinical question

When a patient hospitalized for decompensated heart failure is discharged, the cardiologist must decide not only *whether* to discharge, but with what intensity of follow-up: ordinary outpatient pathway, early visit within 7 days with possible telemonitoring, or extending the stay by 24–48 hours to complete decongestion and therapy titration. Readmission risk is not uniform over time — it concentrates in the first weeks after discharge (the vulnerable phase) — so the system estimates *when* the risk is highest, not only its 30-day value.

## Proposed system

- **Cohort**: index admissions with a primary discharge diagnosis of heart failure (ICD-9-CM 428.0 / 428.1), HFrEF phenotype (LVEF ≤ 40%), adult patients discharged alive.
- **Output**: the conditional (discrete-time) hazard of cardiovascular readmission in five consecutive windows — 0–7, 8–14, 15–30, 31–60 and 61–90 days — plus cumulative incidence at 30 and 90 days, with death treated as a competing risk. The window of maximum risk drives the date of the first follow-up visit.
- **Model**: a single supervised discrete-time survival task with competing risks; each index admission is expanded into one row per time window at risk and one binary classifier (gradient-boosted trees as baseline) estimates the conditional hazard, with the window index as a covariate. Calibration and time-dependent discrimination metrics, patient-level splitting and temporal validation by discharge year.
- **Data retrieval on a clinical knowledge graph (Neo4j)**: cohort anchoring from the discharge diagnosis, phenotyping (LVEF), decongestion trajectory (NT-proBNP and body weight), diuretic intensity, cardiorenal profile, and therapy completeness/reconciliation at ATC class level. At inference time only data available up to discharge (t0) is used, to avoid leakage.
- **Explainability**: local SHAP attributions rendered in clinical language, plus analogous-case retrieval (k-NN over phenotype, decongestion, therapy completeness and renal profile) showing concrete historical admissions and their observed course. The physician remains the sole decision-maker; no action is taken automatically, and estimates are observational, not causal.

## Files

- `Alberto_Anelli_AIinMedicina.pdf` — full design proposal (in Italian): clinical use case, graph-based data retrieval, AI pipeline and user flow, known limitations.
- `dashboard-interattiva.html` — interactive dashboard mockup of the discharge panel (risk over time, contributing factors, analogous cases, therapy).
- `Clinical_Co-pilot_Design_Challenge.docx` — design challenge document.
- `mockup_HF_copilot.png` / `mockup_HF_copilot.svg` — interface mockup.

## Note

This is a design proposal: no real patient data is included, and the system described has not been trained or clinically validated.
