# Run analysis

From the project root:

```powershell
.\.venv\Scripts\python analysis\analyze_tinker_runs.py --out analysis_artifacts\latest
```

Outputs:
- `analysis_artifacts/latest/overview.md` (entry point)
- `analysis_artifacts/latest/all/report.md` (combined)
- `analysis_artifacts/latest/task_*/report.md` (per teammate task)

Long-form explanation:
- `analysis/METHODOLOGY_AND_INTERPRETATION.md`
