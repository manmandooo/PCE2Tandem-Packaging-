# PCE-to-Tandem Structure Recommender

Streamlit app for recommending tandem solar-cell structures from a target
PCE or total Jsc. The app packages the notebook workflow into a user-facing
pipeline:

1. Parse target performance and optional structural constraints.
2. Generate intermediate variables with P2Y or J2Y cVAE models.
3. Generate device/composition candidates with the X|Y cVAE model.
4. Apply fixed or bounded structural constraints.
5. Re-evaluate candidates with HGB, XGB, or RF forward models.
6. Rank candidates by target error, current mismatch, training-distribution
   distance, and fold-to-fold prediction variation.

The default forward model is HGB. XGB and RF are also available for comparison.
The app supports Korean and English UI text and recognizes common aliases such
as PVK, perov, perovskite, HTL, ETL, Si, bg, and bandgap.

## Quick Start on Windows

1. Install Python 3.10 or 3.11.
   - During installation, check `Add python.exe to PATH`.
2. Run `setup_windows.bat` once.
3. Run `run_app.bat`.

The browser will open the Streamlit app.

## Manual Setup

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## Main Files

- `app.py`: Streamlit UI.
- `src/real_pipeline.py`: cVAE candidate generation, forward prediction,
  filtering, and ranking.
- `src/query_parser.py`: Korean/English rule-based natural-language parser.
- `src/natural_language.py`: Natural-language recommendation response builder.
- `src/training_data.py`: Training-data upload and HGB retraining utilities.
- `models/`: Packaged cVAE and forward-model files.
- `data/Database.xlsx`: Current training database.
- `rebuild_forward_models.py`: Rebuild RF/HGB/XGB forward models.
- `train_j2y_generator.py`: Train the Jsc-to-intermediate-variable generator.

## Example Input

```text
target Jsc 18, PVK thickness 700 nm and PVK bg 1.68 eV
```

The parser also supports Korean inputs in the app UI.

## Notes

- This app does not use an external LLM.
- Natural-language parsing is rule based.
- Structure generation uses cVAE models.
- Performance prediction uses HGB/XGB/RF forward models.
- Model files are included in this repository. The largest file is under the
  GitHub 100 MB single-file limit, but Git LFS is recommended if model files
  grow in the future.
