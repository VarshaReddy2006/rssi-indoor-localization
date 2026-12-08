# RSSI-Based Indoor Room Localization

The goal is to predict a room from received signal strength readings and understand which rooms are confused. Six classifiers use the same split and preprocessing. Reports contain accuracy, macro and weighted F1, and per-room precision/recall.

## Dataset
Default data contains 800 synthetic observations across four rooms. To use measured data, supply `python main.py --csv readings.csv` with `rssi_1,rssi_2,...,room` columns and optionally a `session` column for group-based splitting. Keep sessions independent to avoid leakage.

## Results
On the synthetic demo SVM achieved 81.5% and random forest achieved 77.5%. The resume's 79.6% random forest result is NOT reproduced here: it requires the original dataset and split. Do not claim the demo verifies that number. The held-out comparison is exploratory; use a separate final test set when tuning models.

## Run locally
From this project folder, create a virtual environment with `python -m venv .venv`, activate it (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), then run:

```bash
pip install -r requirements.txt
python main.py
```
Generated plots and reports go to `outputs/`. The `example-results/` folder contains results from an actual local demo run.
