# Network Intrusion Detection System

This repository contains a network intrusion detection workflow built around the CIC-IDS2017 dataset. It includes a preprocessing pipeline for feature engineering and class balancing, plus a live packet capture script that loads a trained model and predicts traffic labels in real time.

## Project Structure

- `data_preprocessing.py` - loads CSV flow data, cleans it, encodes labels, scales features, handles class imbalance, and saves training artifacts.
- `Caputuring_script.py` - captures live traffic with Scapy, reconstructs flow features, and runs inference with the saved model.
- `dataset/` - raw CIC-IDS2017 CSV files used for training.
- `processed/` - generated artifacts such as `X_test.npy`, `y_test.npy`, `scaler.pkl`, `label_encoder.pkl`, and `model.pkl`.
- `sample.pcap` - example capture file for testing packet processing logic.

## Requirements

Install the Python dependencies before running either script:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn scapy joblib python-dotenv
```

## Preprocessing And Training

The preprocessing script expects a combined CIC-IDS style CSV file. Update `DATASET_PATH` in `data_preprocessing.py` to point to your training CSV, then run:

```bash
python data_preprocessing.py
```

This will:

- clean and encode the dataset,
- split it into train and test sets,
- scale features,
- handle class imbalance,
- save the processed arrays in `processed/`, and
- train and save a random forest model as `processed/model.pkl`.

## Live Prediction

After preprocessing and training are complete, run the capture script with elevated privileges if required by your OS:

```bash
python Caputuring_script.py
```

The script loads the saved artifacts from `processed/` and predicts the label of live TCP and UDP flows as packets arrive.

## Notes

- The repository ignores generated artifacts, notebook checkpoints, raw PCAP files, and large dataset files so the GitHub push stays clean.
- If you want to commit a small sample dataset for demonstration, place it outside the ignored `dataset/` folder or adjust `.gitignore` accordingly.
- The preprocessing script currently saves `scaler.pkl`, `label_encoder.pkl`, `model.pkl`, and NumPy arrays into `processed/`.
