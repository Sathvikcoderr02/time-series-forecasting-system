from pathlib import Path

from src.trainer import run_training


if __name__ == "__main__":
    data_file = Path("data")
    candidates = list(data_file.glob("*.xlsx")) + list(data_file.glob("*.xls")) + list(data_file.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError("No dataset found in data/. Please add the Excel file and run again.")
    summary = run_training(candidates[0])
    print(summary)
