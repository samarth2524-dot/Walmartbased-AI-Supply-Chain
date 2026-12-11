"""Download Walmart M5 via the Kaggle API (needs ~/.kaggle/kaggle.json and accepting the competition rules), else print manual steps."""
import subprocess, sys, zipfile
from pathlib import Path
raw = Path(__file__).resolve().parent.parent / "data" / "raw"
try:
    subprocess.run([sys.executable, "-m", "kaggle", "competitions", "download", "-c", "m5-forecasting-accuracy", "-p", str(raw)], check=True)
    z = raw / "m5-forecasting-accuracy.zip"; zipfile.ZipFile(z).extractall(raw); z.unlink(); print("M5 ready in", raw)
except Exception as e:
    print("Automatic download failed:", e, "\nManual: download calendar.csv, sell_prices.csv and sales_train_evaluation.csv from\nhttps://www.kaggle.com/competitions/m5-forecasting-accuracy/data and put them in", raw)
