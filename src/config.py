"""Single source of truth for every project constant.

`config.py` imports nothing from the project and is imported by every other
module. No magic numbers live anywhere else: SEED, paths, the Cyrillic->ascii
rename map, panel invariants, submission constants, and the lag/CV/model param
stubs all originate here.
"""

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42  # any fixed int; single-sourced so every model/split reads one value


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

TRAIN_CSV = RAW_DIR / "train_2.csv"
TEMPLATE_CSV = RAW_DIR / "test_template.csv"
SUBMISSION_CSV = PROJECT_ROOT / "data" / "test.csv"


# --------------------------------------------------------------------------
# Panel invariants (balanced 18,657 stores x 26 months — verified vs the file)
# --------------------------------------------------------------------------
N_STORES = 18657
N_MONTHS = 26
N_ROWS = 485082
FIRST_MONTH = "2023-01"
LAST_MONTH = "2025-02"
TARGET_MONTH = "2025-03"


# --------------------------------------------------------------------------
# Submission format
# --------------------------------------------------------------------------
EXPECTED_SUBMISSION_ROWS = 18657
MAX_SUBMISSION_BYTES = 1_000_000
SUBMISSION_COLUMNS = ["new_id", "rto"]

# Canonical target column name after the Cyrillic->ascii rename. Matches the
# submission column name, so no second rename is needed for output.
TARGET = "rto"


# --------------------------------------------------------------------------
# Cyrillic -> ascii column rename map
# --------------------------------------------------------------------------
# Keys byte-match the train_2.csv header exactly. The 6 quoted header fields
# contain commas (e.g. "Дата открытия, категориальный"); pandas' RFC-4180 C
# parser reads them as single fields. `new_id` keeps its name; `РТО` -> `rto`.
COLUMN_RENAME = {
    "new_id":                                          "new_id",
    "Год":                                             "year",
    "Месяц":                                           "month_num",
    "Среднее количество промо товаров в чеке":          "avg_promo_items",
    "Среднее количество товаров в чеке":                "avg_items",
    "Среднее количество отмен":                         "avg_cancellations",
    "Рабочие часы в день":                             "work_hours",
    "Дата открытия, категориальный":                    "open_date_cat",
    "Торговая площадь, категориальный":                 "area_cat",
    "Населенный пункт":                                "settlement",
    "Регион":                                          "region",
    "Численность населения":                           "population",
    "Количество домохозяйств":                          "households",
    "Трафик пеший, в час":                             "foot_traffic",
    "Трафик авто, в час":                              "car_traffic",
    "Маркетплейсы, доставки, постаматы (100 м)":        "marketplaces_100m",
    "Медицинские уч. и аптеки (300 м)":                 "medical_300m",
    "Школы (300 м)":                                   "schools_300m",
    "Остановки (300 м)":                               "stops_300m",
    "Продуктовые магазины (500 м)":                     "grocery_500m",
    "Пятерочки (500 м)":                               "pyaterochka_500m",
    "Количество касс":                                 "n_checkouts",
    "Флаг алкогольной лицензии":                        "alcohol_license",
    "РТО":                                             "rto",
}


# --------------------------------------------------------------------------
# Feature / CV / model parameter stubs
# --------------------------------------------------------------------------
# These are stubs declared now so no later phase has to change config's
# structure. Consumed from Phase 2 (CV), Phase 3 (features), Phase 4 (models).
LAGS = [1, 2, 3, 6, 12, 13]          # rto lag offsets — used from Phase 3
ROLLING_WINDOWS = [3, 6, 12]         # rolling-window sizes — used from Phase 3
CV_N_FOLDS = 4                       # time-based CV folds — used from Phase 2
CV_MIN_TRAIN = 14                    # min train months per fold — Phase 2
MODEL_PARAMS = {}                    # GBM hyperparameters — filled from Phase 4


# --------------------------------------------------------------------------
# Seed helper
# --------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    """Set every relevant RNG seed for reproducibility.

    Seeds `random`, `numpy`, and `PYTHONHASHSEED`. Model/split `random_state`
    arguments should also be passed `SEED` from this module.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
