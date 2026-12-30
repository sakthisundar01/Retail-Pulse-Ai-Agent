import os
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "forecasting_ads.xlsx"

# Tests never call a real LLM and always use the committed dataset.
os.environ["DATA_PATH"] = str(DATA)
os.environ["LLM_PROVIDER"] = "none"


@pytest.fixture(scope="session")
def ads():
    from app.data import load_ads

    return load_ads(DATA)


@pytest.fixture(scope="session")
def answer_key():
    """The planted stories. Only the tests read this sheet; the app never does."""
    return pd.read_excel(DATA, sheet_name="answer_key")


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)
