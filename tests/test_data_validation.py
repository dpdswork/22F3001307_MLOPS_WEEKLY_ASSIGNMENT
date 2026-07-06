import pytest
import pandas as pd
from pathlib import Path
import pandas.api.types as ptypes


# ---------- Fixture ----------
@pytest.fixture(scope="module")
def iris_df():
    """
    Load the Iris dataset once and reuse it across all tests.
    """
    return pd.read_csv("iris.csv")


# ---------- Test 1: Dataset exists ----------
def test_dataset_exists():
    """
    Verify that the dataset file exists.
    """
    assert Path("iris.csv").exists(), "iris.csv does not exist."


# ---------- Test 2: Schema ----------
def test_schema(iris_df):
    """
    Verify that the dataset has the expected columns.
    """
    expected_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "species",
    ]

    assert list(iris_df.columns) == expected_columns


# ---------- Test 3: Missing values ----------
def test_missing_values(iris_df):
    """
    Verify that there are no missing values.
    """
    assert iris_df.isnull().sum().sum() == 0


# ---------- Test 4: Feature data types ----------
def test_feature_types(iris_df):
    """
    Verify that all feature columns are numeric.
    """
    feature_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]

    for column in feature_columns:
        assert ptypes.is_numeric_dtype(
            iris_df[column]
        ), f"{column} is not numeric."


# ---------- Test 5: Target column ----------
def test_species_column(iris_df):
    """
    Verify that the target column exists.
    """
    assert "species" in iris_df.columns


# ---------- Test 6: Species values ----------
def test_species_values(iris_df):
    """
    Verify that only valid Iris species are present.
    """
    expected_species = {
        "setosa",
        "versicolor",
        "virginica",
    }

    assert set(iris_df["species"].unique()) == expected_species


# ---------- Test 7: Feature value ranges ----------
def test_feature_ranges(iris_df):
    """
    Verify that feature values fall within reasonable ranges.
    """

    assert iris_df["sepal_length"].between(4.0, 8.0).all()
    assert iris_df["sepal_width"].between(2.0, 5.0).all()
    assert iris_df["petal_length"].between(1.0, 7.0).all()
    assert iris_df["petal_width"].between(0.0, 3.0).all()


