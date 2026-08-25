from src.data.load_data import load_raw_data, clean_initial_data
from src.features.build_features import (
    build_preprocessing_pipline,
    split_features_target
)

def test_split_features_target():
    df = clean_initial_data(load_raw_data())

    x,y = split_features_target(df) 

    assert "Churn" not in x.columns
    assert len(x) == len(y)
    assert set(y.unique()).issubset({0,1})

def test_preprocessing_pipeline():
    df = clean_initial_data(load_raw_data())
    x,y = split_features_target(df)

    preprocessor = build_preprocessing_pipline()
    transformed_x = preprocessor.fit_transform(x,y)

    assert transformed_x.shape[0] == x.shape[0]
    assert transformed_x.shape[1] > len(x.columns)
