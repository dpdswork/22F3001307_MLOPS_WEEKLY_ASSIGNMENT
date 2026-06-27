from datetime import timedelta

from feast import (
    Project,
    Entity,
    FeatureView,
    Field,
    FileSource,
)

from feast.types import Float32


# -----------------------------------
# Project
# -----------------------------------
project = Project(
    name="feature_repo",
    description="Feature store for the Iris dataset",
)


# -----------------------------------
# Entity
# Each iris sample is uniquely identified by iris_id
# -----------------------------------
iris = Entity(
    name="iris",
    join_keys=["iris_id"],
)


# -----------------------------------
# Data Source
# -----------------------------------
iris_source = FileSource(
    name="iris_source",
    path="../../iris_feast.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)


# -----------------------------------
# Feature View
# -----------------------------------
iris_features = FeatureView(
    name="iris_features",
    entities=[iris],
    ttl=timedelta(days=365),

    schema=[
        Field(name="sepal_length", dtype=Float32),
        Field(name="sepal_width", dtype=Float32),
        Field(name="petal_length", dtype=Float32),
        Field(name="petal_width", dtype=Float32),
    ],

    source=iris_source,
)
