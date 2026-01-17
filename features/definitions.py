from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32, Int64

# Entity: User/Client
user = Entity(name="user_id", join_keys=["user_id"])

# Source: Reference data for training
reference_source = FileSource(
    path="/home/tensoriz/Modelos/SentinelDrift/data/raw/reference.parquet",
    timestamp_field="timestamp", # Explicitly set
)

# Feature View
user_credit_fv = FeatureView(
    name="user_credit_features",
    entities=[user],
    ttl=timedelta(days=1),
    schema=[
        Field(name="age", dtype=Float32),
        Field(name="income", dtype=Float32),
        Field(name="credit_score", dtype=Float32),
        Field(name="debt_ratio", dtype=Float32),
    ],
    online=True,
    source=reference_source,
)
