from typing import Optional, Type

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_object_dtype,
    is_string_dtype,
)
from pydantic import BaseModel, create_model

JSONABLE = (bool, int, float, str)


def model_from_dataframe(
    df: pd.DataFrame, model_name: str = "RowModel", set_default: bool = True
) -> Type[BaseModel]:
    """
    Create a Pydantic model class describing a single row of `df`, using only JSON types.
    Columns with non-JSON-friendly dtypes (e.g., datetime, categorical) are ignored.

    - bool/boolean -> bool (Optional if nulls present)
    - int/Int64/... -> int (Optional if nulls present)
    - float/Float64 -> float (Optional if nulls present)
    - string/object -> str (Optional if nulls present)
    """
    field_defs = {}

    for col in df.columns:
        s = df[col]
        # Map pandas dtype families to Python types
        if is_bool_dtype(s):
            py_t = bool
        elif is_integer_dtype(s):
            py_t = int
        elif is_float_dtype(s):
            py_t = float
        elif is_string_dtype(s) or is_object_dtype(s):
            # keep it simple: treat object as string
            py_t = str
        else:
            # skip non-JSON friendly columns (datetime, categorical, complex, etc.)
            continue

        # Make field optional if any missing values are present
        has_nulls = bool(s.isna().any())
        ann = Optional[py_t] if has_nulls else py_t
        default = None if has_nulls and set_default else ...

        # Pydantic v2 create_model accepts (type, default) two-tuples per field
        field_defs[col] = (ann, default)

    if not field_defs:
        raise ValueError("No JSON-compatible columns found to build a model.")

    return create_model(model_name, **field_defs)


def replace_nan_with_none(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace({np.nan: None})
