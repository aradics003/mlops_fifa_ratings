import pandas as pd

def money_to_number(value):
    if isinstance(value, str):
        value = value.replace("M", "000000")
        value = value.replace("K", "000")
        value = value.replace('.', '')
        value = value.replace('€', '')
        return value
    return value  # in case of NaN or None

def to_days_until(val):
    ref_date = pd.Timestamp('2022-09-01')
    if pd.isna(val):
        return 0.0
    try:
        if val.strip().isdigit():
            dt = pd.Timestamp(f"{val}-06-30")
        else:
            dt = pd.to_datetime(val, errors='coerce')
        if pd.isna(dt) or dt < ref_date:
            return 0.0
        return (dt - ref_date).days
    except Exception:
        return 0.0