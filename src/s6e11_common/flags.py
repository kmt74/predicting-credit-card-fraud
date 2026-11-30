"""Dataset flag schema only; no externally chosen zero-zone thresholds."""
FLAGS=['is_new_merchant','is_foreign_transaction','used_vpn','ip_country_mismatch',
       'billing_shipping_mismatch','is_ai_generated_scam_attempt']


def binary_flag(series):
    values=series.astype(str).str.lower().str.strip()
    result=values.map({'true':1,'false':0,'0':0,'1':1,'0.0':0,'1.0':1})
    if result.isna().any():raise ValueError(f'Unexpected boolean encoding in {series.name}')
    return result.to_numpy(dtype=bool)
