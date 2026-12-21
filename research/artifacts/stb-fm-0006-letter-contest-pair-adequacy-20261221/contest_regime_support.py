"""Training support proportion for complementary OOF consistency penalties."""
def regime_share(dose_groups, regime_groups):
    if min(dose_groups,regime_groups)<0:
        raise ValueError('group counts must be nonnegative')
    total=dose_groups+regime_groups
    return regime_groups/total if total else 0.
