"""Use B source margin to rank candidate rescues; never relax eligibility."""
def b_rank(eligible, b_margin):
    if eligible.shape!=b_margin.shape:raise ValueError('incompatible shapes')
    return b_margin,eligible
