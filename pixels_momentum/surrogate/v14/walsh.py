def coefficients(base, single, interactions):
    # z_i in {0,1}, t_i=(-1)**z_i. Expand z_i=(1-t_i)/2 exactly.
    linear = -(single - base) / 2
    constant = base - linear.sum(0)
    cross = {}
    for (i, j), value in interactions.items():
        w = (value - single[i] - single[j] + base) / 4
        constant += w
        linear[i] -= w
        linear[j] -= w
        cross[i, j] = w
    return constant, linear, cross


def evaluate(bits, coef):
    t = 1.0 - 2.0 * bits
    constant, linear, cross = coef
    result = constant + t @ linear
    for (i, j), v in cross.items():
        result += (t[:, i] * t[:, j])[:, None] * v
    return result
