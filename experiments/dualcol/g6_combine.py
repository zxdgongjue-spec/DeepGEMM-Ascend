"""G6-B1. The permutation belongs to one fixed route plan."""
def compose_rows(valid, inverse):
    return [valid[i] for i in inverse]


def restore(y2, valid, inverse, combined):
    if combined is None:
        return y2.index_select(0, valid).index_select(0, inverse)
    return y2.index_select(0, combined)
