def h1_families(source, embedded):
    """Score input births, deaths and strict cascade edges, and embedding births and deaths."""
    return tuple(edges.numpy() for edges in source[1:4]), embedded[1:3]
