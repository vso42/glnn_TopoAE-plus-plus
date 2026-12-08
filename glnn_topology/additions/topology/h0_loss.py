def h0_families(source, embedded):
    """The H0 loss scores the input and embedding minimum spanning trees."""
    return source[0].numpy(), embedded[0]
