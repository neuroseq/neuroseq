"""ELiSe (sequence-learning rate network): the public adapter.

The implementation is the private package ``neuroseq_elise``, given on
request. Without it ELiSe is listed as unavailable and saved networks of
this kind are kept unchanged.
"""

from neuroseq.core.substrates import private_adapter

KIND = "elise"

ADAPTER = private_adapter(KIND, "neuroseq_elise.adapter", "ELiSe")
