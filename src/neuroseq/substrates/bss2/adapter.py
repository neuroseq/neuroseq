"""BrainScaleS-2 (neuromorphic chip): the public adapter.

The implementation is the private package ``neuroseq_bss2``, given on
request. Without it BrainScaleS-2 is listed as unavailable and saved
networks of this kind are kept unchanged.
"""

from neuroseq.core.substrates import private_adapter

KIND = "bss2"

ADAPTER = private_adapter(KIND, "neuroseq_bss2.adapter", "BrainScaleS-2")
