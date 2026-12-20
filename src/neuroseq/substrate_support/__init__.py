"""Shared building blocks for substrates (may use Qt; core may not).

``helper_process``: a backend running blocks in a separate helper process
over the JSON-lines protocol; ``helper_loop``: the helper side of that
protocol, standard library only, to copy next to a helper program.
"""
