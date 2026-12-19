# Simulations

Computational substrates are optional plugins. Each supplies its model editor,
execution backend, settings, examples, and archive codec through NeuroSeq's
network interfaces. Public NeuroSeq includes a small Python-model example that
uses NumPy and requires no separate simulator.

Choose the active network in the project tree, design its input arrays, then use
the Run controls. Available checkpoint, preparation, and model-editing actions
follow the selected network's capabilities. Simulator-specific settings appear
only when their plugin is available.

The input arrays, network definitions, and run data are saved in `.nseq` projects.
If an optional substrate is absent, its saved networks remain unavailable and
retain their archive contents for a later installation of the plugin.

See [external simulators](external_simulators.md) for standalone Python models
and [custom simulators](../developer/custom_simulators.md) for repository-based
substrate integration. Simulator-specific installation and model details belong
to the plugin's documentation.
