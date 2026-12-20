# Clarify substrate adapter responsibilities and evaluate simplifying the abstraction

**Is your feature request related to a problem? Please describe.**

The private substrate plugins depend on NeuroSeq throughout their network, model, persistence, device, and GUI modules. `adapter.py` therefore does not isolate those dependencies. Its current role is primarily to define a substrate's identity, create networks, serialize and restore them, and expose optional application integration hooks.

This raises a design question: does a separate adapter class and file provide enough value, or could the same shared contract be expressed more directly? The name "adapter" can also suggest a stronger separation between NeuroSeq and backend code than the implementations currently provide.

Examples include BrainScaleS-2 imports in `network.py`, `plan.py`, and `connection.py`; ELISE imports in `model.py`, `network.py`, and `workflows.py`; and biological-network/device imports across execution, import/export, and GUI modules. These dependencies exist outside tests too.

**Describe the solution you'd like**

Review the abstraction and document the intended responsibilities:

- Preserve the shared contract used for substrate discovery, network creation, and project persistence.
- Decide whether a separate adapter class/file is justified for each plugin.
- If retaining it, document its scope and consider a name such as `SubstratePlugin` or `SubstrateDefinition`.
- Explain how responsibilities are divided between the adapter, network interface, and GUI registration.

**Describe alternatives you've considered**

- Keep `BaseAdapter` and improve the documentation and examples.
- Use a plugin descriptor containing metadata, factories, and serialization functions.
- Move creation and persistence operations onto network classes and retain a smaller registration descriptor.

**Additional context**

`src/neuroseq/core/substrates.py` defines `BaseAdapter`. Any simplification should preserve existing plugin discovery and `.nseq` save/load behavior. Decoupling the underlying backends from NeuroSeq would be a separate architectural decision.
