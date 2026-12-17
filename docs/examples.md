# Examples

Open examples with **File → Open example project**. Each opens in a new tab.

| Menu section | Example                         | Contents                                                                 |
| ------------ | ------------------------------- | ------------------------------------------------------------------------ |
| Basics       | Getting Started Project         | A small Python-model network with editable input and imaging footprints. |
| Network      | Sinus Offset External Simulator | Five sine-wave units with additive input offsets.                        |

Installed substrate plugins register their own model-specific examples in this
menu. A plugin can also provide the application's preferred default example;
without one, the public Python-model example remains available.

Input arrays can drive any compatible network. Biological workflows deliver
them through device plugins and attach imaging or patch-clamp recordings to the
project. See [network types](networks/overview.md),
[static input](input_design/static_input.md), and
[dynamic input](input_design/dynamic_input.md).
