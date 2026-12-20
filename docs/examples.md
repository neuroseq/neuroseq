# Examples

Open examples with **File → Open example project**. Each opens in a new tab.

| Menu section | Example                         | Contents                                                                                 |
| ------------ | ------------------------------- | ---------------------------------------------------------------------------------------- |
| Basics       | Getting Started Project         | The preferred plugin example, or a blank workspace with editable input.                  |
| Network      | Sinus Offset External Simulator | Five sine-wave units with additive input offsets; requires the universal example plugin. |

Installed substrate plugins register their own model-specific examples in this
menu. A plugin can also provide the application's preferred default example;
without one, Getting Started opens a blank workspace. The sinus model and
project factory live in `universal_example_neuroseq_plugin`, discovered from
an installed package or its checkout under `substrates/private/`.

Input arrays can drive any compatible network. Biological workflows deliver
them through device plugins and attach imaging or patch-clamp recordings to the
project. See [network types](networks/overview.md),
[static input](input_design/static_input.md), and
[dynamic input](input_design/dynamic_input.md).
