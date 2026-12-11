NeuroSeq architecture summary (substrate-agnostic refactor)

NeuroSeq_architecture_summary.docx  human-readable summary with diagrams
NeuroSeq_architecture.pptx          20-slide deck of the same content
                                     (fuller explanations in speaker notes)
diagrams/*.dot                       Graphviz sources of the figures
build_docx.py                        builds the .docx from the rendered figures
build_pptx.py                        builds the .pptx (needs python-pptx)

Rebuild (needs graphviz and python-docx):
  cd .ai_dev/substrate_agnostic_summary
  mkdir -p build && for f in diagrams/*.dot; do dot -Tpng -Gdpi=200 "$f" -o "build/$(basename "${f%.dot}").png"; done
  cp build_docx.py build/ && python3 build/build_docx.py NeuroSeq_architecture_summary.docx
  python3 build_pptx.py build NeuroSeq_architecture.pptx

The detailed implementation handoffs are in ../handoffs/substrate_agnostic_*.txt.
