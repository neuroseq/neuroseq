"""Substrate-agnostic core of NeuroSeq.

Every neural network a project holds (a simulator model, a Python model, a
BrainScaleS-2 chip, a biological network, a recording) is reached through
the same interface defined here: a neuron registry, capabilities, a
calibration, a lifecycle, and compile/submit of input blocks returning
readouts. Substrate-specific code lives in ``neuroseq.substrates``.

This package imports neither Qt nor simulator nor any substrate package
(enforced by tests/test_import_layering.py). numpy is its only third-party
dependency.
"""
