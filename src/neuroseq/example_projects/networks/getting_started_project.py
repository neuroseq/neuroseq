"""A runnable example using the public Python-model interface."""

from importlib import resources
from pathlib import Path

import numpy as np

from neuroseq.core.substrates import imaging_ops
from neuroseq.example_projects._registry import preferred_example_project
from neuroseq.example_projects._registry import register_example_project
from neuroseq.example_projects.networks.sinus_offset_project import sinus_offset_project
from neuroseq.processing.cellpose.importer import CellPoseImporter
from neuroseq.project import Project
from neuroseq.segmentation import Segmentation
from neuroseq.segmentation import generate_linear_stimulus_mapping


def sample_segmentation(n_neurons: int) -> Segmentation:
    """Bundled imaging footprints for the sample project's input channels."""
    root = resources.files("neuroseq.resources").joinpath("example_data")
    image = Path(str(root.joinpath("2p_imaging_FOV.png")))
    segmentation = Path(str(root.joinpath("2p_imaging_FOV_seg.npy")))
    importer = CellPoseImporter()
    importer.load_image_file(image)
    importer.load_segmentation_file(segmentation)
    importer.generate_overlay()
    assert importer.segmentation_data is not None
    ids = np.unique(importer.segmentation_data)
    mapping = generate_linear_stimulus_mapping(ids[ids >= 0], offset=0)
    return importer.create_result(
        image,
        {i: mapping[i] for i in range(n_neurons)},
        mapping_strategy="Linear",
        segmentation_path=segmentation,
    )


@register_example_project(
    "Getting Started Project", section="Basics", kind="Python models"
)
def getting_started_project() -> Project:
    """Editable input and a small NumPy simulator, without optional substrates."""
    preferred = preferred_example_project()
    if preferred is not None:
        return preferred
    project = sinus_offset_project()
    ops = imaging_ops()
    if ops is not None:
        ops.set_biological_network_field(
            project, "cell_segmentation", sample_segmentation(5)
        )
    return project
