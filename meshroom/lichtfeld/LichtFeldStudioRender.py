__version__ = "1.0"

from meshroom.core import desc


class LichtFeldStudioRender(desc.CommandLineNode):
    """
    LichtFeld Studio Renderer.
    """

    category = "Gaussian Splatting/LichtFeld"
    documentation = """
        Load a LichtFeld-Studio project and render images corresponding to the camera positions.
    """

    gpu = desc.Level.INTENSIVE
    ram = desc.Level.NORMAL
    cpu = desc.Level.NORMAL

    commandLine = lambda node: " ".join(filter(None, [
        "LichtFeld-Studio eval",
       f"{node.inputFile.value}",
       f"-o {node.internalFolder}",
       f"--eval-images-dir {node.internalFolder}",
        "--eval-all --no-save-eval-images --save-eval-renders"
       ]))

    inputs = [
        desc.File(
            name="inputFile",
            label="Input File",
            description="Path to the input checkpoint file written by the training node",
            value="",
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="Output Folder",
            description="Output directory holding the rendered images.",
            value="{nodeCacheFolder}/renders",
        ),
    ]
