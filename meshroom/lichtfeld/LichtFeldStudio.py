__version__ = "1.0"

from meshroom.core import desc


class LichtFeldStudio(desc.CommandLineNode):
    """
    Train a 3D Gaussian Splatting scene with LichtFeld Studio.

    Wraps the `lichtfeld-studio` executable. Takes a COLMAP dataset directory as
    input and writes checkpoints / exported splats to the node cache folder.

    The executable must be reachable on PATH (or replace the leading token of
    `commandLine` with an absolute path to the binary).
    """

    category = "GaussianSplatting"
    documentation = """
        Loads a COLMAP dataset and runs Gaussian Splatting optimization.
        Strategy, SH degree and Gaussian budget are exposed as parameters.
        Initialization can come from SfM (default), a random point cloud
        (--random), or an existing splat file (--init). Training can also be
        resumed from a checkpoint (--resume).
    """

    # 3DGS optimization is GPU-bound and memory-hungry; a single training job.
    gpu = desc.Level.INTENSIVE
    ram = desc.Level.NORMAL
    cpu = desc.Level.NORMAL

    commandLine = lambda node: " ".join(filter(None, [
        "LichtFeld-Studio --headless",
       f"-d {node.dataPath.value}",
       f"-o {node.output.value}",
       f"-i {node.iter.value}",
       f"--strategy {node.strategy.value}",
       f"--sh-degree {node.shDegree.value}",
       f"--images {node.images.value}",
       (f"--max-cap {node.maxCap.value}" if node.maxCap.value > 0 else None),
       (f'--init "{node.init.value}"' if node.init.value else "--random" if node.random.value else None),
       (f'--resume "{node.resume.value}"' if node.resume.value else None),
       ("--train" if node.train.value else None),
       ]))

    inputs = [
        desc.File(
            name="dataPath",
            label="Data Path",
            description="Path to the training data (COLMAP dataset directory).",
            value="",
        ),
        desc.StringParam(
            name="images",
            label="Images Folder",
            description="Name of the images subfolder inside the dataset.",
            value="images",
        ),
        desc.IntParam(
            name="iter",
            label="Iterations",
            description="Number of training iterations.",
            value=30000,
            range=(1000, 100000, 1000),
        ),
        desc.ChoiceParam(
            name="strategy",
            label="Strategy",
            description="Optimization / densification strategy.",
            value="mrnf",
            values=["mcmc", "mrnf", "igs+"],
            exclusive=True,
        ),
        desc.IntParam(
            name="shDegree",
            label="SH Degree",
            description="Maximum spherical harmonics degree.",
            value=3,
            range=(0, 3, 1),
        ),
        desc.IntParam(
            name="maxCap",
            label="Max Gaussians",
            description="Maximum number of Gaussians (mainly for the mcmc strategy).\n"
                        "Set to 0 to use the strategy's own default (flag omitted).",
            value=0,
            range=(0, 10000000, 10000),
            advanced=True,
        ),
        desc.File(
            name="init",
            label="Init From Splat",
            description="Initialize from an existing splat file (.ply, .sog, .spz, .usd, ...).\n"
                        "Mutually exclusive with random initialization.",
            value="",
            enabled=lambda node: not node.random.value,
        ),
        desc.BoolParam(
            name="random",
            label="Random Init",
            description="Use random initialization instead of the SfM point cloud.\n"
                        "Mutually exclusive with initializing from a splat file.",
            value=False,
            enabled=lambda node: not node.init.value,
        ),
        desc.File(
            name="resume",
            label="Resume Checkpoint",
            description="Resume training from a checkpoint file (.resume).",
            value="",
            advanced=True,
        ),
        desc.BoolParam(
            name="train",
            label="Auto-Start Training",
            description="Automatically start training after the dataset is loaded.",
            value=True,
            advanced=True,
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="Output",
            description="Output directory holding checkpoints and exported splats.",
            value="{nodeCacheFolder}",
        ),
    ]
