__version__ = "1.2"

from meshroom.core import desc


class LichtFeldStudio(desc.CommandLineNode):
    """
    Train a 3D Gaussian Splatting scene with LichtFeld Studio.

    Wraps the `lichtfeld-studio` executable. Takes a COLMAP dataset directory as
    input and writes checkpoints / exported splats to the node cache folder.

    The executable must be reachable on PATH (or replace the leading token of
    `commandLine` with an absolute path to the binary).
    """

    category = "Gaussian Splatting/LichtFeld"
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
        "LichtFeld-Studio --headless --export ply --output-name=model",
       f"-d {node.dataPath.value}",
       f"-o {node.output.value}",
       f"-i {node.iter.value}",
       f"--strategy {node.strategy.value}",
       f"--sh-degree {node.shDegree.value}",
       f"--images {node.images.value}",
       (f"--max-cap {node.maxCap.value}" if node.maxCap.value > 0 else None),
       (f'--init "{node.init.value}"' if node.init.value else "--random" if node.random.value else None),
       (f'--resume "{node.resume.value}"' if node.resume.value else None),
       (f"--stop-at {node.stopAt.value}" if node.stopAt.value > 0 else None),
       (f'--config "{node.configFile.value}"' if node.configFile.value else None),
       ("--no-alpha-as-mask" if not node.useMask.value else None),
       ("--invert-masks" if node.invertMasks.value else None),
       ("--mask-mode ignore" if node.useMask.value and not node.segment.value else None),
       ("--mask-mode segment" if node.segment.value else None),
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
        desc.BoolParam(
            name="useMask",
            label="Use Mask",
            description="Masked-out pixels according to the alpha channel of RGBA images.",
            value=False,
        ),
        desc.BoolParam(
            name="invertMasks",
            label="Invert Masks",
            description="",
            value=False,
        ),
        desc.BoolParam(
            name="segment",
            label="Segment",
            description="",
            value=False,
            enabled=lambda node: node.useMask.value,
        ),
        desc.IntParam(
            name="iter",
            label="Iterations",
            description="Number of training iterations.",
            value=30000,
            range=(1000, 100000, 1000),
        ),
        desc.File(
            name="configFile",
            label="Configuration File",
            description="Configuration File.",
            value="",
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
        desc.IntParam(
            name="stopAt",
            label="Stop At Iteration",
            description="Stop training at iteration N (per-run CLI bound). Set for\n"
                        "chained training splits (e.g. 3 nodes with stopAt=10000,\n"
                        "20000, then unset). The MRNF densification schedule stays\n"
                        "calibrated for `iter` end-to-end; only this run halts early\n"
                        "and writes a `.resume` at N for the next node to pick up.\n"
                        "0 = disabled (train up to `iter`).",
            value=0,
            range=(0, 100000, 1000),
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
            label="Output Folder",
            description="Output directory holding checkpoints and exported splats.",
            value="{nodeCacheFolder}",
        ),
        desc.File(
            name="outputModel",
            label="Output Model",
            description="Output '.ply' model.",
            value="{nodeCacheFolder}/model.ply",
        ),
        desc.File(
            name="checkpointFile",
            label="Checkpoint File",
            description="Path to the checkpoint written by this node. Wire\n"
                        "this into the `resume` input of the next LichtFeldStudio\n"
                        "node when chaining training in multiple stages.",
            value="{nodeCacheFolder}/model.licht",
        ),
    ]
