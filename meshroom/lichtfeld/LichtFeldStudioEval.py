__version__ = "1.2"

from meshroom.core import desc


class LichtFeldStudioEval(desc.CommandLineNode):
    """
    Train a 3D Gaussian Splatting scene with LichtFeld Studio AND compute
    hold-out evaluation metrics (PSNR, SSIM) during training.

    Same as LichtFeldStudio but exposes `--eval`, `--test-every` and
    `--save-eval-images`. LichtFeld's built-in evaluator holds out every
    Nth image (Mip-NeRF 360 / 3DGS convention when N=8) and, if `--eval`
    is on, computes PSNR + SSIM on those views during training.

    LichtFeld natively writes:
      * `<output>/metrics.csv`        — per-iteration PSNR/SSIM/timing
      * `<output>/metrics_report.txt` — human-readable summary (best/final)
      * `<output>/eval_step_<iter>/`  — if saveEvalImages: GT|render side-by-side PNGs

    LPIPS is NOT computed by LichtFeld — pair this node with a downstream
    `LichtFeldLPIPS` node (renders the held-out views via gsplat and
    computes LPIPS separately) if you need the third standard metric.
    """

    category = "GaussianSplatting"
    documentation = """
        Loads a COLMAP dataset, runs Gaussian Splatting optimization and
        evaluates the trained model on a stride-N hold-out set. The train
        set is 'every image whose index modulo N is not 0'; the test set
        is 'every Nth image'.

        This is a variant of LichtFeldStudio that only adds the three
        --eval-related CLI flags; all other options behave identically.
    """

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
       ("--eval" if node.enableEval.value else None),
       (f"--test-every {node.testEvery.value}" if node.enableEval.value else None),
       ("--save-eval-images" if node.enableEval.value and node.saveEvalImages.value else None),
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

        # ── Evaluation-specific parameters ────────────────────────────────
        desc.BoolParam(
            name="enableEval",
            label="Enable Eval",
            description="Passes --eval to LichtFeld-Studio: hold out every Nth "
                        "image and compute PSNR + SSIM on those during training. "
                        "Metrics are written to metrics.csv / metrics_report.txt "
                        "in the output directory.",
            value=True,
        ),
        desc.IntParam(
            name="testEvery",
            label="Test Every N",
            description="Stride used to select the test set: image index i is a "
                        "test view iff (i mod N) == 0. Convention Mip-NeRF 360 "
                        "and the original 3DGS paper is N=8 (~12.5%% of views "
                        "held out). Passes --test-every N.",
            value=8,
            range=(2, 100, 1),
            enabled=lambda node: node.enableEval.value,
        ),
        desc.BoolParam(
            name="saveEvalImages",
            label="Save Eval Images",
            description="Passes --save-eval-images: write side-by-side GT|render "
                        "PNGs into <output>/eval_step_<iter>/. Useful for visual "
                        "sanity checks but doubles disk usage of eval outputs.",
            value=False,
            enabled=lambda node: node.enableEval.value,
        ),

        # ── Depth priors (wiring only — LichtFeld doesn't consume them yet) ──
        # LichtFeld exposes --save-depth (marked TODO in argument_parser.cpp)
        # but no --load-depth / --depth-prior mode as of the fork's HEAD
        # (commit 1004c084, 2026-04-08). This input is kept as a stub so a
        # DepthAnythingV2 node can already be plugged upstream; when
        # LichtFeld gains a depth-prior CLI flag, the commandLine lambda
        # above just needs one line to forward it.
        desc.File(
            name="depthMaps",
            label="Depth Maps (unused)",
            description="Optional folder or file glob of per-view depth maps "
                        "(typically the 'depthMap' output of a DepthAnythingV2 "
                        "node). Currently ignored by LichtFeld — wiring only.",
            value="",
            advanced=True,
        ),
        desc.File(
            name="normalMaps",
            label="Normal Maps (unused)",
            description="Optional folder or file glob of per-view surface "
                        "normal maps (typically the 'normalMaps' output of a "
                        "StableNormal node). Currently ignored by LichtFeld — "
                        "wiring only.",
            value="",
            advanced=True,
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="Output",
            description="Output directory holding checkpoints, exported splats "
                        "and (with --eval) metrics files.",
            value="{nodeCacheFolder}",
        ),
        desc.File(
            name="metricsCsv",
            label="Metrics CSV",
            description="LichtFeld-native per-iteration metrics "
                        "(columns: iteration, psnr, ssim, time_per_image, num_gaussians). "
                        "Only populated when Enable Eval is on.",
            value="{nodeCacheFolder}/metrics.csv",
        ),
        desc.File(
            name="metricsReport",
            label="Metrics Report",
            description="LichtFeld-native text report with best-of-run and final "
                        "PSNR / SSIM. Only populated when Enable Eval is on.",
            value="{nodeCacheFolder}/metrics_report.txt",
        ),
    ]
