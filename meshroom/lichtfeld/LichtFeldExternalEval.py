"""
LichtFeldExternalEval — Meshroom node
=====================================
Evaluate a LichtFeld-trained 3DGS model on the *same* every-Nth hold-out
that LichtFeld used with `--test-every N`. Renders those held-out views
with `gsplat_render.py` (independent renderer) and computes PSNR / SSIM /
LPIPS with a standard Python metric stack (torch + skimage + lpips).

Why external eval when LichtFeld already reports PSNR + SSIM natively?
  1. LichtFeld does NOT compute LPIPS — the third standard NVS metric.
  2. Having a self-consistent trio (all three from the same renderer +
     same metric implementations) makes cross-method comparison (LichtFeld
     vs gsplat vs other) apples-to-apples.
  3. The LichtFeld-native metrics.csv is still worth checking: any drift
     between the two sets of PSNR / SSIM values usually points to a
     coordinate-convention issue in gsplat_render.

Hold-out set: parsed from the COLMAP images.txt that LichtFeld consumed.
View index i is a test view iff (i mod testEvery) == 0, matching
LichtFeld's own convention in `dataset.hpp` / `training_setup.cpp`. To
stay in sync, set testEvery here to the same value as on the upstream
LichtFeldStudioEval node.
"""

__version__ = "1.0"

import json
import os
import subprocess

from meshroom.core import desc


class LichtFeldExternalEval(desc.Node):

    category = "Gaussian Splatting"
    documentation = __doc__

    gpu = desc.Level.INTENSIVE
    cpu = desc.Level.NORMAL
    ram = desc.Level.NORMAL

    inputs = [
        desc.File(
            name="model",
            label="Model Directory",
            description="Output directory of LichtFeldStudioEval (contains the "
                        "final .ply). Any .ply under this path is accepted; the "
                        "newest one is picked (usually splat_<final_iter>.ply).",
            value="",
        ),
        desc.File(
            name="colmapDataset",
            label="COLMAP Dataset",
            description="Same COLMAP dataset directory that LichtFeld consumed "
                        "(ExportColmap output). Used to read images.txt for the "
                        "view ordering + the images/ subfolder for the ground "
                        "truth.",
            value="",
        ),
        desc.File(
            name="sourceSfM",
            label="Source SfM",
            description="AliceVision SfM (.abc / .sfm) with the full set of "
                        "views and their poses/intrinsics — same one that fed "
                        "ExportColmap. Views' poses drive the render script.",
            value="",
        ),
        desc.IntParam(
            name="testEvery",
            label="Test Every N",
            description="Must match --test-every on the upstream LichtFeld run. "
                        "View index i is a test view iff (i mod N) == 0.",
            value=8,
            range=(2, 100, 1),
        ),
        desc.StringParam(
            name="imagesSubfolder",
            label="Images Subfolder",
            description="Name of the ground-truth images subfolder inside the "
                        "COLMAP dataset. Matches LichtFeld's --images.",
            value="images",
        ),
        desc.ChoiceParam(
            name="lpipsNet",
            label="LPIPS Network",
            description="Backbone for LPIPS: 'alex' (fast, original paper) or "
                        "'vgg' (slower, sometimes better-correlated with HVS).",
            values=["alex", "vgg"],
            value="alex",
            exclusive=True,
        ),
        desc.BoolParam(
            name="saveRenderings",
            label="Save Renderings",
            description="Keep the rendered test-view PNGs in <output>/renderings/. "
                        "Helpful for visual inspection; cleared if disabled.",
            value=True,
        ),
        desc.File(
            name="renderScript",
            label="Render Script",
            description="Path to the render script. Empty = use the "
                        "gsplat_render.py bundled with mrGSplat.",
            value="",
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level for the log output.",
            values=["fatal", "error", "warning", "info", "debug", "trace"],
            value="info",
            exclusive=True,
        ),
    ]

    outputs = [
        desc.File(
            name="metrics",
            label="Metrics JSON",
            description="JSON with per-view and aggregate PSNR / SSIM / LPIPS "
                        "over the held-out views.",
            value="{nodeCacheFolder}/metrics.json",
        ),
        desc.File(
            name="renderings",
            label="Rendered Images",
            description="Directory of rendered test views (only populated if "
                        "Save Renderings is enabled).",
            value="{nodeCacheFolder}/renderings/",
        ),
        desc.File(
            name="testSfM",
            label="Test SfM",
            description="Filtered AliceVision SfM (JSON) with just the held-out "
                        "views, used to drive the render script. Kept for "
                        "traceability.",
            value="{nodeCacheFolder}/test_views.sfm",
        ),
    ]

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_colmap_images_txt(path):
        """
        Return the ordered list of (viewId, filename) as they appear in
        COLMAP's images.txt. Two lines per image; only the first is what
        we care about (id + filename).
        """
        entries = []
        with open(path, "r") as fh:
            it = iter(fh)
            for line in it:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # First line: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
                parts = line.split()
                if len(parts) >= 10:
                    view_id  = parts[0]
                    filename = parts[9]
                    entries.append((view_id, filename))
                    # Skip the second (POINTS2D) line
                    try:
                        next(it)
                    except StopIteration:
                        break
        return entries

    @staticmethod
    def _run(cmd, logger):
        logger.debug("$ " + " ".join(str(c) for c in cmd))
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            logger.info(line.rstrip())
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(
                f"Command failed (exit {proc.returncode}): "
                + " ".join(str(c) for c in cmd)
            )

    @staticmethod
    def _find_ply(model_dir):
        candidates = []
        for root, _, files in os.walk(model_dir):
            for f in files:
                if f.endswith(".ply"):
                    candidates.append(os.path.join(root, f))
        if not candidates:
            raise RuntimeError(f"No .ply found under {model_dir!r}")
        candidates.sort(key=os.path.getmtime)
        return candidates[-1]

    # ── Metric helpers ──────────────────────────────────────────────────

    @staticmethod
    def _load_image_tensor(path, device):
        """
        Return a tensor of shape [1, 3, H, W] in [0, 1] float32.

        EXR / HDR go through OpenImageIO (pyoiio) because Pillow doesn't
        handle OpenEXR. Values are clipped to [0, 1] afterwards to keep
        the comparison LDR-vs-LDR (rendered images from gsplat are in
        [0, 1]). If the GT is truly HDR with important highlights, a
        proper tone-map should replace this clip.
        """
        import numpy as np
        import torch

        ext = os.path.splitext(path)[1].lower()
        if ext in (".exr", ".hdr"):
            import OpenImageIO as oiio
            inp = oiio.ImageInput.open(str(path))
            if inp is None:
                raise RuntimeError(f"OIIO failed to open {path}: {oiio.geterror()}")
            try:
                arr = inp.read_image(format="float")  # [H, W, C], float32
            finally:
                inp.close()
            if arr is None:
                raise RuntimeError(f"OIIO failed to read pixels from {path}: {oiio.geterror()}")
            if arr.ndim == 2:                          # grayscale → RGB
                arr = np.stack([arr] * 3, axis=-1)
            if arr.shape[-1] >= 4:                     # drop alpha if present
                arr = arr[..., :3]
            elif arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            arr = np.clip(arr, 0.0, 1.0)
            tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)) \
                          .permute(2, 0, 1).unsqueeze(0).to(device)
            return tensor

        # LDR path (PNG, JPG, …): Pillow + torchvision.
        from PIL import Image
        import torchvision.transforms.functional as TF
        img = Image.open(path).convert("RGB")
        return TF.to_tensor(img).unsqueeze(0).to(device)   # [1, 3, H, W], [0, 1]

    @staticmethod
    def _psnr(gt, pred):
        import torch
        mse = torch.mean((gt - pred) ** 2)
        if mse == 0:
            return float("inf")
        return (-10.0 * torch.log10(mse)).item()

    @staticmethod
    def _ssim(gt, pred):
        # torchmetrics is already in the env for LPIPS; its SSIM
        # implementation stays on GPU and avoids a numpy round-trip
        # (scikit-image isn't in the studio's rez universe).
        from torchmetrics.functional.image import structural_similarity_index_measure
        return float(structural_similarity_index_measure(
            pred, gt, data_range=1.0,
        ))

    @staticmethod
    def _lpips(gt, pred, lpips_fn):
        # torchmetrics LearnedPerceptualImagePatchSimilarity with
        # normalize=True expects tensors in [0, 1] — no shift needed.
        return lpips_fn(pred, gt).item()

    # ------------------------------------------------------------------ #
    #  Processing                                                          #
    # ------------------------------------------------------------------ #

    def processChunk(self, chunk):
        try:
            chunk.logManager.start(chunk.node.verboseLevel.value)
            node   = chunk.node
            logger = chunk.logger

            # ── 1. Enumerate held-out views from images.txt ──────────────
            images_txt = os.path.join(
                node.colmapDataset.value, "sparse", "0", "images.txt"
            )
            if not os.path.isfile(images_txt):
                raise RuntimeError(f"images.txt not found: {images_txt}")

            entries  = self._parse_colmap_images_txt(images_txt)
            n_every  = node.testEvery.value
            test_ent = [(vid, fn) for i, (vid, fn) in enumerate(entries)
                        if (i % n_every) == 0]
            test_ids       = [vid for vid, _ in test_ent]
            test_filenames = {vid: fn for vid, fn in test_ent}
            logger.info(f"Total views in images.txt: {len(entries)} | "
                        f"held out (every {n_every}th): {len(test_ent)}")

            # ── 2. Build a filtered test SfM (JSON) for gsplat_render ────
            # Landmarks are stripped by --structure 0 — we don't need them
            # for rendering. This also sidesteps the abc-roundtrip landmark
            # loss bug in this AliceVision version.
            out_dir      = os.path.dirname(node.metrics.value)
            os.makedirs(out_dir, exist_ok=True)
            test_sfm_path = node.testSfM.value

            logger.info("Building filtered test SfM (JSON) …")
            self._run(
                ["aliceVision_convertSfMFormat",
                 "--input",      node.sourceSfM.value,
                 "--output",     test_sfm_path,
                 "--views",      "1",
                 "--intrinsics", "1",
                 "--extrinsics", "1",
                 "--structure",  "0",
                 "--verboseLevel", "error",
                 "--imageWhiteList"] + test_ids,
                logger,
            )

            # ── 3. Render held-out views with gsplat_render ──────────────
            render_dir = node.renderings.value.rstrip("/")
            os.makedirs(render_dir, exist_ok=True)

            script = node.renderScript.value
            if not script:
                here = os.path.dirname(os.path.abspath(__file__))
                # meshroom/mrGSplat/LichtFeldExternalEval.py  →  ../../bin/gsplat_render.py
                script = os.path.normpath(os.path.join(
                    here, "..", "..", "bin", "gsplat_render.py"
                ))

            ply_path = self._find_ply(node.model.value.rstrip("/"))
            logger.info(f"Rendering {len(test_ids)} view(s) with model: {ply_path}")
            self._run(
                ["python", script,
                 "--model",   ply_path,
                 "--cameras", test_sfm_path,
                 "--output",  render_dir],
                logger,
            )

            # ── 4. Pair each rendering with its GT & compute metrics ─────
            import torch
            # torchmetrics ships LPIPS — no need for the stand-alone `lpips`
            # pip package (which isn't in the studio's rez universe).
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
            device   = "cuda" if torch.cuda.is_available() else "cpu"
            lpips_fn = LearnedPerceptualImagePatchSimilarity(
                net_type=node.lpipsNet.value, normalize=True,
            ).to(device)
            lpips_fn.eval()

            images_root = os.path.join(node.colmapDataset.value,
                                        node.imagesSubfolder.value)

            per_image = []
            for vid in test_ids:
                rendered = os.path.join(render_dir, f"{vid}.png")
                if not os.path.isfile(rendered):
                    logger.warning(f"No rendering for view {vid} — skipped")
                    continue

                gt_name = test_filenames[vid]
                gt_path = os.path.join(images_root, gt_name)
                if not os.path.isfile(gt_path):
                    logger.warning(f"GT image not found for view {vid}: {gt_path} — skipped")
                    continue

                gt   = self._load_image_tensor(gt_path,  device)
                pred = self._load_image_tensor(rendered, device)
                if gt.shape != pred.shape:
                    import torch.nn.functional as F
                    pred = F.interpolate(
                        pred, size=(gt.shape[2], gt.shape[3]),
                        mode="bilinear", align_corners=False,
                    )

                psnr = self._psnr(gt, pred)
                ssim = self._ssim(gt, pred)
                lp   = self._lpips(gt, pred, lpips_fn)

                per_image.append({
                    "viewId":   vid,
                    "gt":       gt_path,
                    "rendered": rendered,
                    "PSNR":     psnr,
                    "SSIM":     ssim,
                    "LPIPS":    lp,
                })
                logger.info(f"  [{vid}]  PSNR={psnr:.2f}  SSIM={ssim:.4f}  LPIPS={lp:.4f}")

            if not per_image:
                raise RuntimeError("No held-out view could be evaluated.")

            n = len(per_image)
            aggregate = {
                "PSNR":  sum(r["PSNR"]  for r in per_image) / n,
                "SSIM":  sum(r["SSIM"]  for r in per_image) / n,
                "LPIPS": sum(r["LPIPS"] for r in per_image) / n,
            }
            logger.info(
                f"\n{'═' * 45}\n"
                f"  AGGREGATE ({n} held-out views)\n"
                f"  PSNR  = {aggregate['PSNR']:.3f} dB\n"
                f"  SSIM  = {aggregate['SSIM']:.4f}\n"
                f"  LPIPS = {aggregate['LPIPS']:.4f}\n"
                f"{'═' * 45}"
            )

            report = {
                "aggregate": aggregate,
                "per_image": per_image,
                "config": {
                    "testEvery":       n_every,
                    "lpipsNet":        node.lpipsNet.value,
                    "n_views":         n,
                    "device":          device,
                    "ply":             ply_path,
                    "colmapDataset":   node.colmapDataset.value,
                },
            }
            with open(node.metrics.value, "w") as fh:
                json.dump(report, fh, indent=2)
            logger.info(f"Metrics report written to: {node.metrics.value}")

            if not node.saveRenderings.value:
                import shutil
                shutil.rmtree(render_dir, ignore_errors=True)

        except Exception as exc:
            chunk.logger.error(f"LichtFeldExternalEval failed: {exc}")
            raise
        finally:
            chunk.logManager.end()
