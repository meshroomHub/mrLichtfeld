__version__ = "1.0"

from meshroom.core import desc


class LichtFeldStudioReg(desc.CommandLineNode):
    """
    Entraînement LichtFeld Studio avec régularisation géométrique.

    Variante de LichtFeldStudioEval exposant les cinq termes de perte ajoutés au
    moteur, plus le seuil d'élagage de MRNF. Réglés à zéro, ils sont tous
    inactifs et le nœud se comporte exactement comme LichtFeldStudioEval : c'est
    la configuration BASELINE, celle à laquelle toute mesure se compare.

    Les cinq termes, et le paramètre de la gaussienne que chacun atteint :

      * SUPERVISION DE PROFONDEUR (--depth-reg, --depth-prior) : compare la
        profondeur espérée rendue au prior, en Huber à seuil fixe. Atteint les
        POSITIONS, par la troisième ligne de la matrice de vue. Son gradient se
        répartit au prorata des poids de rendu — c'est ce qui la rend aveugle
        aux gaussiennes peu opaques, et ce que le terme « devant » corrige.

      * ANCRAGE (--anchor-reg) : pénalise la composante NORMALE du déplacement
        d'une gaussienne par rapport à la position initiale de son ancêtre,
        au-delà d'une zone morte. Atteint les POSITIONS, sans passer par le
        rendu — donc y compris là où le rendu est aveugle.

      * ORIENTATION (--orient-reg) : aligne l'axe mineur sur la normale de
        référence. Atteint le seul QUATERNION. Sature vite : à poids 64 l'écart
        angulaire médian vaut 0,02 degré, le multiplier ensuite ne change plus
        rien.

      * APLATISSEMENT (--flatten-reg) : pénalise la plus petite échelle
        seulement, pour que l'axe mineur existe. Distinct de --scale-reg, qui
        pénalise les trois et ne fait que rétrécir.

      * DEVANT LA SURFACE (--front-reg) : rend transparente la matière située
        devant la profondeur du prior. Atteint la seule OPACITÉ, sans passer par
        le rastériseur — c'est le canal que la supervision n'a pas.

    Chaque terme informé par un prior dispose d'un TÉMOIN, exposé ici comme une
    valeur de mode ou d'axe : un axe tiré au hasard à la place de la normale,
    la carte d'une autre vue à la place de celle de la vue courante, une
    pénalité sur l'arrière de la surface plutôt que sur l'avant. Un mécanisme
    dont le témoin fait aussi bien que lui n'apporte pas d'information : il
    exerce une pression. Ces témoins ne sont pas des options, ce sont eux qui
    rendent les traitements interprétables.
    """

    category = "Gaussian Splatting/LichtFeld"
    documentation = """
        Charge un jeu COLMAP, entraîne une représentation 3D Gaussian Splatting
        sous contrainte géométrique, et évalue sur un ensemble de test tenu à
        l'écart.

        Les priors géométriques viennent de la chaîne mrGSplat : normales par
        GaussianNormalPrior puis GaussianNormalPriorMetric et
        GaussianCompleteNormals, profondeur par GaussianDepthPriorMVS puis
        GaussianFuseDepthMaps. Tous les termes à zéro donnent la baseline.
    """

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
       (f"-r {node.resizeFactor.value}" if node.resizeFactor.value > 1 else None),
       (f'--resume "{node.resume.value}"' if node.resume.value else None),
       (f"--stop-at {node.stopAt.value}" if node.stopAt.value > 0 else None),
       (f"--max-cap {node.maxCap.value}" if node.maxCap.value > 0 else None),
       ("--no-alpha-as-mask" if not node.useMask.value else None),
       ("--invert-masks" if node.invertMasks.value else None),
       ("--mask-mode ignore" if node.useMask.value else None),
       ("--train" if node.train.value else None),
       ("--gut" if node.gut.value and node.strategy.value != 'igs+' else None),
       ("--eval" if node.enableEval.value else None),
       (f"--test-every {node.testEvery.value}"
        if node.enableEval.value and not node.testList.value else None),
       (f'--test-list "{node.testList.value}"' if node.testList.value else None),
       ("--save-eval-images"
        if node.enableEval.value and node.saveEvalImages.value else None),
       #(f"--seed {node.seed.value}"),
       # ── initialisation ───────────────────────────────────────────────
       (f"--init-mode {node.initMode.value}"
        if node.initMode.value != "baseline" else None),
       (f'--normal-prior "{node.normalPrior.value}"'
        if node.initMode.value != "baseline" or node.anchorReg.value > 0
        or node.orientReg.value > 0 else None),
       (f"--flatten-eps {node.flattenEps.value}"
        if node.initMode.value in ("flat_random", "flat_normal", "iso_small")
        else None),
       # ── supervision de profondeur ────────────────────────────────────
       (f"--depth-reg {node.depthReg.value}" if node.depthReg.value > 0 else None),
       (f'--depth-prior "{node.depthPrior.value}"'
        if node.depthReg.value > 0 or node.frontReg.value > 0 else None),
       (f"--depth-reg-huber {node.depthRegHuber.value}"
        if node.depthReg.value > 0 else None),
       # ── ancrage ──────────────────────────────────────────────────────
       (f"--anchor-reg {node.anchorReg.value}" if node.anchorReg.value > 0 else None),
       (f"--anchor-reg-deadzone {node.anchorRegDeadzone.value}"
        if node.anchorReg.value > 0 else None),
       (f"--anchor-reg-axis {node.anchorRegAxis.value}"
        if node.anchorReg.value > 0 else None),
       # ── orientation et aplatissement ─────────────────────────────────
       (f"--orient-reg {node.orientReg.value}" if node.orientReg.value > 0 else None),
       (f"--orient-reg-axis {node.orientRegAxis.value}"
        if node.orientReg.value > 0 else None),
       (f"--flatten-reg {node.flattenReg.value}" if node.flattenReg.value > 0 else None),
       # ── devant la surface ────────────────────────────────────────────
       (f"--front-reg {node.frontReg.value}" if node.frontReg.value > 0 else None),
       (f"--front-reg-margin {node.frontRegMargin.value}"
        if node.frontReg.value > 0 else None),
       (f"--front-reg-beta {node.frontRegBeta.value}"
        if node.frontReg.value > 0 else None),
       (f"--front-reg-mode {node.frontRegMode.value}"
        if node.frontReg.value > 0 else None),
       # ── élagage ──────────────────────────────────────────────────────
       (f"--mrnf-prune-opacity {node.mrnfPruneOpacity.value}"
        if abs(node.mrnfPruneOpacity.value - 1.0 / 255.0) > 1e-6 else None),
       ]))

    inputs = [
        desc.File(
            name="dataPath",
            label="Data Path",
            description="Jeu COLMAP d'entrée : ExportColmap pour la baseline, "
                        "ou la sortie de GaussianVoxelizeDensified pour un "
                        "nuage densifié.",
            value="",
        ),
        desc.ChoiceParam(
            name="resizeFactor",
            label="Resize Factor",
            description="Diviseur de résolution appliqué aux images "
                        "d'entraînement (1, 2, 4 ou 8).\n\n"
                        "Il doit reproduire EXACTEMENT le sous-échantillonnage "
                        "des cartes de profondeur. La supervision de profondeur "
                        "compare le rendu au prior pixel à pixel et refuse de "
                        "s'exécuter si les tailles diffèrent : avec des cartes "
                        "réduites d'un facteur 4 et un rendu ramené à "
                        "max-width 3840, l'entraînement s'arrête sur « sizes "
                        "disagree » dès la première itération.\n\n"
                        "La baseline doit porter la même valeur, sans quoi les "
                        "PSNR comparés ne le sont pas à résolution égale.",
            value=1,
            values=[1, 2, 4, 8],
            exclusive=True,
        ),
        desc.ChoiceParam(
            name="images",
            label="Images Folder",
            description="Nom du sous-dossier d'images du jeu.",
            values=["images", "images_2", "images_4", "images_8"],
            value="images",
            exclusive=True,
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
        desc.File(
            name="resume",
            label="Resume Checkpoint",
            description="Checkpoint `.resume` d'un nœud LichtFeldStudioReg amont, pour "
                        "reprendre l'entraînement là où il s'est arrêté. Brancher ici "
                        "la sortie `checkpointFile` du nœud précédent.\n\n"
                        "À la reprise, TOUS les paramètres d'optimisation sont relus "
                        "depuis le checkpoint — y compris les termes de régularisation "
                        "et les chemins des priors — et non depuis ce nœud. Seuls "
                        "`Stop At Iteration`, le jeu de données et le dossier de sortie "
                        "sont pris ici. Le jeu et ses priors doivent être ceux du nœud "
                        "amont : l'état gelé d'ancrage est reconstruit à partir du "
                        "nuage initial à chaque étape.",
            value="",
        ),
        desc.IntParam(
            name="stopAt",
            label="Stop At Iteration",
            description="Arrête ce nœud à l'itération N et écrit un `.resume`, sans "
                        "toucher à `Iterations` : le calendrier MRNF reste calibré "
                        "sur la cible complète, seul ce run s'interrompt. 0 = jusqu'au "
                        "bout.\n\nChaîne conseillée, calée sur le calendrier MRNF : "
                        "15000 (fin de la croissance), 25000 (fin du raffinement), "
                        "puis 0 (polissage et export).",
            value=0,
            range=(0, 100000, 1000),
        ),
        desc.IntParam(
            name="iter",
            label="Iterations",
            description="Nombre d'itérations d'optimisation.",
            value=30000,
            range=(100, 100000, 100),
        ),
        desc.ChoiceParam(
            name="strategy",
            label="Densification Strategy",
            description="Stratégie de contrôle de densité. mrnf est requise par "
                        "les termes d'ancrage et d'orientation : elle seule "
                        "tient l'ascendance des gaussiennes et l'état initial "
                        "gelé. Le trainer refuse de démarrer autrement, plutôt "
                        "que de ne rien régulariser en silence.",
            values=["mrnf", "default", "mcmc", "igs+"],
            value="mrnf",
            exclusive=True,
        ),
        desc.IntParam(
            name="shDegree",
            label="SH Degree",
            description="Degré maximal des harmoniques sphériques.",
            value=3,
            range=(0, 3, 1),
        ),
        desc.IntParam(
            name="maxCap",
            label="Max Gaussians",
            description="Plafond du nombre de gaussiennes. MRNF préalloue cette "
                        "capacité en VRAM dès le départ : 3 millions tiennent "
                        "sur 16 Go, 8 millions non.",
            value=3000000,
            range=(0, 20000000, 100000),
        ),
        desc.BoolParam(
            name="train",
            label="Train",
            description="Lance l'entraînement.",
            value=True,
        ),
        desc.BoolParam(
            name="gut",
            label="GUT Rasterizer",
            description="Active le rastériseur GUT.",
            value=True,
        ),
        desc.IntParam(
            name="seed",
            label="Seed",
            description="Graine globale, dont MRNF dérive celles de ses quatre "
                        "tirages. À défaut, deux exécutions d'une même "
                        "configuration divergeraient et la dispersion mesurée "
                        "entre configurations serait celle de l'horloge.\n\n"
                        "Aucun classement entre configurations ne devrait être "
                        "rapporté sans réplique sur une seconde graine : mesuré "
                        "ici, le bruit vaut jusqu'à 0,16 dB de PSNR global.",
            value=42,
            range=(0, 100000, 1),
        ),

        # ── évaluation ───────────────────────────────────────────────────
        desc.BoolParam(
            name="enableEval",
            label="Enable Eval",
            description="Calcule PSNR et SSIM sur les vues tenues à l'écart.",
            value=True,
        ),
        desc.IntParam(
            name="testEvery",
            label="Test Every",
            description="Une vue sur N est tenue à l'écart. Ignoré si une liste "
                        "de test explicite est fournie.",
            value=8,
            range=(2, 50, 1),
        ),
        desc.File(
            name="testList",
            label="Test List",
            description="Fichier listant les vues de test, une par ligne. Une "
                        "découpe explicite et FIXE vaut mieux qu'une règle de "
                        "stride dès qu'on compare plusieurs nuages : deux jeux "
                        "densifiés différemment n'ont pas forcément le même "
                        "ordre d'images.",
            value="",
        ),
        desc.BoolParam(
            name="saveEvalImages",
            label="Save Eval Images",
            description="Écrit les paires vérité / rendu des vues de test.",
            value=False,
            advanced=True,
        ),

        # ── initialisation par prior de normales ─────────────────────────
        desc.File(
            name="normalPrior",
            label="Normal Prior (.lfpn)",
            description="Prior de normales par point, sortie de "
                        "GaussianCompleteNormals (ou d'un nœud de priors en "
                        "amont). Requis dès que Init Mode n'est pas baseline, "
                        "ou qu'un terme d'ancrage ou d'orientation est actif — "
                        "ils lisent la même normale.\n\n"
                        "Le trainer vérifie que les positions du fichier "
                        "correspondent à ses gaussiennes et refuse de démarrer "
                        "sinon : un prior calculé sur un autre nuage orienterait "
                        "chaque gaussienne avec la normale d'une autre, en "
                        "silence.",
            value="",
        ),
        desc.ChoiceParam(
            name="initMode",
            label="Init Mode",
            description="baseline : isotrope, rotation identité.\n"
                        "flat_normal : aplaties et orientées selon le prior.\n"
                        "flat_random : aplaties, axe tiré au hasard — LE TÉMOIN "
                        "qui isole l'apport de la direction, l'aplatissement "
                        "changeant à lui seul deux choses.\n"
                        "rot_normal : orientées, échelles isotropes inchangées.\n"
                        "iso_small : isotropes, volume égal aux bras aplatis — "
                        "le témoin de volume.",
            values=["baseline", "flat_normal", "flat_random", "rot_normal",
                    "iso_small"],
            value="baseline",
            exclusive=True,
        ),
        desc.FloatParam(
            name="flattenEps",
            label="Flatten Epsilon",
            description="Rapport s3/s des gaussiennes aplaties. À garder FIXE "
                        "sur toute une campagne : le faire varier entre les bras "
                        "les ferait différer par la distribution des formes et "
                        "non plus par la seule orientation.",
            value=0.15,
            range=(0.01, 1.0, 0.01),
        ),

        # ── supervision de profondeur ────────────────────────────────────
        desc.File(
            name="depthPrior",
            label="Depth Prior Maps",
            description="Dossier des cartes <viewId>.exr, sortie de "
                        "GaussianFuseDepthMaps ou de GaussianDepthPriorMVS. "
                        "Consommé par la supervision de profondeur ET par le "
                        "terme devant la surface.",
            value="",
        ),
        desc.FloatParam(
            name="depthReg",
            label="Depth Supervision Weight",
            description="Poids de la supervision de profondeur. 0 la désactive.\n\n"
                        "Elle achète de la géométrie, pas de la photométrie : "
                        "monotone en poids, elle améliore la cohérence "
                        "multi-vues et l'épaisseur optique, et dégrade le PSNR "
                        "des zones texturées. C'est un curseur, pas un optimum — "
                        "et elle ne peut presque rien contre les gaussiennes "
                        "peu opaques, dont le terme devant s'occupe.",
            value=0.0,
            range=(0.0, 64.0, 0.25),
        ),
        desc.FloatParam(
            name="depthRegHuber",
            label="Depth Huber Delta",
            description="Seuil de Huber du résidu de profondeur, en unités de "
                        "scène. FIXE, et non recalculé à chaque itération : le "
                        "produit poids × seuil est la force maximale d'un pixel, "
                        "et un seuil mouvant priverait de sens tout balayage du "
                        "poids.",
            value=0.1,
            range=(0.001, 2.0, 0.001),
            advanced=True,
        ),

        # ── ancrage ──────────────────────────────────────────────────────
        desc.FloatParam(
            name="anchorReg",
            label="Anchor Weight",
            description="Poids de l'ancrage. 0 le désactive.\n\n"
                        "Il agit sur la QUEUE des déplacements, pas sur leur "
                        "médiane : à poids 32, le déplacement médian vaut 3e-05 "
                        "quand son 99e centile vaut 2,2 pour une scène "
                        "d'étendue 1,7. C'est cette queue qui est la cible, et "
                        "c'est pourquoi les poids faibles ne montrent rien.",
            value=0.0,
            range=(0.0, 256.0, 1.0),
        ),
        desc.FloatParam(
            name="anchorRegDeadzone",
            label="Anchor Dead Zone",
            description="Rayon de la zone morte, en multiples de la taille "
                        "initiale de l'ancêtre. En deçà, aucune pénalité.\n\n"
                        "Ce n'est pas un raffinement : laisser les gaussiennes "
                        "bouger localement est ce qui permet de reconstruire "
                        "les détails fins, et une surface a une épaisseur. Ce "
                        "qu'on pénalise est le saut, pas le mouvement.",
            value=0.25,
            range=(0.0, 4.0, 0.05),
        ),
        desc.ChoiceParam(
            name="anchorRegAxis",
            label="Anchor Axis",
            description="normal : la composante du déplacement colinéaire à la "
                        "normale du prior — LE TRAITEMENT.\n"
                        "random : un axe fixe tiré au hasard par ancêtre — LE "
                        "TÉMOIN, même contrainte à un degré de liberté, "
                        "information détruite.\n"
                        "isotropic : tout le déplacement, trois degrés de "
                        "liberté — le témoin de pression.",
            values=["normal", "random", "isotropic"],
            value="normal",
            exclusive=True,
        ),

        # ── orientation et aplatissement ─────────────────────────────────
        desc.FloatParam(
            name="orientReg",
            label="Orientation Weight",
            description="Poids de l'alignement de l'axe mineur sur la normale. "
                        "0 le désactive.\n\n"
                        "SATURE VITE : sans terme, l'écart angulaire médian "
                        "dérive à 11,8 degrés dès 400 itérations ; à poids 64 il "
                        "vaut 0,02 degré, et 512 n'y change plus rien. Si des "
                        "gaussiennes restent désorientées à ce poids, ce ne sont "
                        "pas celles que le terme voit : ce sont celles qui n'ont "
                        "pas de normale de référence.",
            value=0.0,
            range=(0.0, 512.0, 1.0),
        ),
        desc.ChoiceParam(
            name="orientRegAxis",
            label="Orientation Axis",
            description="normal : la normale du prior — le traitement.\n"
                        "random : un axe fixe tiré au hasard par ancêtre — le "
                        "témoin.",
            values=["normal", "random"],
            value="normal",
            exclusive=True,
        ),
        desc.FloatParam(
            name="flattenReg",
            label="Flattening Weight",
            description="Poids de la pénalité sur la PLUS PETITE échelle. 0 la "
                        "désactive.\n\n"
                        "Distincte de --scale-reg, qui pénalise les trois "
                        "échelles et ne fait que rétrécir. L'alignement suppose "
                        "que l'axe mineur existe : une gaussienne épaisse n'en a "
                        "pas de bien défini, et sans ce terme la population "
                        "désorientée double.",
            value=0.0,
            range=(0.0, 128.0, 1.0),
        ),

        # ── devant la surface ────────────────────────────────────────────
        desc.FloatParam(
            name="frontReg",
            label="Front-of-Surface Weight",
            description="Poids du terme qui rend transparente la matière située "
                        "devant la surface du prior. 0 le désactive. Requiert "
                        "Depth Prior Maps.\n\n"
                        "Il agit sur l'OPACITÉ, seul canal indépendant du poids "
                        "de rendu : la supervision de profondeur, dont le "
                        "gradient se répartit au prorata des poids, ne peut "
                        "presque rien contre une gaussienne peu opaque — "
                        "exactement le fantôme qu'elle prétend traiter.\n\n"
                        "Monotone jusqu'à 256 ; à 1024 la représentation est "
                        "détruite. 64 est le réglage retenu : à 256 les objets "
                        "fins commencent à être amputés.",
            value=0.0,
            range=(0.0, 1024.0, 1.0),
        ),
        desc.FloatParam(
            name="frontRegMargin",
            label="Front Margin",
            description="Écart relatif (t-z)/t en deçà duquel une gaussienne "
                        "n'est PAS considérée devant la surface. 0,02 vaut "
                        "environ trois fois le bruit inter-vues des cartes "
                        "réconciliées : une gaussienne légitimement posée sur la "
                        "surface, à l'intérieur du bruit du prior, ne doit rien "
                        "recevoir.",
            value=0.02,
            range=(0.0, 0.2, 0.005),
        ),
        desc.FloatParam(
            name="frontRegBeta",
            label="Front Softness",
            description="Largeur d'adoucissement du seuil. Un seuil dur n'aurait "
                        "pas de gradient.",
            value=0.01,
            range=(0.001, 0.1, 0.001),
            advanced=True,
        ),
        desc.ChoiceParam(
            name="frontRegMode",
            label="Front Mode",
            description="front : pénalise ce qui est DEVANT la surface — le "
                        "traitement.\n"
                        "behind : pénalise ce qui est derrière — LE TÉMOIN "
                        "d'information inversée, qui doit nuire ou ne rien "
                        "faire.\n"
                        "shuffled : lit la carte d'une AUTRE vue — le témoin de "
                        "prior nul, mêmes statistiques, aucune correspondance "
                        "spatiale.\n\n"
                        "Mesurés : la fumée passe de 1,7 % (traitement) à 9,7 % "
                        "(shuffled) et 20 % (behind). C'est ce qui établit que "
                        "le terme agit par l'information du prior et non par une "
                        "pression sur les opacités.",
            values=["front", "behind", "shuffled"],
            value="front",
            exclusive=True,
        ),

        # ── élagage ──────────────────────────────────────────────────────
        desc.FloatParam(
            name="mrnfPruneOpacity",
            label="MRNF Prune Opacity",
            description="Seuil d'élagage de MRNF sur l'opacité. Le défaut "
                        "1/255 est celui du moteur.\n\n"
                        "Le relever (0,02 à 0,05) retire effectivement les "
                        "gaussiennes que le terme devant a affaiblies, au lieu "
                        "de les laisser subsister en voile. Mesuré à poids 4, "
                        "l'effet reste dans le bruit ; il n'a pas été testé aux "
                        "poids élevés.",
            value=0.00392156862745098,
            range=(0.0005, 0.2, 0.0005),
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
        desc.File(
            name="metricsCsv",
            label="Metrics CSV",
            description="Métriques natives de LichtFeld, par itération "
                        "(iteration, psnr, ssim, time_per_image, num_gaussians).",
            value="{nodeCacheFolder}/metrics.csv",
        ),
        desc.File(
            name="metricsReport",
            label="Metrics Report",
            description="Rapport texte : meilleur et dernier PSNR / SSIM.",
            value="{nodeCacheFolder}/metrics_report.txt",
        ),
    ]
