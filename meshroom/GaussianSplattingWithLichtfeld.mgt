{
    "header": {
        "releaseVersion": "2026.1.0+develop",
        "fileVersion": "2.1",
        "nodesVersions": {
            "CameraInit": "12.1",
            "CopyFiles": "1.3",
            "ExportColmap": "1.0",
            "ExportImages": "1.1",
            "FeatureExtraction": "1.3",
            "FeatureMatching": "2.1",
            "ImageMatching": "2.0",
            "IntrinsicsTransforming": "1.1",
            "LichtFeldStudio": "1.0",
            "RelativePoseEstimating": "3.1",
            "SfMBootStrapping": "4.2",
            "SfMColorizing": "1.0",
            "SfMExpanding": "2.5",
            "SfMTransform": "3.2",
            "TracksBuilding": "1.0"
        },
        "template": true,
        "templateInfo": {
            "category": "Gaussian Splattings",
            "icon": "blur_on"
        }
    },
    "graph": {
        "CameraInit_1": {
            "nodeType": "CameraInit",
            "position": [
                0,
                0
            ],
            "inputs": {}
        },
        "CopyFiles_1": {
            "nodeType": "CopyFiles",
            "position": [
                2939.0,
                1.0
            ],
            "inputs": {
                "inputFiles": [
                    "{LichtFeldStudio_1.output}"
                ]
            }
        },
        "ExportColmap_2": {
            "nodeType": "ExportColmap",
            "position": [
                2443,
                10
            ],
            "inputs": {
                "input": "{ExportImages_3.outputSfMData}"
            }
        },
        "ExportImages_3": {
            "nodeType": "ExportImages",
            "position": [
                2213.5,
                -2.0
            ],
            "inputs": {
                "input": "{IntrinsicsTransforming_3.input}",
                "target": "{IntrinsicsTransforming_3.output}",
                "maskExtension": "exr"
            }
        },
        "FeatureExtraction_1": {
            "nodeType": "FeatureExtraction",
            "position": [
                200,
                0
            ],
            "inputs": {
                "input": "{CameraInit_1.output}"
            }
        },
        "FeatureMatching_1": {
            "nodeType": "FeatureMatching",
            "position": [
                600,
                0
            ],
            "inputs": {
                "input": "{ImageMatching_1.input}",
                "featuresFolders": "{ImageMatching_1.featuresFolders}",
                "imagePairsList": "{ImageMatching_1.output}",
                "describerTypes": "{FeatureExtraction_1.describerTypes}"
            }
        },
        "ImageMatching_1": {
            "nodeType": "ImageMatching",
            "position": [
                400,
                0
            ],
            "inputs": {
                "input": "{FeatureExtraction_1.input}",
                "featuresFolders": [
                    "{FeatureExtraction_1.output}"
                ]
            }
        },
        "IntrinsicsTransforming_3": {
            "nodeType": "IntrinsicsTransforming",
            "position": [
                2012.5,
                -2.0
            ],
            "inputs": {
                "input": "{SfMColorizing_2.output}"
            }
        },
        "LichtFeldStudio_1": {
            "nodeType": "LichtFeldStudio",
            "position": [
                2674,
                0
            ],
            "inputs": {
                "dataPath": "{ExportColmap_2.output}",
                "iter": 100
            }
        },
        "RelativePoseEstimating_1": {
            "nodeType": "RelativePoseEstimating",
            "position": [
                1000,
                0
            ],
            "inputs": {
                "input": "{TracksBuilding_1.input}",
                "tracksFilename": "{TracksBuilding_1.output}",
                "minInliers": 100,
                "imagePairsList": "{FeatureMatching_1.imagePairsList}"
            }
        },
        "SfMBootStrapping_1": {
            "nodeType": "SfMBootStrapping",
            "position": [
                1200,
                0
            ],
            "inputs": {
                "input": "{RelativePoseEstimating_1.input}",
                "tracksFilename": "{RelativePoseEstimating_1.tracksFilename}",
                "pairs": "{RelativePoseEstimating_1.output}"
            }
        },
        "SfMColorizing_2": {
            "nodeType": "SfMColorizing",
            "position": [
                1800,
                0
            ],
            "inputs": {
                "input": "{SfMTransform_1.output}"
            }
        },
        "SfMExpanding_1": {
            "nodeType": "SfMExpanding",
            "position": [
                1400,
                0
            ],
            "inputs": {
                "input": "{SfMBootStrapping_1.output}",
                "tracksFilename": "{SfMBootStrapping_1.tracksFilename}",
                "meshFilename": "{SfMBootStrapping_1.meshFilename}"
            }
        },
        "SfMTransform_1": {
            "nodeType": "SfMTransform",
            "position": [
                1600,
                0
            ],
            "inputs": {
                "input": "{SfMExpanding_1.output}"
            }
        },
        "TracksBuilding_1": {
            "nodeType": "TracksBuilding",
            "position": [
                800,
                0
            ],
            "inputs": {
                "input": "{FeatureMatching_1.input}",
                "featuresFolders": "{FeatureMatching_1.featuresFolders}",
                "matchesFolders": [
                    "{FeatureMatching_1.output}"
                ],
                "describerTypes": "{FeatureMatching_1.describerTypes}"
            }
        }
    }
}