# SkyWarden architecture

## Inference

The Streamlit entry point [app.py](../app.py) displays the upload control and a sample button before loading any weights. Importing the module does not start a server. The command-line shortcut delegates to Streamlit using the project virtual environment when available.

[detector.py](../detector.py) validates size and decoded format, handles EXIF orientation, scales 16-bit grayscale data to 8 bits and converts to RGB. The longest edge is limited to 2,048 pixels for display and inference. The app does not save uploaded images to disk.

The [shipped YOLOv8m checkpoint](../models/best.pt) carries a 77-class detection head. SkyWarden compares its labels with the [ordered dataset names](../preprocessing/common.py) before predicting. A cached model is keyed by the resolved path, modification timestamp and file size. A lock serializes access to the shared Ultralytics predictor.

The detector filters scores below 0.25. Its output consists of boxes, class names and model scores. The application displays a separate empty result if there are no detections. The output conveys no affiliation, threat status or safety assessment.

## Data and training

Both converters use one label mapping. They build a new dataset in temporary storage beside the requested destination. Publication happens only after validation, copying and manifest generation succeed. Identical file contents across splits cause an error. Near duplicates and related images still need manual review.

The [SAM helper](../preprocessing/SAM_Bounding_Box.py) writes separate JSON proposals for unlabeled training images. A human must verify the geometry and assign a type before use. The training scripts do not consume proposal files automatically.

The [training runner](../training/runner.py) validates the generated dataset layout, initializes a detection model and supplies the selected training settings to Ultralytics. Each invocation creates a separate run. The [data guide](DATASET.md) describes the three entry points.

## Historical evidence

The shipped model records Ultralytics 8.3.73, a starting file named `best10.pt`, 20 epochs, 20 frozen layers, 640-pixel training inputs, batch size 16 and a validation split. Those settings describe the stored run. The original starting weights and data partition are absent. See [recorded metrics](../README.md#evaluation-evidence) for the distinction between the saved checkpoint and the final epoch.
