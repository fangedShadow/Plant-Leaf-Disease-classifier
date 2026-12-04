"""From Lab to Field: robust plant leaf disease classification (CS 444 / ECE 494 final project).

Package layout
--------------
- ``lab2field.config``        YAML config loading (``_base_`` inheritance, ``--set`` overrides)
- ``lab2field.data``          dataset registry, indexing, fixed splits, label maps, transforms
- ``lab2field.segmentation``  leaf masks (colour threshold, Segment Anything)
- ``lab2field.models``        timm model zoo (ResNet-50, EfficientNet, ViT-B/16, DINOv2)
- ``lab2field.engine``        our own training and evaluation loops
- ``lab2field.metrics``       top-1 accuracy, macro-F1, per-class reports, bootstrap CIs
- ``lab2field.explain``       Grad-CAM heatmaps and the "lesion vs. background" check
- ``lab2field.reporting``     benchmark table and figures
"""

__version__ = "0.1.0"
