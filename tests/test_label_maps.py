import pandas as pd

from lab2field.data.label_maps import LabelMap
from lab2field.data.registry import get_spec

BINARY = LabelMap.from_yaml("configs/label_maps/binary.yaml")
MULTI = LabelMap.from_yaml("configs/label_maps/multiclass.yaml")

# PlantDoc classification classes (GitHub repo test/ folder, 27 classes)
PLANTDOC_27 = [
    "Apple Scab Leaf", "Apple leaf", "Apple rust leaf", "Bell_pepper leaf", "Bell_pepper leaf spot",
    "Blueberry leaf", "Cherry leaf", "Corn Gray leaf spot", "Corn leaf blight", "Corn rust leaf", "Peach leaf",
    "Potato leaf early blight", "Potato leaf late blight", "Raspberry leaf", "Soyabean leaf",
    "Squash Powdery mildew leaf", "Strawberry leaf", "Tomato Early blight leaf", "Tomato Septoria leaf spot",
    "Tomato leaf", "Tomato leaf bacterial spot", "Tomato leaf late blight", "Tomato leaf mosaic virus",
    "Tomato leaf yellow virus", "Tomato mold leaf", "grape leaf", "grape leaf black rot",
]


def test_binary_covers_all_plantdoc_classes():
    assert len(PLANTDOC_27) == 27
    mapped = [BINARY.map_label("plantdoc", c) for c in PLANTDOC_27]
    assert None not in mapped
    assert mapped.count(0) == 10 and mapped.count(1) == 17  # 10 healthy, 17 diseased


def test_binary_cassava_matches_registry_names():
    names = get_spec("cassava").get("label_names").values()
    mapped = {n: BINARY.map_label("cassava", n) for n in names}
    assert mapped["Healthy"] == 0
    assert sorted(mapped.values()) == [0, 1, 1, 1, 1]


def test_binary_plant_pathology_multilabel():
    for lbl in get_spec("plant_pathology_2021").get("label_names"):
        assert BINARY.map_label("plant_pathology_2021", lbl, multilabel=True) == (0 if lbl == "healthy" else 1)
    assert BINARY.map_label("plant_pathology_2021", "scab frog_eye_leaf_spot", multilabel=True) == 1
    assert BINARY.map_label("plant_pathology_2021", "scab unknown", multilabel=True) is None


def test_multiclass_classes_match_figshare_folders():
    assert MULTI.classes == get_spec("plant_leaf_diseases").get("classes")
    assert MULTI.num_classes == 15
    for c in MULTI.classes:
        assert MULTI.map_label("plant_leaf_diseases", c) == MULTI.classes.index(c)


def test_multiclass_plantdoc_mapping():
    mapped = {c: MULTI.map_label("plantdoc", c) for c in PLANTDOC_27}
    hits = {c: v for c, v in mapped.items() if v is not None}
    assert len(hits) == 12
    assert len(set(hits.values())) == 12  # one-to-one on the overlap
    assert mapped["Apple Scab Leaf"] is None
    assert MULTI.classes[mapped["Tomato leaf"]] == "Tomato_healthy"
    assert not MULTI.supports("cassava") and not MULTI.supports("plant_pathology_2021")


def test_case_and_whitespace_insensitive_and_unmapped_report():
    assert BINARY.map_label("plantdoc", "  tomato   LEAF ") == 0
    s = pd.Series(["Tomato leaf", "Mystery leaf"])
    assert BINARY.unmapped("plantdoc", s).to_dict() == {"Mystery leaf": 1}
