import torch
from pytorchvideo.models.hub import slowfast_r50

KINETICS_CLASSES = "https://raw.githubusercontent.com/deepmind/kinetics-i3d/master/data/label_map.txt"

def load_kinetics400_labels():
    import urllib
    with urllib.request.urlopen(KINETICS_CLASSES) as f:
        labels = f.read().decode("utf-8").split("\n")
    return labels

def load_pretrained_slowfast(device="cuda"):
    model = slowfast_r50(pretrained=True)
    print(model)
    model = model.eval().to(device)
    return model

