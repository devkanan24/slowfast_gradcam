import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from model_slowfast_pretrained import load_pretrained_slowfast, load_kinetics400_labels
from gradcam_slowfast import SlowFastGradCAM3D

video_path = "/root/jsgutierrez/demo.mp4"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = load_pretrained_slowfast(device)

labels = load_kinetics400_labels()
gradcam = SlowFastGradCAM3D(model)

window = 32
stride = 16

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.45,0.45,0.45],[0.225,0.225,0.225])
])

def apply_heatmap(frame, cam):
    cam = cv2.resize(cam, (frame.shape[1], frame.shape[0]))
    heat = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return 0.6*frame + 0.4*heat


frames = []
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
while True:
    ok, frame = cap.read()
    if not ok: break
    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
cap.release()

h,w,_ = frames[0].shape
writer = cv2.VideoWriter("SlowFast_pretrained_GradCAM.mp4",
                          cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))
def pack_pathway_output(frames):
    alpha = 4
    fast_path = frames
    slow_path = frames[:, :, ::alpha]
    return [slow_path, fast_path]
    
for start in range(0, len(frames)-window+1, stride):

    clip = frames[start:start+window]
    x = [transform(Image.fromarray(f)) for f in clip]
    x = torch.stack(x).permute(1,0,2,3).unsqueeze(0).to(device)

  
    inputs = pack_pathway_output(x)
    cam3d, pred, conf = gradcam(inputs)
    cam_full = torch.nn.functional.interpolate(
        cam3d.unsqueeze(0).unsqueeze(0),
        size=(window, 224,224),
        mode="trilinear"
    ).squeeze().cpu().numpy()

    action = labels[pred]

    for i in range(window):
        idx = start + i
        cam = cam_full[i]
        out = apply_heatmap(frames[idx], cam)
        out = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2BGR)

        cv2.putText(out, f"{action} ({conf*100:.1f}%)", (10,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 3)

        writer.write(out)

writer.release()
print("🎉 Video generado: SlowFast_pretrained_GradCAM.mp4")
