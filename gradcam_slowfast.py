import torch
import torch.nn.functional as F

class SlowFastGradCAM3D:
    def __init__(self, model):
        self.model = model
        self.activ = None
        self.grads = None

    
        target_layer = model.blocks[4].multipathway_blocks[0].res_blocks[-1].branch2.conv_c

        target_layer.register_forward_hook(self._save_activ)
        target_layer.register_backward_hook(self._save_grads)

    def _save_activ(self, m, inp, out):
        self.activ = out.detach()

    def _save_grads(self, m, gin, gout):
        self.grads = gout[0].detach()

    def __call__(self, inputs):
        self.model.zero_grad()

        logits = self.model(inputs)
        pred = logits.argmax(dim=1)

        logits[:, pred].backward()

        weights = self.grads.mean(dim=[2,3,4], keepdim=True)
        cam = (weights * self.activ).sum(dim=1).relu()
        cam = cam.squeeze(0)

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-6)

        conf = logits.softmax(1)[0, pred].item()
        return cam, pred.item(), conf
