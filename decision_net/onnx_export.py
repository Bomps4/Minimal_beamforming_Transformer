
import torch.onnx 
from resnet8 import ResNet8_1D

onnx_path = "./ResNet8_1D.onnx"
model_path = model_path = '/home/bompani/DATE_PAPER_BEAMFORMING/decision_net/saved_models/resnet_epoch50_valloss1.2211.pt'

model = ResNet8_1D(num_classes=1)

model.load_state_dict(torch.load(model_path,weights_only=True))
model.eval()

audio_batch = torch.randn(1, 1, 8000)

torch.onnx.export(
    model,
    (audio_batch),
    onnx_path,
    input_names=["audio_frame"],
    output_names=["output"],
    export_params = True,
    opset_version = 13
) 