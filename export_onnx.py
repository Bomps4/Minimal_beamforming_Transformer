"""Export the CNN mask estimator to ONNX.

Both ``Mudv4.forward`` and ``MudCNNOnly.forward`` gate the
STFT / MVDR / (Transformer) / iSTFT path behind
``torch.onnx.is_in_onnx_export()`` and return immediately after the CNN
mask estimator when exporting. When in ONNX export mode the input is the
reference-mic STFT shaped (F, L, 2) — the model transposes it internally
to (1, 2, F, L) before running the CNN. The two outputs are
``mask_speech`` and ``mask_noise`` of shape (1, F, 1, 1, L).

The two model variants export the *identical* mask-estimator
sub-network (enc_LN -> BN -> conv stack -> reshape_speech), so the
resulting ONNX graphs are interchangeable in the deployment sim. Pick
the source model with ``--model``:

  * ``mudv4``    — full Mudv4 checkpoint (CNN + Transformer); only the
                   CNN weights matter for the export.
  * ``cnn_only`` — MudCNNOnly checkpoint (CNN + MVDR, no Transformer).

Usage
-----
    python export_onnx.py \
        --model cnn_only \
        --checkpoint checkpoints_cnn_only_voicebank_.../best_model_epoch_15.pth \
        --output Mudv4_CNNonly.onnx
"""

import argparse

import torch

from Mudv4_transformer import Mudv4, MudCNNOnly


def _strip_compile_prefix(sd):
    if any(k.startswith("_orig_mod.") for k in sd):
        return {k[len("_orig_mod."):]: v for k, v in sd.items()}
    return sd


def export(checkpoint, output, model="mudv4", n_fft=512, n_frames=65,
           transformer_n_ch=6, opset=17, do_constant_folding=False):
    if model == "cnn_only":
        net = MudCNNOnly(n_fft=n_fft, verbose=False)
    else:
        net = Mudv4(n_fft=n_fft, transformer_n_ch=transformer_n_ch, verbose=False)

    if checkpoint is not None:
        sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
        sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
        sd = _strip_compile_prefix(sd)
        net.load_state_dict(sd, strict=True)
    net.eval()

    F = n_fft // 2 + 1
    dummy = torch.randn(F, n_frames, 2)

    torch.onnx.export(
        net,
        dummy,
        output,
        input_names=["x_stft"],
        output_names=["mask_speech", "mask_noise"],
        # external_data=False,
        export_params=True,
        opset_version=opset,
        do_constant_folding=do_constant_folding,
    )
    print(f"Exported {model} CNN to {output}  (input ({F}, {n_frames}, 2))")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["mudv4", "cnn_only"], default="mudv4",
                   help="Source model: full Mudv4 or CNN-only (MudCNNOnly)")
    p.add_argument("--checkpoint", default=None,
                   help="Path to the .pth checkpoint")
    p.add_argument("--output", default="Mudv4_CNN.onnx",
                   help="Output ONNX file")
    p.add_argument("--n_fft", type=int, default=512)
    p.add_argument("--n_frames", type=int, default=65,
                   help="STFT frames L used to build the dummy input")
    p.add_argument("--transformer_n_ch", type=int, default=6,
                   help="Mudv4 transformer_n_ch (only used to instantiate "
                        "the full model so the CNN weights load; ignored "
                        "for --model cnn_only)")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--do_constant_folding", action="store_true")
    args = p.parse_args()

    export(args.checkpoint, args.output,
           model=args.model,
           n_fft=args.n_fft, n_frames=args.n_frames,
           transformer_n_ch=args.transformer_n_ch,
           opset=args.opset,
           do_constant_folding=args.do_constant_folding)


if __name__ == "__main__":
    main()
