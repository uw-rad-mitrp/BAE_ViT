# License for the BAE-ViT model weights

The BAE-ViT model weights are licensed under the
[Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).
Full legal text: <https://creativecommons.org/licenses/by-nc/4.0/legalcode>

This applies to:

- `baevit-ckpt_epoch_299.pth`, the PyTorch checkpoint, distributed at <https://huggingface.co/mitrp/bae-vit>
- the ONNX export of that checkpoint: `onnx/baevit.onnx` and `onnx/baevit.onnx.data` on Hugging Face, and
  `web/site/model/baevit.onnx` and `web/site/model/weights-*.bin` in this repository

The source code in this repository is licensed separately under the [MIT License](LICENSE).

## Attribution

Zhang J, Chen W, Joshi T, Zhang X, Loh P-L, Jog V, Bruce RJ, Garrett JW, McMillan AB.
BAE-ViT: An Efficient Multimodal Vision Transformer for Bone Age Estimation.
*Tomography* 2024;10(12):2058-2072. <https://doi.org/10.3390/tomography10120146>

## Training data

The weights were trained on the RSNA Pediatric Bone Age Challenge data, which RSNA makes available for academic
research, education and other non-commercial purposes under its own
[terms of use](https://www.rsna.org/rsnai/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017).

## Not for clinical use

The model is a research artifact. It is not a medical device and must not be used for clinical decisions.
