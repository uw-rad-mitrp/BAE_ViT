# BAE-ViT: An Efficient Multimodal Vision Transformer for Bone Age Estimation
**This is an official implementation of BAE-ViT**

[Paper (Tomography 2024)](https://doi.org/10.3390/tomography10120146) ·
[Try it in your browser](https://uw-rad-mitrp.github.io/BAE_ViT/) ·
[Model on Hugging Face](https://huggingface.co/mitrp/bae-vit)

BAE-ViT is a novel vision transformer model optimized for bone age estimation (BAE) that efficiently integrates both image and gender information. Utilizing tokenization techniques, the model allows for intricate interactions between visual and non-visual data, thereby enhancing performance, robustness, and interpretability. Trained on a comprehensive dataset from the 2017 RSNA Pediatric Bone Age Machine Learning Challenge, BAE-ViT demonstrates competitive performance against existing models and exhibits robustness to image distortions. Statistical analyses further validate the model's efficacy, confirming its alignment with ground truth labels. The study underscores the potential of vision transformers as a superior alternative to traditional CNNs for multimodal data integration in medical imaging scenarios.

**This repository is credited to [Jinnian Zhang (DominickZhang)](https://github.com/DominickZhang).**

## Quick Start

Research use only. BAE-ViT is not a medical device and must not be used for clinical decisions.

### In the browser (nothing to install)

Open **<https://uw-rad-mitrp.github.io/BAE_ViT/>**, choose a hand radiograph (PNG, JPEG or DICOM) and select sex.
The model runs on your own device with ONNX Runtime Web; the image is never uploaded. The page has a built-in
example. Its source is in [`web/`](web/) (see [`web/README.md`](web/README.md)).

### In Python, from Hugging Face (fastest way to run it yourself)

The weights are hosted at [`mitrp/bae-vit`](https://huggingface.co/mitrp/bae-vit). [`predict.py`](predict.py) runs the
ONNX export with ONNX Runtime; it needs no GPU and none of this repository's training code, and downloads the model
on first use. You do not need to clone this repository: the script is a single file, also hosted on Hugging Face.

```bash
pip install onnxruntime huggingface_hub pillow numpy
wget https://huggingface.co/mitrp/bae-vit/resolve/main/predict.py   # not needed if you cloned this repository

python predict.py hand.png --sex male                 # center crop: one pass
python predict.py hand.png --sex male --multi-crop    # median of 10 random crops, about 10x slower
```

Or from Python:

```python
from predict import load_session, predict

session = load_session()                                        # downloads mitrp/bae-vit once
months = predict("hand.png", male=True, session=session)                         # center crop
months = predict("hand.png", male=True, multi_crop_test=True, session=session)   # multi-crop
```

To try it without your own image, use [`web/site/examples/rsna-1520.png`](web/site/examples/rsna-1520.png) (male,
radiologist reading 135 months): it prints `131.1 months` with center crop and `135.1 months` with multi-crop.

Both are the test-time strategies from the paper (Table 1), and both are available as a switch in the web demo:

| Strategy | What it does | MAE, RSNA test set | MAE, external set |
|---|---|---|---|
| Center crop | Resize to 585 on the short side, 512 x 512 center crop, one pass | 4.4 months | 6.7 months |
| Multi-crop | Resize to 665, ten random 512 x 512 crops, median of the ten outputs | 4.1 months | 6.9 months |

The ONNX model applies the image normalization, sex encoding and label scaling itself and reproduces the PyTorch
model's output. Multi-crop positions come from a fixed-seed generator, so an image always gives the same answer and
`predict.py` and the web demo agree.

## Reproduce the Paper (PyTorch)

The rest of this README covers the original PyTorch training and evaluation code.

## Build Environment
- Create a conda virtual environment and activate it:

```bash
conda create -n baevit python=3.7 -y
conda activate baevit
```

- Install `CUDA==10.1` with `cudnn7` following
  the [official installation instructions](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html)
- Install `PyTorch==1.7.1` and `torchvision==0.8.2` with `CUDA==10.1`:

```bash
conda install pytorch==1.7.1 torchvision==0.8.2 cudatoolkit=10.1 -c pytorch
```

- Install other requirements:
```bash
pip install -r requirements.txt
```

## Prepare Data
The official RSNA dataset can be downloaded [here](https://www.kaggle.com/datasets/kmader/rsna-bone-age/). There are 12611 training images, 1425 validation images, and 200 test images.

The folder structure is shown below:
```
dataset
├── rsna
│   ├── rsna-train.csv
│   ├── rsna-validation.csv
│   ├── rsna-test.csv
│   ├── rsna-train
│   │   ├── 1377.png
│   │   ├── 1378.png
...
│   ├── rsna-validation
│   │   ├── 2001.png
│   │   ├── 2002.png
...
│   ├── rsna-test
│   │   ├── 4360.png
│   │   ├── 4361.png
```

**Note:** In this demo, to avoid the size of this project becoming too large, we simply duplicate the test data to create the training and validation data.

## Model Checkpoint
The pretrained model checkpoint (`baevit-ckpt_epoch_299.pth`) is hosted on Hugging Face at
[`mitrp/bae-vit`](https://huggingface.co/mitrp/bae-vit). Download it into `output/`:

```bash
mkdir -p output
wget -P output https://huggingface.co/mitrp/bae-vit/resolve/main/baevit-ckpt_epoch_299.pth
```

## Evaluate
Run the following command for center-crop test:
```bash
python -m torch.distributed.launch --nproc_per_node 1 --master_port 12413 main.py --cfg configs/baevit.yaml --data-path dataset/rsna --batch-size 32 --accumulation-steps 1 --output output/rsna --tag inference --criterion l1 --random_seed 0 --eval --test_only --resume output/baevit-ckpt_epoch_299.pth
```

Run the following command for multi-crop test:
```bash
python -m torch.distributed.launch --nproc_per_node 1 --master_port 12413 main.py --cfg configs/baevit.yaml --data-path dataset/rsna --batch-size 32 --accumulation-steps 1 --output output/rsna --tag inference --criterion l1 --random_seed 0 --eval --test_only --multicrop_test --resume output/baevit-ckpt_epoch_299.pth
```

## Citation

```bibtex
@article{zhang2024baevit,
  title   = {BAE-ViT: An Efficient Multimodal Vision Transformer for Bone Age Estimation},
  author  = {Zhang, Jinnian and Chen, Weijie and Joshi, Tanmayee and Zhang, Xiaomin and Loh, Po-Ling and Jog, Varun and Bruce, Richard J. and Garrett, John W. and McMillan, Alan B.},
  journal = {Tomography},
  volume  = {10},
  number  = {12},
  pages   = {2058--2072},
  year    = {2024},
  doi     = {10.3390/tomography10120146}
}
```

## License

- **Code** (everything in this repository except the model weights): [MIT License](LICENSE).
- **Model weights** (the PyTorch checkpoint and the ONNX export, here under `web/site/model/` and on
  [Hugging Face](https://huggingface.co/mitrp/bae-vit)): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
  for non-commercial use with attribution. See [MODEL_LICENSE.md](MODEL_LICENSE.md).

The weights were trained on the RSNA Pediatric Bone Age Challenge data, which RSNA releases for academic research,
education and other non-commercial purposes under its own
[terms of use](https://www.rsna.org/rsnai/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017).
