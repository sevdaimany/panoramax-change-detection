
## CYWS360
```bash

mamba create -n cyws360 python=3.10
mamba install -y -c pytorch -c nvidia "pytorch=2.1" "pytorch-cuda=12.1"

mamba install kornia torchvision pytorch3d -c pytorch3d --freeze-install

pip install mmengine==0.10.7 mmdet==3.2.0

# python -m pip install "mmcv>=2.1.0,<2.2.0"   -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install "mmcv>=2.1.0,<2.2.0" -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html --no-cache-dir
mamba install easydict


```

## CYWS-3D
```bash
mamba create -n cyws3d python=3.9 -y
mamba activate cyws3d
mamba install -c pytorch pytorch=1.10.1 torchvision=0.11.2 cudatoolkit=11.3.1 -y
mamba install -c fvcore -c iopath -c conda-forge fvcore iopath
mamba install pytorch3d==0.7.1 -c pytorch3d --freeze-installed
pip install mmcv-full==1.7.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html
pip install timm==0.6.12 jsonargparse matplotlib imageio loguru einops wandb easydict kornia==0.6.8 scipy etils mmdet==2.25.3
pip install segmentation-models-pytorch@git+https://github.com/ragavsachdeva/segmentation_models.pytorch.git@2cde92e776b0a074d5e2f4f6a50c68754f948015
```
```bash
 pip install torch==2.1.2 torchvision --index-url https://download.pytorch.org/whl/cu121
 
```