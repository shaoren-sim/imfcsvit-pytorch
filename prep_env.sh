pip install "numpy<2"
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
conda install scipy=1.14 matplotlib=3.10 pandas=2.2 -c conda-forge -y
pip install numba==0.61.2
pip install timm yacs seaborn tensorboard torchinfo tifffile torcheval
conda install -c conda-forge onnx onnxruntime "numpy<2" -y