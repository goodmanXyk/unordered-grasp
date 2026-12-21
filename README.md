# 分割无序抓取

本次同步到 GitLab 的逐文件改动及用途见 [CHANGELOG.md](CHANGELOG.md)。

## 展厅演示启停

- 双击 `start_detect.bat` 启动视觉与抓取演示；统一入口也调用此脚本。
- 双击 `stop_detect.bat` 停止演示。它调用同目录的 `stop_detect.ps1`，请求 `Run.py` 在当前抓取周期结束后断开机械臂，再关闭视觉服务；机械臂动作尚未结束时不会强制终止抓取进程。
- `GET /health` 只读取模型、相机画面和抓取进程状态，不执行推理或机械臂动作；其中 `camera_serial` 是实际打开的相机，`expected_camera_serial` 是配置要求的序列号。
- 现场电脑接入两台 D435，`detect.py` 通过 `camera_settings.py` 按 `config.json` 的 `camera.serial_number`（当前 `254522074364`）打开相机；序列号未连接时启动日志会报错并列出可用序列号，不会改连另一台相机。
- `sam3.pt`、运行日志、标定采样图片及现场生成的手眼标定结果保留在本机，不纳入 Git。标定工具使用 `calibrate.py` 和 `config.json`。

## Installation

### 1. Baseline

- Python 3.12 or higher
- PyTorch 2.7 or higher
- CUDA-compatible GPU with CUDA 12.6 or higher

### 2. Create New Conda Environment

    conda create -n sam3 python=3.12
    conda deactivate
    conda activate sam3

### 3. Install PyTorch

    pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

### 4. Install sam3 Requirements

    git clone https://github.com/facebookresearch/sam3.git   # 或直接下载zip解压
    cd sam3
    pip install -e .

### 5. Install additional dependencies

    # For running example notebooks
    pip install -e ".[notebooks]"
    # For development
    pip install -e ".[train,dev]"

### 6. Optional dependencies for faster inference

    pip install einops ninja && pip install flash-attn --no-deps --index-url https://download.pytorch.org/whl/cu128
    pip install git+https://github.com/ronghanghu/cc_torch.git

---

## Model Installation

Download the model file `sam3.pt` from the following link:

👉 [https://modelscope.cn/models/facebook/sam3/files](https://modelscope.cn/models/facebook/sam3/files)

Use **Ctrl+F** to find `sam3.pt` and download it.

---

## Requirements.txt (最全环境包)

    annotated-doc==0.0.4
    annotated-types==0.7.0
    anyio==4.14.1
    argon2-cffi==25.1.0
    argon2-cffi-bindings==25.1.0
    arrow==1.4.0
    asttokens==3.0.1
    async-lru==2.3.0
    attrs==26.1.0
    babel==2.18.0
    beautifulsoup4==4.15.0
    bleach==6.4.0
    blinker==1.9.0
    certifi==2026.6.17
    cffi==2.0.0
    charset-normalizer==3.4.7
    click==8.4.2
    colorama==0.4.6
    comm==0.2.3
    ConfigArgParse==1.7.5
    contourpy==1.3.3
    cryptography==49.0.0
    cycler==0.12.1
    dash==4.3.0
    debugpy==1.8.21
    decorator==5.3.1
    decord==0.6.0
    defusedxml==0.7.1
    einops==0.8.2
    executing==2.2.1
    fastjsonschema==2.21.2
    filelock==3.29.0
    flash_attn_3==3.0.0
    Flask==3.1.3
    fonttools==4.63.0
    fqdn==1.5.1
    fsspec==2026.4.0
    ftfy==6.1.1
    h11==0.16.0
    hf-xet==1.5.1
    httpcore==1.0.9
    httpx==0.28.1
    httpx-sse==0.4.3
    huggingface_hub==1.21.0
    idna==3.18
    ImageIO==2.37.3
    importlib_metadata==9.0.0
    iopath==0.1.10
    ipycanvas==0.14.3
    ipykernel==7.3.0
    ipympl==0.10.0
    ipython==9.15.0
    ipython_pygments_lexers==1.1.1
    ipywidgets==8.1.8
    isoduration==20.11.0
    itsdangerous==2.2.0
    janus==2.0.0
    jedi==0.20.0
    Jinja2==3.1.6
    joblib==1.5.3
    json5==0.15.0
    jsonpointer==3.1.1
    jsonschema==4.26.0
    jsonschema-specifications==2025.9.1
    jupyter==1.1.1
    jupyter-console==6.6.3
    jupyter-events==0.12.1
    jupyter-lsp==2.3.1
    jupyter_builder==1.0.2
    jupyter_client==8.9.1
    jupyter_core==5.9.1
    jupyter_server==2.20.0
    jupyter_server_terminals==0.5.4
    jupyterlab==4.6.1
    jupyterlab_pygments==0.3.0
    jupyterlab_server==2.28.0
    jupyterlab_widgets==3.0.16
    kiwisolver==1.5.0
    lark==1.3.1
    lazy-loader==0.5
    lebai_sdk==0.3.11
    markdown-it-py==4.2.0
    MarkupSafe==3.0.3
    matplotlib==3.11.0
    matplotlib-inline==0.2.2
    mcp==1.28.1
    mdurl==0.1.2
    mistune==3.3.2
    mpmath==1.3.0
    narwhals==2.23.0
    nbclient==0.11.0
    nbconvert==7.17.1
    nbformat==5.10.4
    nest-asyncio==1.6.0
    nest-asyncio2==1.7.2
    networkx==3.6.1
    ninja==1.13.0
    notebook==7.6.0
    notebook_shim==0.2.4
    numpy==1.26.4
    open3d==0.19.0
    opencv-python==4.11.0.86
    packaging==26.0
    pandas==3.0.3
    pandocfilters==1.5.1
    parso==0.8.7
    pillow==12.2.0
    platformdirs==4.10.0
    plotly==6.8.0
    portalocker==3.2.0
    prometheus_client==0.25.0
    prompt_toolkit==3.0.52
    psutil==7.2.2
    pure_eval==0.2.3
    pycocotools==2.0.11
    pycparser==3.0
    pydantic==2.13.4
    pydantic-settings==2.14.2
    pydantic_core==2.46.4
    Pygments==2.20.0
    PyJWT==2.13.0
    pyparsing==3.3.2
    pyrealsense2==2.58.2.10647
    python-dateutil==2.9.0.post0
    python-dotenv==1.2.2
    python-json-logger==4.1.0
    python-multipart==0.0.32
    pywin32==312
    pywinpty==3.0.5
    PyYAML==6.0.3
    pyzmq==27.1.0
    referencing==0.37.0
    regex==2026.6.28
    requests==2.34.2
    retrying==1.4.2
    rfc3339-validator==0.1.4
    rfc3986-validator==0.1.1
    rfc3987-syntax==1.1.0
    rich==15.0.0
    rpds-py==2026.6.3
    safetensors==0.8.0
    scikit-image==0.26.0
    scikit-learn==1.9.0
    scipy==1.17.1
    Send2Trash==2.1.0
    setuptools==69.5.1
    shellingham==1.5.4
    six==1.17.0
    soupsieve==2.8.4
    sse-starlette==3.4.5
    stack-data==0.6.3
    starlette==1.3.1
    sympy==1.14.0
    terminado==0.18.1
    threadpoolctl==3.6.0
    tifffile==2026.3.3
    timm==1.0.27
    tinycss2==1.5.1
    torch==2.10.0+cu128
    torchvision==0.25.0+cu128
    tornado==6.5.7
    tqdm==4.68.3
    traitlets==5.15.1
    typer==0.25.1
    typing-inspection==0.4.2
    typing_extensions==4.15.0
    tzdata==2026.2
    uri-template==1.3.0
    urllib3==2.7.0
    uvicorn==0.49.0
    wcwidth==0.8.2
    webcolors==25.10.0
    webencodings==0.5.1
    websocket-client==1.9.0
    Werkzeug==3.1.8
    wheel==0.47.0
    widgetsnbextension==4.0.15
    zipp==4.1.0

---

### 注意事项

- 若遇到依赖安装冲突，可优先使用 `requirements.txt` 安装：

        pip install -r requirements.txt
