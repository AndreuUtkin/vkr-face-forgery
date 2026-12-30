# Общая среда для локального обучения.
# Переиспользуем готовый torch 2.5.1+cu121 из venv проекта danger_detector,
# плюс собственные пакеты (.pylibs: timm, huggingface_hub, tensorboard).
export PYTHONPATH="/home/user/diplom/project/.pylibs:/home/user/danger_detector/venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
