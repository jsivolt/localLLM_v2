export LAB=/home/sihot/localLLM_v2/llada-live-lab
export LLAMA_CPP=$LAB/llama.cpp-live
export PYTHONPATH=$LLAMA_CPP:$LLAMA_CPP/gguf-py
export GGUF_ROOT=$LAB/models/LLaDA3.0-Live-GGUF
export CUDA_HOME=/home/sihot/localLLM_v2/tools/cuda-13.0
export PATH=$LAB/.venv-gguf/bin:$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export REVISION=01f2a8997a00788e06c1956914a6765f5474a80c
