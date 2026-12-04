# NectarTRON

## Overview

Repository for the creation of a team of AI agent, as small language models, operating through a database of NectarCAM ELOGs.
These ELOGs include information about the runs taken with NectarCAM cameras.

## Hardware Setup

Initially, fine-tuning of language models on the ELOG database was experimented.
The fine-tuning tests were completed with the following hardware:
- ✓ NVIDIA RTX PRO 2000 Blackwell (8GB VRAM)
- ✓ Intel Core Ultra 9, 16 cores, 32GB RAM
- ✓ ~30GB disk space for model + output
Nevertheless, the current setup is unlikely to work without a GPU.

## Setup Instructions

### 1. Create Virtual Environment

```bash
# Create fresh venv
python3 -m venv .venv

# Activate
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
# Upgrade pip first
pip install --upgrade pip

# Install fine-tuning dependencies
pip install -r requirements.txt
```

**Note:** Several dependencies on the `requirements.txt` were added initially for the fine-tuning stage. They may not be necessary anymore in the future. Therefore, expect changes. With the current `requirements.txt` file, the installation may take 5-10 minutes. If you hit issues with `bitsandbytes` on Linux, you might need:

```bash
pip install bitsandbytes-cuda120  # For CUDA 12.0
```

### 3. Verify GPU Access

```bash
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'GPU available: {torch.cuda.is_available()}'); print(f'GPU name: {torch.cuda.get_device_name(0)}')"
```

Should output something like:
```
PyTorch version: 2.X.X
GPU available: True
GPU name: NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU
```

## Usage

### Dataset creation with emails download

From the project's root directory.

```bash
python -m run.compile_dataset.extract_from_emails
```

This requires the user to have access to a mailbox receiving NectarCAM ELOGs, and setting up credentials in an `.env.local` file. 
More instruction about this step will come in the future.

### Q&A with ProgramAsWeights (PAW)

The Q&A system using [ProgramAsWeights](https://programasweights.com/) (PAW), which compiles natural language specifications into neural programs that run locally via llama.cpp, is where the core of the project lies. At the moment, two features are available:

- Interactive QA
- statistics

**Setup:**

`programasweights` has to be installed separately, as it is not in the `requirements.txt`, because it is not yet clear if it can be easily installed by `pip` without `--extra-index-url`.

```bash
# Install PAW dependency
pip install programasweights --extra-index-url https://pypi.programasweights.com/simple/
```

**Important:** You need a PAW API key. Get it from https://programasweights.com/settings and add to `config/.env.local`:
```
PAW_API_KEY="your_key_here"
```

**Troubleshooting: Illegal Instruction Error**

If you encounter `Illegal instruction (core dumped)` when running PAW, this is due to CPU architecture incompatibility with the pre-built `llama-cpp-python` wheels. This commonly affects newer Intel CPUs (e.g., Meteor Lake / Core Ultra series).

**Solution:** Rebuild `llama-cpp-python` from source with CPU-compatible flags:

```bash
# Uninstall the pre-built wheel
pip uninstall -y llama-cpp-python

# Rebuild from source with compatible CPU flags (AVX2 + FMA, no AVX-512)
FORCE_CMAKE=1 CMAKE_ARGS="-DLLAMA_AVX2=ON -DLLAMA_FMA=ON -DLLAMA_BLAS=OFF -DLLAMAAVX512=OFF" \
pip install --no-cache-dir --force-reinstall --no-binary=llama-cpp-python llama-cpp-python==0.3.19
```

This disables AVX-512 (not supported on Intel Core Ultra) while keeping AVX2 and FMA optimizations for better performance.

#### Extract the information from the ELOG emails

From the project root directory:

```bash
python -m run.compile_dataset.extract_from_emails
```

#### Compile both PAW programs

From `./run/paw_qa`:

```bash
python compile_paw_program
```

For both `run_qa` and `stats_orchestrator`. This will create two PAW programs in your local PAW cache, they are needed later.

#### Train the PAW LoRA adapter for run_qa

From the project root directory:

```bash
python -m run.paw_qa.the_maestro
```

`the_maestro.py` does a bunch of things under the hood: trains the adapter, convert PEFT adapter to GGUF, 
VALIDATES the GGUF (magic bytes) before touching the cache, backs up the previous adapter (timestamped)
swaps adapter.gguf into the PAW program dir, and drops the stale prefix KV cache. More explanation shall come about these steps, and they are all needed.
The adapter training NEEDs a GPU at the moment, it should be feasible with CPUs only though. To be updated.

#### Run the Interactive QA

From the project root directory:

```bash
python -m run.paw_qa.run_db_qa
```

Then choose, `Interactive QA`, and ask questions like: `Who conducted Run 1880?`.
In the future, some sort of 'reinforcement learning with human feedback' will be implemented. 
This will allow the user to label correct and wrong answers, and then this feedback will be used for further fine-tuning in the future.

#### Run the Stats Orchestrator

From the project root directory:

```bash
python -m run.paw_qa.run_db_qa
```

Then choose, `statistics`, and ask quantitative questions like: `How many runs with the Camera2 were taken after 2026-05-01?`.
The orchestrator will understand which Python function has to execute and will then compute the required quantity.

## Future planning

We are discussing many potential features to be implemented. Therefore, expect frequent breaking changes to the code in the repository.

## Obsolete/Deprecated parts

Fine-tuning language models in local with [Unsloth](https://unsloth.ai/).

**Why Unsloth?**
- Unsloth is specifically designed for fast fine-tuning with limited VRAM
- Unsloth uses 4-bit quantization + LoRA to fit large models on small GPUs


### Dataset creation with emails download

If you want to use cython pre-compilation of the utilities extracting data from the emails, 
you need to build cython from inside `utils/`

```bash
python setup_html_parsers.py build_ext --inplace
```

### Fine-tuning

From the project's root directory. 

```bash
python -m run.fine_tune
```

### Q&A with the model

From the project's root directory. 

```bash
python -m run.qa_w_model
```

One can change the question for the model inside the script.