# Run from the repository root. Only explicit GPU targets contact Colab.
COLAB ?= uvx --from google-colab-cli colab
SESSION ?= transformer
GPU ?= A100
MODEL ?= model/step_95000.pt
MAX_PROMPTS ?= 0
TRAINING ?= 0
TRAIN_ARGS ?=
REMOTE := /content/transformer
UPLOAD = $(COLAB) upload -s $(SESSION)
EXEC = $(COLAB) exec -s $(SESSION) --timeout 300

.PHONY: help gpu-start gpu-sync gpu-exec gpu-benchmark gpu-train gpu-stop
help:
	@echo 'make gpu-start      Request a Colab GPU (TRAINING=1 pauses idle shutdown until gpu-train ends)'
	@echo 'make gpu-sync       Upload code, prompts and tokenizer, install dependencies'
	@echo 'make gpu-exec       Run CODE on CUDA after optional FILE (.py or .ipynb with FUNCTION or zero-based CELL)'
	@echo 'make gpu-benchmark  Upload MODEL and measure CUDA inference (MAX_PROMPTS=0 means all)'
	@echo 'make gpu-train      Upload training data and train (e.g. TRAIN_ARGS="--num-iterations 10")'
	@echo 'make gpu-stop       Terminate VM. Download any needed remote files first.'

# Stop Colab after 20 idle minutes while this Mac is awake.
gpu-start gpu-sync gpu-exec gpu-benchmark gpu-train gpu-stop:
	@.venv/bin/python scripts/gpu_idle.py "$(SESSION)" "$@" "$(TRAINING)"

.PHONY: _gpu-start _gpu-sync _gpu-exec _gpu-benchmark _gpu-train _gpu-stop
_gpu-start:
	$(COLAB) new -s $(SESSION) --gpu $(GPU)
	@echo 'import torch; print(torch.cuda.get_device_name(0))' | $(EXEC)
	make _gpu-sync # auto-sync at start 

# Refresh code and prompts without removing remote checkpoints or logs.
_gpu-sync:
	@set -eu; archive=$$(mktemp); trap 'rm -f "$$archive"' EXIT; \
	COPYFILE_DISABLE=1 tar -czf "$$archive" src/*.py src/VERSION scripts/*.py prompts/*.txt data/vocab.pkl data/merges.pkl; \
	$(UPLOAD) "$$archive" /content/transformer.tar.gz
	@printf '%s\n' '%%bash' 'set -eu' 'mkdir -p $(REMOTE)/outputs' 'cd $(REMOTE)' \
		'rm -f prompts/*.txt' 'tar -xzf /content/transformer.tar.gz' \
		'python -m pip install -q regex jaxtyping einops' | $(EXEC)

_gpu-exec:
	@.venv/bin/python scripts/gpu_exec.py $(EXEC)

_gpu-benchmark:
	$(UPLOAD) "$(MODEL)" $(REMOTE)/benchmark.pt
	@printf '%s\n' '%%bash' 'set -e' 'cd $(REMOTE)' \
		'python -u -m scripts.inference --device cuda --model-path benchmark.pt --max_prompts $(MAX_PROMPTS)' | $(EXEC)

_gpu-train:
	$(UPLOAD) data/dev.bin $(REMOTE)/data/dev.bin
	$(UPLOAD) data/train.bin $(REMOTE)/data/train.bin
	@printf '%s\n' '%%bash' 'set -e' 'cd $(REMOTE)' \
		'python -u -c "from scripts.inference import train_llm; train_llm()" --device cuda $(TRAIN_ARGS)' | $(EXEC)

_gpu-stop:
	$(COLAB) stop -s $(SESSION)
