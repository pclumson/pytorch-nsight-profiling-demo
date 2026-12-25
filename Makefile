# Override as needed, e.g.  make profile NSYS=/opt/nvidia/.../nsys ARGS="--batch-size 32"
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
NSYS   ?= nsys
ARGS   ?=
REPORT ?= pytorch_baseline
, := ,

NSYS_PROFILE = $(NSYS) profile --sample=none --cpuctxsw=none \
	--capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true

# $(1) = report name, $(2) = nsys flags, $(3) = workload flags
define profile
	@mkdir -p profiles
	$(NSYS_PROFILE) $(2) -o profiles/$(1) $(PYTHON) workload.py $(3) $(ARGS)
	$(NSYS) export --quiet=true --type sqlite --force-overwrite=true -o profiles/$(1).sqlite profiles/$(1).nsys-rep
	@$(PYTHON) scripts/analyze.py profiles/$(1).sqlite
endef

.PHONY: help run profile profile-memory profile-infer sweep-batch sweep-workers sweep-pin timeline check-nsys

help:
	@echo "make run             run the workload without profiling"
	@echo "make profile         baseline training profile"
	@echo "make profile-memory  large batch, with GPU memory usage tracking"
	@echo "make profile-infer   inference profile"
	@echo "make sweep-batch | sweep-workers | sweep-pin   README experiments"
	@echo "make timeline        HTML timeline of a saved profile (REPORT=pytorch_baseline)"

check-nsys:
	@command -v $(NSYS) >/dev/null || { echo "nsys not found: install Nsight Systems or pass NSYS=/path/to/nsys"; exit 1; }

run:
	$(PYTHON) workload.py $(ARGS)

profile: check-nsys
	$(call profile,pytorch_baseline,--trace=cuda$(,)nvtx$(,)osrt)

profile-memory: check-nsys
	$(call profile,pytorch_memory,--trace=cuda$(,)nvtx --cuda-memory-usage=true,--batch-size 128)

profile-infer: check-nsys
	$(call profile,pytorch_infer,--trace=cuda$(,)nvtx,--mode infer)

sweep-batch sweep-workers sweep-pin: check-nsys
	NSYS="$(NSYS)" $(PYTHON) scripts/sweep.py $(@:sweep-%=%) -- $(ARGS)

timeline:
	$(PYTHON) scripts/timeline.py profiles/$(REPORT).sqlite
