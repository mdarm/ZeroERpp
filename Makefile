DOCKER_IMAGE ?= zeroerpp
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DOCKER_PARAMETERS := \
	--user "$(shell id -u):$(shell id -g)" \
	-v "$(ROOT):/app" \
	-w /app \
	-e PYTHON=python3

.PHONY: init run_module reviewer-example download reproduce record-timings generalisation .require-module

init:
	docker build -t "$(DOCKER_IMAGE)" "$(ROOT)"

run_module: .require-module
	docker run -i --rm $(DOCKER_PARAMETERS) "$(DOCKER_IMAGE)" $(module)

reviewer-example:
	$(MAKE) --no-print-directory run_module module="bash scripts/reviewer_example.sh"

download:
	$(MAKE) --no-print-directory run_module module="python -m main_zeroer download"

reproduce:
	$(MAKE) --no-print-directory run_module module="bash scripts/reproduce.sh"

record-timings:
	$(MAKE) --no-print-directory run_module module="python -m utils.record_timings --evidence-only"

data/generalisation-inputs/vectors:
	$(MAKE) --no-print-directory run_module module="python -m data.generalisation_release download --output-dir downloads/generalisation-v1"
	$(MAKE) --no-print-directory run_module module="python -m data.generalisation_release unpack --public \
		--source-dir downloads/generalisation-v1 --run-dir $@"

generalisation:
	$(MAKE) --no-print-directory run_module module="bash scripts/generalisation.sh"

.require-module:
ifndef module
	$(error module is required, for example module="bash scripts/reproduce.sh")
endif
