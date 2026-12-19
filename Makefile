DOCKER_IMAGE ?= zeroerpp
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DOCKER_PARAMETERS := \
	--user "$(shell id -u):$(shell id -g)" \
	-v "$(ROOT):/app" \
	-w /app \
	-e PYTHON=python3

.PHONY: init run_module reviewer-example record-timings .require-module

init:
	docker build -t "$(DOCKER_IMAGE)" "$(ROOT)"

run_module: .require-module
	docker run -i --rm $(DOCKER_PARAMETERS) "$(DOCKER_IMAGE)" $(module)

reviewer-example:
	$(MAKE) --no-print-directory run_module module="bash scripts/reviewer_example.sh"

record-timings:
	$(MAKE) --no-print-directory run_module module="python -m utils.record_timings --evidence-only"

.require-module:
ifndef module
	$(error module is required, for example module="bash scripts/reproduce.sh")
endif
