BLOOD ?= $(HOME)/.blood/bin/blood

.PHONY: check test deps clean

check: deps
	$(BLOOD) check nn_metal

test: deps
	$(BLOOD) test nn_metal --release

deps:
	$(BLOOD) pkg fetch

clean:
	rm -rf .blood
