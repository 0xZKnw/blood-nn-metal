BLOOD ?= $(HOME)/.blood/bin/blood

.PHONY: check test bench deps clean

check: deps
	$(BLOOD) check nn_metal

test: deps
	$(BLOOD) test nn_metal --release

bench: deps
	$(BLOOD) build q4bench.main --release -o q4_bench
	./q4_bench

deps:
	$(BLOOD) pkg fetch

clean:
	rm -rf .blood
