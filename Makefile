
.PHONY: clean clean-all

# Remove generated intermediate genomic files
clean:
	rm -f temp_neg.bed
	find . -type f \( -name '*_clipped*.bed' -o -name '*_raw.fa' -o -name 'exp*.fa' -o -name 'final*.fa' -o -name '*.fa.fai' -o -name '*.genome' \) -delete
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	find . -type d -name 'pytest_cache' -prune -exec rm -rf {} +
	find . -type d -name '.ipynb_checkpoints' -prune -exec rm -rf {} +
	find . -type f -not -path './docs/*' -iname '*clean*.bed' -delete
# Remove all generated experiment outputs (excluding docs/)
clean-all: clean
	find runs/ -mindepth 1 ! -name '.gitkeep' -delete
	rm -f *.pth *.pt *.ckpt *.png
	find . -type f -not -path './docs/*' \( \
		-name '*.pth' -o \
		-name '*.pt' -o \
		-name '*.ckpt' -o \
		-name '*.png' -o \
		-name '_clean*.bed' -o \
		-name '*_neg_windows.bed' \
	\) -delete