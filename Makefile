# ForgeML Makefile
# Asset generation and project utilities

.PHONY: screenshots clean-screenshots

# Generate all visual assets from VHS tape scripts
screenshots: docs/assets/images/forge-init.gif docs/assets/images/forge-train-summary.png docs/assets/images/forge-hardware.png

docs/assets/images/forge-init.gif: docs/assets/scripts/forge-init.tape
	vhs $<

docs/assets/images/forge-train-summary.png: docs/assets/scripts/forge-train-summary.tape
	vhs $<

docs/assets/images/forge-hardware.png: docs/assets/scripts/forge-hardware.tape
	vhs $<

# Remove all generated images
clean-screenshots:
	rm -f docs/assets/images/forge-init.gif
	rm -f docs/assets/images/forge-train-summary.png
	rm -f docs/assets/images/forge-hardware.png
