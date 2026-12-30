# Run from the repository root with make -C figures.
BUILD := ../.tmp/build
JULIA ?= julia
PYTHON ?= uv run --no-project --python 3.12 --with manim==0.22.1 python
STILLS := visual-abstract-readme motif-masks
MEDIA = $(BUILD)/media/$(SCRIPT)
MASTER = $(MEDIA)/videos/$(SCRIPT)/1080p60/$(SCENE).mp4

.PHONY: all stills movie rotation check logo
all: stills movie rotation

# Keep the executable README example as the single source of the planted chain,
# start sequence, solver configuration and fit.
$(BUILD)/chain.toml: ../README.md ../Project.toml ../Manifest.toml $(wildcard ../src/*.jl) export.jl Makefile
	mkdir -p $(BUILD)
	awk '/^## Usage$$/{usage=1} /^### Baselines/{exit} \
	     usage && /^```julia$$/{code=1; next} /^```$$/{code=0} \
	     usage && code {print}' ../README.md > $(BUILD)/usage.jl
	$(JULIA) --startup-file=no --project=.. -L $(BUILD)/usage.jl export.jl $@

check: $(BUILD)/chain.toml
	$(PYTHON) check_math.py

stills: check
	$(PYTHON) visuals.py
	set -e; for f in $(STILLS) $(addsuffix -narrow,$(STILLS)); do \
		TEXINPUTS=../report:$(BUILD): pdflatex -halt-on-error -interaction=batchmode \
			-output-directory=$(BUILD) $$f.tex; \
		pdftocairo -png -singlefile -r 300 $(BUILD)/$$f.pdf $$f; \
	done
	cp $(addprefix $(BUILD)/,$(addsuffix .pdf,$(STILLS))) .

movie: SCRIPT = hidden_chain
movie: SCENE = HiddenChain
movie: OUTPUT = hidden-chain
rotation: SCRIPT = rotation
rotation: SCENE = RotateBasis
rotation: OUTPUT = rotation
movie rotation: check
	# Encode both outputs from lossless frames so Manim's cuts add no extra keyframes.
	$(PYTHON) -m manim -qh --media_dir $(MEDIA) --disable_caching \
		-v WARNING --progress_bar none --encoder-option crf=0 \
		--encoder-option preset=veryfast $(SCRIPT).py $(SCENE)
	ffmpeg -loglevel error -y -i $(MASTER) -an -c:v libx264 -pix_fmt yuv420p \
		-preset slow -tune animation -crf 18 -g 480 -movflags +faststart $(OUTPUT).mp4
	ffmpeg -loglevel error -y -i $(MASTER) -filter_complex \
		"fps=10,scale=800:450:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];\
		[b][p]paletteuse=dither=none:diff_mode=rectangle" -loop 0 $(OUTPUT).gif

# The typeset SVG is self-contained. Only regenerating it needs Abductype.
logo:
	@test -n "$(ABDUCTYPE)" || { echo "Set ABDUCTYPE to the Abductype checkout. See figures/README.md."; exit 1; }
	uv run --no-project --with "$(ABDUCTYPE)" python logo.py
