# Build the report and the technical record (each points into the other through
# xr-hyper labels, so the record is built first, then the report, then the record again).
LATEXMK = latexmk -pdf -interaction=nonstopmode -halt-on-error
all:
	$(LATEXMK) schurmo_record.tex
	$(LATEXMK) schurmo_core.tex
	$(LATEXMK) schurmo_record.tex
clean:
	latexmk -C schurmo_core.tex schurmo_record.tex
