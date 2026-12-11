PDF = Energy_Aware_Distributed_Task_Scheduler_Report.pdf

all: $(PDF)

$(PDF): main.tex metadata.tex frontmatter/*.tex chapters/*.tex references.tex data/*.dat
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex
	cp main.pdf $(PDF)

clean:
	rm -f *.aux *.log *.toc *.lot *.lof *.out *.fls *.fdb_latexmk main.pdf $(PDF)
