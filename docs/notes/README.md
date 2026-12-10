# Writing research notes

Edit the [Quarto source](confidence-under-blur.qmd) for shared changes. From this directory run:

```sh
quarto render confidence-under-blur.qmd --to typst --output confidence-typst.pdf
quarto render confidence-under-blur.qmd --to pdf --output confidence-latex.pdf
```

Tested with Quarto 1.11.9, its bundled Typst 0.15.1 and XeLaTeX. Both editions are one page. The second command needs a working TeX installation. The generated .typ file can be uploaded to a Typst web project, and the .tex file can be adapted to a journal template. Regenerating the exports replaces edits made directly to them.
