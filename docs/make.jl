using SketchingOperators
using Documenter
using DocumenterCitations

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :authoryear)

DocMeta.setdocmeta!(SketchingOperators, :DocTestSetup, :(using SketchingOperators); recursive=true)

makedocs(;
    modules=[SketchingOperators],
    authors="Nigel Randsley",
    sitename="SketchingOperators.jl",
    plugins=[bib],
    format=Documenter.HTML(;
        canonical="https://randsley.github.io/SketchingOperators.jl",
        edit_link="main",
    ),
    pages=[
        "Home" => "index.md",
        "API" => "api.md",
        "References" => "references.md",
    ],
)

deploydocs(;
    repo="github.com/randsley/SketchingOperators.jl",
    devbranch="main",
)
