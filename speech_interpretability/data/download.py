from __future__ import annotations


EMA_DATASETS = {
    "mocha-timit": "https://www.cstr.ed.ac.uk/research/projects/artic/mocha.html",
    "mngu0": "https://homepages.inf.ed.ac.uk/korin/site/research/mngu0/",
    "usc-timit": "https://sail.usc.edu/span/usc-timit/",
}


def dataset_instructions(name: str) -> str:
    try:
        url = EMA_DATASETS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset {name!r}. Known: {sorted(EMA_DATASETS)}") from exc
    return (
        f"{name} requires accepting the dataset provider's access terms. "
        f"Download it from {url}, then normalize audio and EMA files into configs/data paths."
    )
