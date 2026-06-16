from __future__ import annotations


def main() -> None:  # pragma: no cover - optional Streamlit entrypoint
    try:
        import streamlit as st
    except ImportError as exc:
        raise ImportError("Install streamlit with `pip install -e .[dashboard]`.") from exc

    st.set_page_config(page_title="Speech SSL Feature Browser", layout="wide")
    st.title("Speech SSL Feature Browser")
    st.caption("Inspect probes, SAE features, and intervention results from `reports/`.")
    st.info("Artifact selectors still need to be wired to saved experiment outputs.")
