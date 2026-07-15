# Sandbox image for the Harvey LAB-AA harness.
#
# Mirrors the benchmark's "agent-evals" base: Debian + Python 3.13 with a
# document-processing toolchain pre-installed. The sandbox runs offline, so the
# agent may only use these pre-installed tools and the provided input documents.
FROM python:3.13-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# System document-processing tooling:
# - pandoc: document conversion
# - poppler-utils: pdftotext / pdfimages
# - libreoffice: soffice --headless conversions for Office formats
# - coreutils: provides timeout(1), used to enforce per-command timeouts
# - fonts: needed for LibreOffice/PDF rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
        pandoc \
        poppler-utils \
        libreoffice \
        coreutils \
        fonts-dejavu \
        fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# Python document-processing stack.
RUN pip install --no-cache-dir \
        python-docx \
        python-pptx \
        openpyxl \
        pdfplumber \
        pymupdf \
        "markitdown[all]"

# Create the unprivileged user referenced by the task prompt and set up its home.
RUN useradd --create-home --uid 1000 user \
    && mkdir -p /home/user \
    && chown -R user:user /home/user

WORKDIR /home/user
