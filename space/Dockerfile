# Kenya Soil Advisor - Hugging Face Docker Space
# A Docker Space (not the Gradio SDK) so we control the libraries: the Gradio SDK
# image installs gradio[mcp], which pins mcp<2, while the MCP server needs mcp 2.x.
FROM python:3.12-slim

# System library the rasterio wheel needs but the slim image leaves out
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs Docker Spaces as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

ENV HOST=0.0.0.0 PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
