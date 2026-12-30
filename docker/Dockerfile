# Dockerfile for running the MetaEvaluator with all dependencies pre-installed.

FROM python:3.13-slim
# The annotator binds to 127.0.0.1 by default. Inside a container it must listen
# on all interfaces so port mappings can reach the server.
# When you bind to 0.0.0.0, also pass allowed_hosts to launch_annotator with the
# host names that annotators use. Without it, the server accepts every Host
# header and DNS rebinding protection is off.
ENV ANNOTATOR_HOST=0.0.0.0

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Install meta-evaluator from GitHub
# This ensures the latest version is always installed when building the image
RUN pip install --no-cache-dir git+https://github.com/govtech-responsibleai/meta-evaluator

# Set working directory
# User's project files will be mounted here via volume mapping
WORKDIR /app/workspace

# Default command (typically overridden by docker-compose or docker run)
CMD ["python"]
