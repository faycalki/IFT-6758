# To build a container, you will use the docker build command
# https://docs.docker.com/reference/cli/docker/buildx/build/
#
#   docker build -t <IMAGE TAG> -f Dockerfile .
#

# https://docs.docker.com/reference/dockerfile/#from
# You shouldn't need to change this
FROM python:3.11-slim

# uv, to install your dependencies from pyproject.toml and uv.lock
# https://docs.astral.sh/uv/guides/integration/docker/
# You shouldn't need to change this
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# https://docs.docker.com/reference/dockerfile/#workdir
# Create and cd into /code as your working directory
WORKDIR /code

# TODO: add code, optionally a default model if you want
COPY pyproject.toml uv.lock README.md ./

# TODO: install libs
RUN uv sync --frozen --no-dev --no-install-project

# Copy the project source code
COPY . .

# Make installed dependencies available
ENV PATH="/code/.venv/bin:$PATH"

# TODO: expose ports (or do this in docker-compose)
EXPOSE 8501

# TODO: specify default command
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
