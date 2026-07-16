FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[web]"

EXPOSE 8787
# --host 0.0.0.0 is required inside a container; the container boundary is the
# privacy boundary here. Do not publish the port beyond localhost unless you
# mean to expose the UI.
CMD ["logoswap", "serve", "--host", "0.0.0.0", "--port", "8787"]
