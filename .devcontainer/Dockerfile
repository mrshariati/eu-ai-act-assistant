FROM mcr.microsoft.com/devcontainers/base:ubuntu-24.04

# uv: installs Python 3.12 and the project's packages (official binary from Astral)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Folder for the Claude Code volume, owned by the normal user (a new, empty volume copies this ownership)
RUN mkdir -p /home/vscode/.claude && chown vscode:vscode /home/vscode/.claude
