# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.0   | :white_check_mark: |

## Reporting a Vulnerability

Please do not open public issues for security vulnerabilities. Instead:

1. Email the maintainer at aryanbankondekar16@gmail.com with details.
2. Include: affected component, version, steps to reproduce, and potential impact.
3. Allow up to 7 days for an initial response.

## Security Practices

- **No secrets in the repository.** `.env` files are gitignored. Use `.env.example` as a template.
- **API keys are never committed.** The Docker image build checks that no `.env` or `LLM_API_KEY` is baked into layers (see CI `image` job).
- **Dependencies are pinned** in `requirements.lock.txt` for reproducible installs.
- **The container runs as a non-root user.**
- **Security headers** are served on static responses (X-Content-Type-Options, X-Frame-Options, Referrer-Policy, Permissions-Policy).
- **Rate limiting** is applied at the serving layer.
- **TLS and auth overlays** ship as optional compose files (`docker-compose.tls.yml`, `docker-compose.auth.yml`) and have been run locally.

## Scope

This is a portfolio/research project trained on Flickr30k (non-commercial research/education use only). It does not process personal data, payment information, or credentials beyond locally configured API keys and JWT secrets.