# Security and private reports

Report suspected vulnerabilities privately. Use **Security → Report a vulnerability** when the repository offers it. If a finding also affects the [upstream project](https://github.com/ashishsps20/SkyWarden), follow its private reporting process.

Include the affected revision, platform, minimal reproduction and impact. Redact tokens, private paths, user photos and sensitive logs. Keep sensitive details out of public issues.

## Running the app

- Use trusted local model files. SkyWarden checks the [default SAM ViT-B digest](docs/operations/deployment.md#checkpoints) on download and load. Verify the source and digest of custom files yourself.
- Keep `.env`, `.streamlit/secrets.toml`, private images and training data outside commits. Run locally when photos should stay on your device. A hosted Streamlit session sends images to the server for processing.
- Restrict server access and model directory permissions to the intended deployment. Review the [deployment guide](docs/operations/deployment.md) before making an instance public.
- Treat the detector and mask as predictions. Do not use the output for identity, affiliation or safety decisions.
