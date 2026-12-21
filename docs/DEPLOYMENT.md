# Deploying SkyWarden

## Local use

Follow the [installation instructions](../README.md#run-locally). With the environment activated, run `python -m streamlit run app.py`. The app reads the bundled `models/best.pt`. A local `.env` is optional. Use an absolute or project-relative `YOLO_MODEL_PATH` only for a compatible checkpoint you trust.

## Streamlit Community Cloud

Connect `Arpan01574/SkyWarden`, branch `main`, entry point `app.py`, and Python 3.13. The [application requirements](../requirements.txt) select CPU wheels on Linux x86-64. [System dependencies](../packages.txt) support the OpenCV provider required by Ultralytics. There is no need to install a second OpenCV distribution or configure model secrets.

[GitHub Actions](../.github/workflows/deploy.yml) verifies the checkout. Streamlit independently watches its configured branch. After an update, open [the public site](https://skywarden.streamlit.app/) signed out, try the sample, and check that the table and annotated image appear. The service may need time to wake.

## Optional container

Save the following as `Dockerfile` in the project root. It copies only runtime files. Exclude `.env`, `.git`, `.venv`, local datasets and secrets from the build context.

```dockerfile
FROM python:3.13-slim
WORKDIR /app
COPY packages.txt requirements.txt ./
RUN apt-get update && xargs -a packages.txt apt-get install -y --no-install-recommends
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY app.py detector.py ./
COPY preprocessing/common.py ./preprocessing/
COPY models/best.pt ./models/
COPY images/sample_f16.jpg ./images/
USER 1000
ENV HOME=/tmp
EXPOSE 8501
ENTRYPOINT ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
```

```bash
docker build -t skywarden .
docker run --rm -p 127.0.0.1:8501:8501 skywarden
```

The example includes the shipped model. The repository's singular `model` file holds a historical URL.
