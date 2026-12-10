
# Handwritten Derivative Solver (CNN)

Reads a handwritten math expression from an image and computes its derivative using a CNN (PyTorch), OpenCV, and Flask.

**Live Demo:** https://math-derivative-solver-v1.onrender.com

> **Note:** Hosted on Render's free tier. If the app has been idle, the first load may take 30-60 seconds to wake up.








# Handwritten Derivative Solver (CNN)

A web app that reads a handwritten math expression from an image, recognizes each character with a Convolutional Neural Network, and computes its derivative.

**Live Demo:** https://math-derivative-solver-v1.onrender.com

> Hosted on Render's free tier. If the app has been idle, the first load may take 30-60 seconds while it wakes up.

![Demo Screenshot](screenshots/demo.png)

## Features

- Upload a handwritten expression (PNG, JPG, BMP)
- Image preprocessing and character segmentation with OpenCV
- CNN-based recognition of digits `0-9` and symbols `+`, `-`, `x`
- Returns the derivative of the recognized expression
- Containerized with Docker and deployed with a CI/CD-style pipeline

## Tech Stack

| Area | Tools |
|---|---|
| Model | PyTorch (CNN) |
| Image processing | OpenCV, Pillow, NumPy |
| Backend | Flask, Gunicorn |
| Containerization | Docker |
| CI | Jenkins |
| Registry | Docker Hub |
| Hosting | Render |

## Architecture

```
GitHub  ->  Jenkins (CI)  ->  Docker Image  ->  Docker Hub  ->  Render (Live)
```

1. Code is pushed to GitHub.
2. Jenkins pulls the repo and builds the Docker image.
3. The image (built for `linux/amd64`) is pushed to Docker Hub.
4. Render pulls the image from Docker Hub and serves the app publicly.

## How It Works

1. The user uploads an image of a handwritten expression.
2. OpenCV converts it to grayscale, thresholds it, and segments individual characters.
3. Each character is resized and passed through the trained CNN.
4. Predicted characters are joined into an expression.
5. The derivative is computed and shown on the page.

## Run Locally

### Option 1: Docker

```bash
docker run --rm -p 8000:8000 sagarjoshi7777777/math-derivative-solver:v1
```

Open http://localhost:8000

### Option 2: Python

```bash
git clone https://github.com/[your-username]/[your-repo].git
cd [your-repo]
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:8000

## Build and Deploy

```bash
# Build for Render (amd64) and push to Docker Hub
docker buildx build --platform linux/amd64 \
  -t sagarjoshi7777777/math-derivative-solver:v1 --push .
```

On Render: **New > Web Service > Existing Image**, then use
`docker.io/sagarjoshi7777777/math-derivative-solver:v1` with the Free instance type.

The container reads the `PORT` environment variable provided by Render and falls back to `8000` locally.

## Project Structure

```
.
├── app.py             # Flask app and prediction logic
├── Dockerfile         # Container definition
├── Jenkinsfile        # CI pipeline [if you have one]
├── requirements.txt   # Python dependencies
├── templates/         # HTML templates
└── [model file].pth   # Trained CNN weights
```

## Limitations

- Works best with clear, well-spaced handwriting on a plain background
- Supports a limited symbol set (digits, `+`, `-`, `x`)
- Free-tier hosting has 512 MB RAM and sleeps after ~15 minutes of inactivity

## Future Improvements

- Support more symbols (powers, trigonometric functions, brackets)
- Add a drawing canvas for direct input
- Improve accuracy with more training data

## Author

**Sagar Joshi**
 https://its-sagarjoshi.github.io/portfolio/
