# Veo 2 Inpainting Tool

A Python GUI for editing videos using Google's Veo 2 API - remove objects or replace content with AI.

![GUI Screenshot](screenshots/gui_screenshot.png)

## Setup

1. Install dependencies:

```bash
pip3 install -r requirements.txt
```

2. Authenticate with Google Cloud:

```bash
gcloud auth application-default login
```

3. Run the app:

```bash
python3 gui.py
```

4. Configure settings in the app:
   - Enter your Google Cloud Project ID
   - Enter your GCS Bucket name
   - Click "Save Configuration"

## Usage

### Dynamic Inpainting (Remove Objects)

1. Select "Dynamic" mode
2. Load a video
3. Draw around the object to remove
4. Click "Run Inpainting"

### Static Inpainting (Replace Content)

1. Select "Static" mode
2. Load a video
3. Draw around the area to replace
4. Enter a prompt describing the new content
5. Click "Run Inpainting"

## Features

- Draw masks directly on video frames
- Invert mask option (process inside/outside)
- Generate 1-4 video variations
- Real-time mask preview
- Debug output for troubleshooting

## Example Output

![Output Screenshot](screenshots/output_screenshot.png)

## Requirements

- Google Cloud Project with Vertex AI API enabled
- Google Cloud Storage bucket
- Python 3.7+
