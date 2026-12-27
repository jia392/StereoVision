# Binocular Stereo Workbench

This project uses two camera views to estimate depth and create colored 3D point clouds. It has a Chinese web interface and runs on a local computer.

## Main Features

- Read images from a stereo camera or import left and right image pairs.
- Calibrate the cameras with a chessboard and align the two views.
- Compute disparity with SGBM or BM and refine it with WLS filtering.
- Show depth and measure distances with valid calibration.
- View, filter, and export colored point clouds as PLY files.
- Capture several views of a fixed object by moving the whole stereo camera, then align and merge the views. A surface model can also be created from the merged cloud.
- Save and view images, calibration results, and scan tasks.

The backend uses Python, FastAPI, OpenCV, and Open3D. The frontend uses Vue, TypeScript, Element Plus, and Three.js.

## Requirements

- Windows 10 or 11.
- Python 3.12, 64-bit, with the `py` launcher.
- Node.js 22.12 or later in the Node.js 22 series, with npm.
- A modern browser, such as Edge or Chrome.
- An internet connection for the first setup.
- A stereo camera for live capture. Saved image pairs can be used without a camera.

Make sure `py`, `node`, and `npm` are available in the terminal.

## Setup and Run

Open a terminal in the project folder. For the first setup, run:

```powershell
.\setup.cmd
```

This creates the Python environment, installs the required packages, and builds the frontend. Setup may take a few minutes.

To start the project, run:

```powershell
.\start.cmd
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. Keep the terminal open while using the project. Press `Ctrl+C` in that terminal to stop it.

You can also double-click these two `.cmd` files. Normal use only needs `start.cmd` after setup is complete.

## Basic Use

1. Connect the stereo camera, or import a left and right image pair.
2. For the current USB stereo camera, the default device index is **1**, with a combined image size of **1280 × 480** at **15 FPS**. Each view is **640 × 480**. Close other camera apps before connecting.
3. Check that the left and right images are in the correct order.
4. Calibrate with a chessboard, or load calibration that matches the camera and image size.
5. Open the depth page to view results. After changing matching settings, click **应用并计算**.
6. Use the measurement page for distances, or capture a frame on the point cloud page to create a 3D preview.
7. For a scan with several views, keep the object and background still. Move the whole stereo camera a small amount between captures and keep the views overlapping.

Plain walls, shiny surfaces, and areas hidden from one camera may have missing or incorrect depth. A smooth depth image does not always mean accurate 3D geometry.

## Project Folders

- `backend/app`: camera capture, calibration, depth, measurement, and 3D processing.
- `frontend/src`: editable web interface source code.
- `frontend/dist`: built web files used by the local server.
- `scripts`: setup, start, and development commands.
- `data`: saved settings, calibration, images, point clouds, and scan tasks.

Keep the `data` folder to retain saved work. After changing frontend source code, rebuild it before using `start.cmd`:

```powershell
cd frontend
npm run build
```
