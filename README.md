# Binocular Stereo Workbench

This project uses a stereo camera to estimate depth and create colored 3D point clouds. It runs on a local computer and has a Chinese web interface.

## Main Features

- Connect a stereo camera or import left and right images.
- Calibrate the cameras with a chessboard and align the two views.
- Show real-time disparity and depth using SGBM, with optional WLS filtering.
- Create, view, and export a colored point cloud from one stereo frame.
- Capture several views of a fixed object, then process them together to create a fused point cloud and a triangle mesh.
- Save and reopen images, calibration results, and scan tasks.

Multi-view reconstruction uses CPU COLMAP SfM, global bundle adjustment, stereo depth, and TSDF fusion. It does not require an NVIDIA GPU. The backend uses Python, FastAPI, OpenCV, Open3D, and pycolmap. The frontend uses Vue, TypeScript, Element Plus, and Three.js.

## Install These First

The supplied scripts are for Windows 10 or 11.

- **Python 3.12, 64-bit**: include the Windows `py` launcher when installing Python. Enable the option to add Python to PATH.
- **Node.js 22**: use version 22.12 or newer in the 22 series. Include npm and add it to PATH.
- **Edge or Chrome** to open the web interface.
- **Internet access** to download packages during the first setup.

Conda is not required. Git is optional if you download the project as a ZIP file. For live capture, you also need a stereo camera. Imported stereo images can be used without a camera, but depth and 3D processing need matching calibration.

After installing Python and Node.js, open a new PowerShell terminal and check:

```powershell
py -3.12 --version
node --version
npm --version
```

All three commands should print a version. If a command is not found, check the installation and PATH, then reopen the terminal.

## Download, Install, and Start

1. On the GitHub project page, select **Code > Download ZIP** and extract the ZIP. You can also clone the repository with Git.
2. Open PowerShell in the extracted project folder. This folder must contain `setup.cmd`, `start.cmd`, `backend`, and `frontend`. Do not run the project inside the ZIP file.
3. Run the first-time setup:

   ```powershell
   .\setup.cmd
   ```

   This creates a local Python environment in `.venv`, installs the backend packages, installs the frontend packages, and builds the frontend. Wait for it to finish without errors. Large packages may take several minutes to download.

4. Start the system:

   ```powershell
   .\start.cmd
   ```

5. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. Keep the terminal open. Press `Ctrl+C` in that terminal to stop the server.

After a successful setup, normal use only needs `start.cmd`. You can also double-click the CMD files. You do not need to activate `.venv` by hand or start a separate frontend server.

Both CMD files use the project's `.venv` environment. Activating a Conda environment does not change which Python they use. Do not install packages only in Conda and expect `start.cmd` to use them.

## If Setup or Startup Fails

- **Python or the `py` launcher is missing:** install Python 3.12, 64-bit, with the launcher, then run `setup.cmd` again.
- **`node` or `npm` is missing:** install Node.js with npm, reopen the terminal, and retry.
- **PowerShell blocks `npm.ps1`:** run `setup.cmd` from Command Prompt (`cmd.exe`).
- **Package download fails:** check the internet connection and the error message. Run setup again after fixing the cause.
- **The local environment or frontend build is missing:** run `setup.cmd` and wait for a successful finish before running `start.cmd`.
- **Port 8000 is already in use:** stop the previous copy of the system before starting another one.

If you need help, copy the first error shown in the terminal. The last line alone may not explain the cause.

## Basic Use

1. Connect the stereo camera, or import a left and right image pair.
2. The current camera defaults are device **1**, a combined image size of **1280 x 480**, and **15 FPS**. Each view is **640 x 480**. Another computer may use a different device number. Close other camera apps before connecting.
3. Check that the left and right images are in the correct order.
4. Calibrate with a chessboard, or import calibration for the same camera setup and image size. Recalibrate if the position of either camera changes.
5. Open the depth page. After changing settings, click **应用并计算** to apply them.
6. Open the point cloud page and capture a frame to create a single-view 3D point cloud.
7. For multi-view reconstruction, create a task and keep the object and background still. Move the whole stereo camera between shots, keep nearby views overlapping, and stop moving before each shot. Save the candidate images, then click **统一处理并融合**. You can view the fused point cloud or mesh and inspect why some views were not used.

Plain surfaces, reflections, blur, and hidden areas can cause missing depth or incomplete surfaces. More photos do not always produce a better result.

## Saved Data and Project Folders

GitHub does not include local photos, calibration files, or reconstruction results. A fresh download starts without your saved work. Capture your own data or import matching images and calibration.

- `backend/app`: camera capture, calibration, depth, and 3D processing.
- `frontend/src`: editable interface source code.
- `frontend/dist`: frontend build created by setup and served by the backend.
- `scripts`: setup, start, and development scripts used by the CMD files.
- `data`: local settings, calibration, images, point clouds, and scan tasks.

Keep the `data` folder to retain saved work. Do not copy `.venv` or `node_modules` from another computer; run setup on that computer instead.

After changing frontend source code, rebuild it before starting the system:

```powershell
cd frontend
npm run build
cd ..
```
