import cv2

# CPU is the supported baseline; avoid driver-dependent OpenCL initialization.
cv2.ocl.setUseOpenCL(False)
